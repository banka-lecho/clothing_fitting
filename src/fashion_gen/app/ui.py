"""Веб-интерфейс на Gradio: профиль, генерация, пользовательское исследование и разметка."""

from functools import partial

import gradio as gr
from PIL import Image

from fashion_gen.app.annotation import LABELS, AnnotationSession, AnnotationTask
from fashion_gen.app.report_formatter import ReportFormatter
from fashion_gen.app.user_study import StudyTrial, UserStudy
from fashion_gen.schemas import GenerationResult
from fashion_gen.system import FashionSystem

MAX_ATTRIBUTES = 8


class FashionApp:
    """Собирает вкладки интерфейса и связывает их с системой."""

    def __init__(self, system: FashionSystem):
        self.system = system
        self.formatter = ReportFormatter()
        annotations_dir = system.config.experiments.annotations_dir
        self.study = UserStudy(system, system.config.paths.results_dir / "user_study.csv")
        self.annotation = AnnotationSession(annotations_dir / "tasks.jsonl", annotations_dir / "annotations.csv")

    def build(self) -> gr.Blocks:
        with gr.Blocks(title="Fashion generator") as demo:
            gr.Markdown("# Персонализированная генерация одежды и аксессуаров")
            with gr.Tab("Профиль"):
                self._build_profile_tab()
            with gr.Tab("Генерация"):
                self._build_generation_tab()
            with gr.Tab("Исследование"):
                self._build_study_tab()
            with gr.Tab("Разметка"):
                self._build_annotation_tab()
        return demo

    def launch(self, port: int, share: bool) -> None:
        self.build().queue().launch(server_name="0.0.0.0", server_port=port, share=share)

    def _user_dropdown(self, label: str = "Профиль") -> gr.Dropdown:
        dropdown = gr.Dropdown(choices=self.system.store.list_users(), label=label)
        # Список обновляется при каждом открытии, чтобы видеть только что созданные профили
        dropdown.focus(lambda: gr.update(choices=self.system.store.list_users()), None, dropdown)
        return dropdown

    # ---------- Профиль ----------

    def _build_profile_tab(self) -> None:
        user_id = gr.Textbox(label="Имя нового профиля")
        files = gr.File(
            label="Понравившиеся вещи (5–15 фото)", file_count="multiple", file_types=["image"], type="filepath"
        )
        build_button = gr.Button("Создать профиль", variant="primary")
        existing_user = self._user_dropdown("Или открыть существующий")
        description = gr.Markdown()
        gallery = gr.Gallery(label="Референсы", columns=5, height=300)

        build_button.click(self._on_build_profile, [user_id, files], [description, gallery])
        existing_user.change(self._on_show_profile, existing_user, [description, gallery])

    def _on_build_profile(self, user_id: str, file_paths: list[str] | None):
        if not user_id or not file_paths:
            raise gr.Error("Укажите имя профиля и загрузите фото")
        images = [Image.open(path).convert("RGB") for path in file_paths]
        self.system.profile_builder.build(user_id.strip(), images)
        return self._on_show_profile(user_id.strip())

    def _on_show_profile(self, user_id: str | None):
        if not user_id:
            return "", []
        profile = self.system.store.load_profile(user_id)
        return f"**Профиль стиля:** {profile.style_description}", [str(r.path) for r in profile.references]

    # ---------- Генерация ----------

    def _build_generation_tab(self) -> None:
        user_id = self._user_dropdown()
        request = gr.Textbox(label="Описание вещи", lines=2, placeholder="оверсайз-пальто цвета верблюжьей шерсти")
        strength = gr.Slider(
            0, 1, value=self.system.config.pipeline.style_strength, step=0.05, label="Сила стиля профиля"
        )
        generate_button = gr.Button("Сгенерировать", variant="primary")
        gallery = gr.Gallery(label="Результат", columns=2, height=520)
        report = gr.Markdown()
        with gr.Row():
            like_button = gr.Button("👍 Нравится")
            dislike_button = gr.Button("👎 Не нравится")
        feedback_status = gr.Markdown()
        result_state = gr.State(None)
        selected_index = gr.State(0)

        generate_button.click(
            self._on_generate, [user_id, request, strength], [gallery, report, result_state, selected_index]
        )
        gallery.select(self._on_gallery_select, None, selected_index)
        feedback_inputs = [user_id, result_state, selected_index]
        like_button.click(partial(self._on_feedback, liked=True), feedback_inputs, feedback_status)
        dislike_button.click(partial(self._on_feedback, liked=False), feedback_inputs, feedback_status)

    def _on_generate(self, user_id: str | None, request: str, strength: float):
        if not user_id or not request.strip():
            raise gr.Error("Выберите профиль и опишите вещь")
        settings = self.system.config.pipeline.with_overrides(style_strength=strength)
        result = self.system.generate(user_id, request, settings)
        images = [candidate.image for candidate in result.selected]
        return images, self.formatter.format(result), result, 0

    @staticmethod
    def _on_gallery_select(event: gr.SelectData) -> int:
        return event.index

    def _on_feedback(self, user_id: str, result: GenerationResult | None, index: int, liked: bool) -> str:
        if result is None:
            raise gr.Error("Сначала сгенерируйте изображение")
        candidate = result.selected[index]
        self.system.feedback.apply(user_id, candidate.image, result.spec, liked)
        verdict = "лайк" if liked else "дизлайк"
        return f"Профиль обновлён: {verdict} для варианта {index + 1}."

    # ---------- Пользовательское исследование (E5) ----------

    def _build_study_tab(self) -> None:
        gr.Markdown("Опишите вещь — покажем два варианта. Выберите тот, что больше в вашем стиле.")
        user_id = self._user_dropdown("Ваш профиль")
        request = gr.Textbox(label="Описание вещи", lines=2)
        start_button = gr.Button("Показать варианты", variant="primary")
        with gr.Row():
            image_a = gr.Image(label="A", type="pil", interactive=False)
            image_b = gr.Image(label="B", type="pil", interactive=False)
        choice = gr.Radio(["A", "B"], label="Какая вещь больше в вашем стиле?")
        with gr.Row():
            match_a = gr.Slider(1, 5, value=3, step=1, label="A: соответствует описанию")
            match_b = gr.Slider(1, 5, value=3, step=1, label="B: соответствует описанию")
        with gr.Row():
            realism_a = gr.Slider(1, 5, value=3, step=1, label="A: реалистичность")
            realism_b = gr.Slider(1, 5, value=3, step=1, label="B: реалистичность")
        save_button = gr.Button("Сохранить ответ")
        status = gr.Markdown()
        trial_state = gr.State(None)

        start_button.click(self._on_start_trial, [user_id, request], [image_a, image_b, trial_state, choice])
        save_button.click(
            self._on_save_answer, [trial_state, choice, match_a, match_b, realism_a, realism_b], status
        )

    def _on_start_trial(self, user_id: str | None, request: str):
        if not user_id or not request.strip():
            raise gr.Error("Выберите профиль и опишите вещь")
        trial = self.study.start_trial(user_id, request)
        first, second = trial.ordered_images()
        return first, second, trial, None

    def _on_save_answer(
        self, trial: StudyTrial | None, choice: str | None, match_a, match_b, realism_a, realism_b
    ) -> str:
        if trial is None or choice is None:
            raise gr.Error("Сначала получите варианты и выберите один из них")
        self.study.save_answer(trial, choice, (int(match_a), int(match_b)), (int(realism_a), int(realism_b)))
        return "Ответ сохранён, спасибо!"

    # ---------- Разметка ----------

    def _build_annotation_tab(self) -> None:
        gr.Markdown("Отметьте для каждого атрибута, выполнен ли он на картинке.")
        load_button = gr.Button("Начать / продолжить")
        progress = gr.Markdown()
        request = gr.Markdown()
        image = gr.Image(type="filepath", interactive=False, height=512)
        radios = [gr.Radio(LABELS, visible=False) for _ in range(MAX_ATTRIBUTES)]
        save_button = gr.Button("Сохранить и дальше", variant="primary")
        task_state = gr.State(None)

        outputs = [task_state, progress, request, image, *radios]
        load_button.click(self._show_next_task, None, outputs)
        save_button.click(self._on_save_annotation, [task_state, *radios], outputs)

    def _show_next_task(self):
        done, total = self.annotation.progress()
        task = self.annotation.next_task()
        if task is None:
            hidden = [gr.update(visible=False, value=None) for _ in range(MAX_ATTRIBUTES)]
            return None, f"Размечено {done} из {total}. Задач больше нет.", "", None, *hidden
        radios = [
            gr.update(visible=True, label=task.attributes[index].as_text(), value=None)
            if index < len(task.attributes)
            else gr.update(visible=False, value=None)
            for index in range(MAX_ATTRIBUTES)
        ]
        return task, f"Размечено {done} из {total}", f"**Запрос:** {task.request}", task.image_path, *radios

    def _on_save_annotation(self, task: AnnotationTask | None, *labels: str | None):
        if task is None:
            raise gr.Error("Нажмите «Начать / продолжить»")
        task_labels = list(labels[: len(task.attributes)])
        if any(label is None for label in task_labels):
            raise gr.Error("Отметьте все атрибуты")
        self.annotation.save(task, task_labels)
        return self._show_next_task()
