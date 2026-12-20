# Персонализированная генерация одежды и аксессуаров

Система генерирует изображения вещи по текстовому описанию с учётом вкуса пользователя.
Модели не обучаются: персонализация строится на инференсе предобученных моделей.

## Как это работает

```mermaid
flowchart TD
    R[Референсы пользователя] --> D[Описатель — Qwen2.5-VL]
    R --> E[FashionCLIP]
    D --> P[(Профиль: текст + вектор + референсы)]
    E --> P
    Q[Запрос] --> I[Интерпретатор — Qwen2.5-VL]
    P --> I
    I --> S[Селектор референсов — FashionCLIP]
    P --> S
    I --> G[SDXL + IP-Adapter / InstantStyle]
    S --> G
    G --> C[Критик: VQA + FashionCLIP + PickScore]
    C -->|не выполнены обязательные атрибуты| I
    C --> UI[Gradio]
    UI -->|лайк / дизлайк| P
```

| Модуль | Файл |
|---|---|
| Конфигурация | `src/fashion_gen/config.py`, `configs/default.yaml` |
| Хранилище профилей (SQLite) | `src/fashion_gen/storage.py` |
| Модели: VLM-клиент, FashionCLIP, PickScore, генератор | `src/fashion_gen/models/` |
| Агенты: описатель, интерпретатор, селектор, критик | `src/fashion_gen/agents/` |
| Профиль и обратная связь | `src/fashion_gen/personalization/` |
| Пайплайн с циклом уточнения | `src/fashion_gen/pipeline.py` |
| Сборка системы | `src/fashion_gen/system.py` |
| Интерфейс: профиль, генерация, исследование, разметка | `src/fashion_gen/app/` |
| Эксперименты E1–E6 | `src/fashion_gen/experiments/` |

## Запуск на vast.ai (A100 40GB)

Шаблон инстанса — PyTorch (CUDA 12), диск не меньше 100 ГБ. Инстанс on-demand, не interruptible.

```bash
git clone <репозиторий> && cd clothing_fitting
bash scripts/setup_server.sh      # один раз: окружения vLLM и приложения
bash scripts/start_vllm.sh        # Qwen2.5-VL на порту 8000
bash scripts/start_app.sh --share # Gradio на порту 7860 + публичная ссылка
```

Веса моделей кэшируются в `/workspace/hf` (около 35 ГБ), повторно не скачиваются.
Без `--share` интерфейс открывается через SSH-туннель: `ssh -L 7860:localhost:7860 <инстанс>`.

## Эксперименты

1. Положите референсы пользователей в `data/users/` (см. `data/users/README.md`)
   и допишите запросы в `data/benchmark/prompts.csv` (около 60) и `edge_cases.csv`.
2. Прогоны (можно прерывать — продолжатся с места остановки):
   ```bash
   /workspace/venvs/app/bin/python scripts/run_benchmark.py profiles main
   /workspace/venvs/app/bin/python scripts/run_benchmark.py sweep feedback edge
   /workspace/venvs/app/bin/python scripts/run_benchmark.py ablations   # по желанию
   ```
3. Задачи для ручной разметки, затем разметка во вкладке «Разметка»:
   ```bash
   /workspace/venvs/app/bin/python scripts/make_annotation_tasks.py
   ```
4. Пользовательское исследование — вкладка «Исследование».
5. Таблицы и графики в `results/report/`:
   ```bash
   /workspace/venvs/app/bin/python scripts/analyze.py
   ```

| Эксперимент | Что показывает | Прогон |
|---|---|---|
| E1 | Точность атрибутов (критик и ручная разметка), согласие критика с человеком | `main`, `ablations` |
| E2 | Генерация ближе к стилю своего пользователя, чем чужого | `main` |
| E3 | Компромисс «стиль ↔ текст» при разной силе стиля | `sweep` |
| E4 | Профиль приближается к стилю пользователя по мере лайков | `feedback` |
| E5 | Слепой выбор участниками: свой профиль против чужого | вкладка «Исследование» |
| E6 | Время по этапам, память, стоимость запроса | `main` |
