"""Текстовый разбор результата генерации для интерфейса."""

from fashion_gen.schemas import CandidateReport, GenerationResult


class ReportFormatter:
    """Показывает, какие атрибуты выполнены и что взято из профиля."""

    def format(self, result: GenerationResult) -> str:
        lines = [
            f"**Промпт:** {result.spec.prompt}",
            f"**Из профиля:** {', '.join(result.spec.profile_additions) or '—'}",
            f"**Итераций генерации:** {result.iterations}, **время:** {result.timings['total']:.1f} с",
        ]
        for position, candidate in enumerate(result.selected, 1):
            lines.append(f"\n**Вариант {position}**")
            lines.append(self._format_candidate(candidate))
        return "\n".join(lines)

    @staticmethod
    def _format_candidate(candidate: CandidateReport) -> str:
        checks = ", ".join(
            f"{'✓' if check.passed else '✗'} {check.attribute.as_text()}" for check in candidate.checks
        )
        return (
            f"{checks}\n\n"
            f"соответствие тексту {candidate.text_similarity:.3f} · "
            f"стиль профиля {candidate.style_similarity:.3f} · "
            f"эстетика {candidate.aesthetic:.3f} · итог {candidate.total:.3f}"
        )
