"""Opt-in, context-aware policy for known OCR false positives."""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass

from fontTools.unicodedata import script

_LANGUAGE_SCRIPTS: dict[str, frozenset[str]] = {
    "ar": frozenset({"Arab"}),
    "az": frozenset({"Latn"}),
    "el": frozenset({"Grek"}),
    "en": frozenset({"Latn"}),
    "he": frozenset({"Hebr"}),
    "ja": frozenset({"Hani", "Hira", "Kana"}),
    "ka": frozenset({"Geor"}),
    "pt": frozenset({"Latn"}),
    "ru": frozenset({"Cyrl"}),
    "zh": frozenset({"Hani"}),
}
def scripts_in_text(text: str) -> frozenset[str]:
    """ISO 15924 scripts of letters with a specific Unicode Script property."""
    return frozenset(script(ch) for ch in text if unicodedata.category(ch).startswith("L")) - {
        "Zyyy",
        "Zinh",
        "Zzzz",
    }


@dataclass(frozen=True, slots=True)
class RecognitionContext:
    """Expected page content, falling back to model capability when unknown."""

    page_scripts: frozenset[str] = frozenset()
    page_languages: frozenset[str] = frozenset()
    model_scripts: frozenset[str] = frozenset()
    model_languages: frozenset[str] = frozenset()

    @property
    def expected_scripts(self) -> frozenset[str]:
        page = self.page_scripts | _scripts_for_languages(self.page_languages)
        if page:
            return page
        return self.model_scripts | _scripts_for_languages(self.model_languages)


@dataclass(frozen=True, slots=True)
class FalsePositiveDecision:
    accepted: bool
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class FalsePositivePolicy:
    """Reject configured low-confidence readings only outside expected scripts.

    Empty ``readings`` is permissive. Page context takes precedence over broad
    model capability, and no context also stays permissive. This prevents a
    Latin-page icon guard from becoming a global CJK ban.
    """

    readings: frozenset[str] = frozenset()
    below_confidence: float = 0.6

    def __post_init__(self) -> None:
        if not 0.0 <= self.below_confidence <= 1.0:
            raise ValueError("below_confidence must be between 0 and 1")
        if any(not reading for reading in self.readings):
            raise ValueError("false-positive readings cannot be empty")

    def decide(
        self,
        text: str,
        confidence: float,
        context: RecognitionContext | None = None,
    ) -> FalsePositiveDecision:
        if text not in self.readings or confidence >= self.below_confidence:
            return FalsePositiveDecision(True)
        recognised_scripts = scripts_in_text(text)
        expected_scripts = context.expected_scripts if context is not None else frozenset()
        if not recognised_scripts or not expected_scripts or recognised_scripts & expected_scripts:
            return FalsePositiveDecision(True)
        return FalsePositiveDecision(
            False,
            "known low-confidence reading outside the expected page scripts",
        )


def _scripts_for_languages(languages: frozenset[str]) -> frozenset[str]:
    scripts = set()
    for language in languages:
        parts = language.split("-")
        base = parts[0].casefold()
        if len(parts) > 1 and len(parts[1]) == 4 and parts[1].isalpha():
            scripts.add(parts[1].title())
            continue
        scripts.update(_LANGUAGE_SCRIPTS.get(base, ()))
    return frozenset(scripts)


__all__ = [
    "FalsePositiveDecision",
    "FalsePositivePolicy",
    "RecognitionContext",
    "scripts_in_text",
]
