"""Plate-text normalization and aggregate scoring."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

_LEGACY_HU_RE = re.compile(r"^[A-Z]{3}-\d{3}$")
_POST_2022_HU_RE = re.compile(r"^[A-Z]{2} [A-Z]{2}-\d{3}$")
_NON_ALNUM_RE = re.compile(r"[^A-Z0-9]+")
_WHITESPACE_RE = re.compile(r"\s+")


PlateFamily = str


@dataclass(frozen=True, slots=True)
class PlateTextComparison:
    """One prediction-vs-ground-truth comparison."""

    predicted: str | None
    ground_truth: str
    family: PlateFamily
    lax_match: bool
    strict_match: bool
    cer: float


@dataclass(slots=True)
class PlateTextMetricBucket:
    """Aggregate plate-text metrics for one family or overall."""

    count: int = 0
    lax_matches: int = 0
    strict_matches: int = 0
    cer_sum: float = 0.0

    def add(self, comparison: PlateTextComparison) -> None:
        self.count += 1
        self.lax_matches += int(comparison.lax_match)
        self.strict_matches += int(comparison.strict_match)
        self.cer_sum += comparison.cer

    @property
    def lax_accuracy(self) -> float:
        return self.lax_matches / self.count if self.count else 0.0

    @property
    def strict_accuracy(self) -> float:
        return self.strict_matches / self.count if self.count else 0.0

    @property
    def mean_cer(self) -> float:
        return self.cer_sum / self.count if self.count else 0.0

    def to_record(self) -> dict[str, int | float]:
        return {
            "count": self.count,
            "lax_matches": self.lax_matches,
            "strict_matches": self.strict_matches,
            "lax_accuracy": self.lax_accuracy,
            "strict_accuracy": self.strict_accuracy,
            "mean_cer": self.mean_cer,
        }


@dataclass(slots=True)
class PlateTextEvaluation:
    """Aggregate-only plate-text evaluation result."""

    overall: PlateTextMetricBucket = field(default_factory=PlateTextMetricBucket)
    by_family: dict[PlateFamily, PlateTextMetricBucket] = field(default_factory=dict)

    def add(self, comparison: PlateTextComparison) -> None:
        self.overall.add(comparison)
        self.by_family.setdefault(comparison.family, PlateTextMetricBucket()).add(comparison)

    def to_record(self) -> dict[str, object]:
        return {
            "overall": self.overall.to_record(),
            "by_family": {family: bucket.to_record() for family, bucket in sorted(self.by_family.items())},
        }


def lax_normalize_plate_text(value: str | None) -> str:
    """Uppercase and strip all non-alphanumerics for operational matching."""

    if value is None:
        return ""
    return _NON_ALNUM_RE.sub("", value.upper())


def strict_canonical_plate_text(value: str | None) -> str:
    """Uppercase, trim, and collapse whitespace while preserving separators."""

    if value is None:
        return ""
    return _WHITESPACE_RE.sub(" ", value.upper().strip())


def classify_plate_family(ground_truth: str) -> PlateFamily:
    """Classify Hungarian plate family from verbatim ground truth."""

    canonical = strict_canonical_plate_text(ground_truth)
    if _LEGACY_HU_RE.fullmatch(canonical):
        return "legacy"
    if _POST_2022_HU_RE.fullmatch(canonical):
        return "post_2022"
    return "special"


def compare_plate_text(predicted: str | None, ground_truth: str) -> PlateTextComparison:
    """Compare one plate prediction using the Spike 2 scoring rules."""

    predicted_lax = lax_normalize_plate_text(predicted)
    ground_truth_lax = lax_normalize_plate_text(ground_truth)
    predicted_strict = strict_canonical_plate_text(predicted)
    ground_truth_strict = strict_canonical_plate_text(ground_truth)
    return PlateTextComparison(
        predicted=predicted,
        ground_truth=ground_truth,
        family=classify_plate_family(ground_truth),
        lax_match=predicted_lax == ground_truth_lax,
        strict_match=predicted_strict == ground_truth_strict,
        cer=character_error_rate(predicted_lax, ground_truth_lax),
    )


def evaluate_plate_text_pairs(pairs: Iterable[tuple[str | None, str]]) -> PlateTextEvaluation:
    """Evaluate predictions as aggregate metrics only."""

    evaluation = PlateTextEvaluation()
    for predicted, ground_truth in pairs:
        evaluation.add(compare_plate_text(predicted, ground_truth))
    return evaluation


def character_error_rate(predicted: str, ground_truth: str) -> float:
    """Return Levenshtein distance divided by the ground-truth length."""

    if not ground_truth:
        return 0.0 if not predicted else float(len(predicted))
    return _levenshtein(predicted, ground_truth) / len(ground_truth)


def _levenshtein(left: str, right: str) -> int:
    if left == right:
        return 0
    if not left:
        return len(right)
    if not right:
        return len(left)

    previous = list(range(len(right) + 1))
    for left_index, left_char in enumerate(left, start=1):
        current = [left_index]
        for right_index, right_char in enumerate(right, start=1):
            current.append(
                min(
                    previous[right_index] + 1,
                    current[right_index - 1] + 1,
                    previous[right_index - 1] + int(left_char != right_char),
                )
            )
        previous = current
    return previous[-1]
