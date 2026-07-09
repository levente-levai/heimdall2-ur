import pytest

from heimdall_vision.eval import (
    character_error_rate,
    classify_plate_family,
    compare_plate_text,
    evaluate_plate_text_pairs,
    lax_normalize_plate_text,
    strict_canonical_plate_text,
)


@pytest.mark.parametrize(
    ("raw", "normalized"),
    [
        ("AA CT-910", "AACT910"),
        (" abc-123 ", "ABC123"),
        ("SOLAR-03", "SOLAR03"),
    ],
)
def test_lax_normalization_strips_non_alphanumerics(raw: str, normalized: str) -> None:
    assert lax_normalize_plate_text(raw) == normalized


def test_strict_canonicalization_preserves_separators() -> None:
    assert strict_canonical_plate_text(" aa   ct-910 ") == "AA CT-910"


@pytest.mark.parametrize(
    ("ground_truth", "family"),
    [
        ("ABC-123", "legacy"),
        ("AA CT-910", "post_2022"),
        ("MA 04-93", "special"),
        ("SOLAR-03", "special"),
    ],
)
def test_plate_family_comes_from_verbatim_ground_truth(ground_truth: str, family: str) -> None:
    assert classify_plate_family(ground_truth) == family


def test_compare_plate_text_reports_lax_and_cer() -> None:
    comparison = compare_plate_text("aact910", "AA CT-910")

    assert comparison.lax_match is True
    assert comparison.family == "post_2022"
    assert comparison.cer == 0.0


def test_character_error_rate_uses_lax_strings() -> None:
    assert character_error_rate("ABC123", "ABC124") == pytest.approx(1 / 6)


def test_evaluate_plate_text_pairs_returns_aggregate_only_metrics() -> None:
    evaluation = evaluate_plate_text_pairs(
        [
            ("ABC123", "ABC-123"),
            ("AA CT-910", "AA CT-910"),
            ("SOLAR03", "SOLAR-03"),
            ("MA 04-00", "MA 04-93"),
        ]
    )
    record = evaluation.to_record()

    assert record["overall"]["count"] == 4
    assert record["overall"]["lax_matches"] == 3
    assert "strict_matches" not in record["overall"]
    assert "strict_accuracy" not in record["overall"]
    assert set(record["by_family"]) == {"legacy", "post_2022", "special"}
    assert record["by_family"]["special"]["count"] == 2
