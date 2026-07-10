import subprocess
import sys
from pathlib import Path

from heimdall_vision.world.mock_scene import render_mock_scene_report, run_mock_scene_acceptance


def test_mock_scene_acceptance_is_tight(tmp_path: Path) -> None:
    result = run_mock_scene_acceptance(tmp_path)

    assert result.max_reprojection_error_px < 1e-5
    assert result.max_parametric_world_error_m < 1e-6
    assert result.max_lut_interpolation_error_m < 0.02
    assert {metric.model_type for metric in result.metrics} == {"pinhole", "fisheye"}
    assert "mock-fisheye" in render_mock_scene_report(result)


def test_mock_scene_noise_variant_degrades_gracefully(tmp_path: Path) -> None:
    result = run_mock_scene_acceptance(tmp_path, pixel_noise_sigma=0.3)

    assert 0.15 < result.max_reprojection_error_px < 0.6
    assert result.max_parametric_world_error_m < 0.2
    assert result.max_lut_interpolation_error_m < 0.03


def test_spike3_eval_script_writes_report(tmp_path: Path) -> None:
    report_path = tmp_path / "report.md"

    result = subprocess.run(
        [sys.executable, "scripts/spike3_world_model_eval.py", "--report-path", str(report_path)],
        check=False,
        text=True,
        capture_output=True,
    )

    assert result.returncode == 0
    report = report_path.read_text(encoding="utf-8")
    assert "Spike 3 World Model Mock-Scene Report" in report
    assert "mock-fisheye" in report
    assert "Noise sigma px" in report
    assert "LUT interp" in report
