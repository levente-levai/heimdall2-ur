from pathlib import Path

from heimdall_vision.config import load_config


def test_sample_configs_validate() -> None:
    paths = sorted(Path("config").glob("*.yaml"))
    assert paths
    for path in paths:
        config = load_config(path)
        assert config.name
        assert config.device.type in {"cpu", "cuda", "auto"}


def test_gate_config_validates() -> None:
    config = load_config("config/gate-phase1.yaml")

    assert config.pipeline == "gate"
    assert config.output.gate_events_jsonl_path is not None
    assert config.gate.vehicle_model.provider == "fake"
    assert config.gate.calibration.pixel_width_m == 0.02
    assert config.gate.privacy.hash_salt_env == "HEIMDALL_PLATE_HASH_SALT"
    assert [bucket.name for bucket in config.gate.size_buckets] == ["small", "mid", "large"]
