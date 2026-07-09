from pathlib import Path

from heimdall_vision.config import load_config


def test_sample_configs_validate() -> None:
    paths = sorted(Path("config").glob("*.yaml"))
    assert paths
    for path in paths:
        config = load_config(path)
        assert config.name
        assert config.device.type in {"cpu", "cuda", "auto"}

