"""Tests for YAML configuration handling."""
from irrad_spectroscopy.config import get_config, load_config, reset_config


def test_default_config_available():
    cfg = load_config(None)
    assert cfg["geometry"]["distance_cm"] == 30.0
    assert cfg["regulatory"]["backend"] == "none"
    assert cfg["spatial_response"] == {}
    reset_config()


def test_hiskp_preset_available():
    cfg = load_config("hiskp")
    assert "D1" in cfg["detectors"]
    assert cfg["regulatory"]["backend"] == "strlschv_de"
    assert "D1" in cfg["spatial_response"]
    reset_config()


def test_yaml_override_and_merge(tmp_path):
    cfg_file = tmp_path / "cfg.yaml"
    cfg_file.write_text(
        "geometry:\n  distance_cm: 50\nregulatory:\n  backend: none\n"
    )
    cfg = load_config(cfg_file)
    assert cfg["geometry"]["distance_cm"] == 50
    assert cfg["geometry"]["default_mass_g"] == 100.0
    assert cfg["regulatory"]["backend"] == "none"
    assert get_config()["geometry"]["distance_cm"] == 50
    reset_config()


def test_detector_registry_from_config(tmp_path):
    cfg_file = tmp_path / "cfg.yaml"
    cfg_file.write_text(
        "detectors:\n  HPGeX: {serial: '99999999', detnum: '9'}\n"
        "paths:\n  detector_name_regex: '(?:^|[_-])(HPGeX|D\\d+)(?:[_-]|$)'\n"
    )
    load_config(cfg_file)
    from irrad_spectroscopy.spec_utils import detect_detector

    spe = tmp_path / "sample_HPGeX_30cm.Spe"
    spe.write_text("dummy")
    assert detect_detector(spe) == "HPGeX"
    reset_config()
