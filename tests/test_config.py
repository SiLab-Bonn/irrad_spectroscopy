"""Tests for YAML configuration handling."""
from irrad_spectroscopy.config import get_config, load_config, reset_config


def test_default_config_available():
    cfg = load_config(None)
    assert cfg["geometry"]["distance_cm"] == 30.0
    assert cfg["regulatory"]["backend"] == "strlschv_de"
    assert "D1" in cfg["spatial_response"]
    assert "D1" in cfg["detectors"]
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


def test_default_is_bundled_hiskp_even_when_cwd_shadows(tmp_path, monkeypatch):
    # A custom YAML in the working directory must not shadow the default.
    (tmp_path / "hiskp.yaml").write_text("regulatory:\n  backend: none\n")
    monkeypatch.chdir(tmp_path)
    cfg = reset_config()
    assert "D1" in cfg["detectors"]
    assert cfg["regulatory"]["backend"] == "strlschv_de"
    assert cfg["compton"]["mode"] == "auto"
    assert cfg["compton"]["shadow_fit"] is True
    estimation = cfg["compton"]["estimation"]
    assert estimation == {
        "enabled": True,
        "local_refit": True,
        "suppress_continuum": True,
        "full_spectrum": True,
        "calibration_file": None,
        "max_chi2_red": 2.0,
        "max_activity_pull": 3.0,
    }
    assert get_config()["regulatory"]["backend"] == "strlschv_de"


def test_initial_config_is_hiskp():
    import importlib
    import irrad_spectroscopy.config as config_module

    importlib.reload(config_module)
    cfg = config_module.get_config()
    assert "D1" in cfg["detectors"]
    assert cfg["compton"]["estimation"]["enabled"] is True
    config_module.reset_config()


def test_generic_uses_neutral_base_not_hiskp():
    cfg = load_config("generic")
    assert cfg["detectors"] == {}
    assert cfg["spatial_response"] == {}
    assert cfg["regulatory"]["backend"] == "none"
    assert cfg["compton"]["estimation"]["enabled"] is False
    reset_config()


def test_custom_yaml_uses_neutral_base_not_hiskp(tmp_path):
    cfg_file = tmp_path / "custom.yaml"
    cfg_file.write_text("geometry:\n  distance_cm: 42\n")
    cfg = load_config(cfg_file)
    assert cfg["detectors"] == {}
    assert cfg["spatial_response"] == {}
    assert cfg["regulatory"]["backend"] == "none"
    assert cfg["geometry"]["distance_cm"] == 42
    reset_config()


def test_relative_estimation_calibration_resolves_to_yaml_dir(tmp_path):
    cfg_dir = tmp_path / "cfgdir"
    nested = tmp_path / "elsewhere"
    cfg_dir.mkdir()
    nested.mkdir()
    cfg_file = cfg_dir / "custom.yaml"
    cfg_file.write_text(
        "compton:\n  estimation:\n    enabled: true\n"
        "    calibration_file: cal/my.response.json\n"
    )
    old_cwd = __import__("os").getcwd()
    try:
        __import__("os").chdir(nested)
        cfg = load_config(cfg_file)
    finally:
        __import__("os").chdir(old_cwd)
    assert cfg["compton"]["estimation"]["calibration_file"] == str(
        (cfg_dir / "cal/my.response.json").resolve()
    )
    reset_config()
