"""Configuration handling for irrad_spectroscopy.

The built-in defaults are institution-neutral (no detector registry, generic
calibration/background directory search, no regulatory backend, no spatial
response model).  A YAML file can override any subset via ``--config`` or
``load_config(path)``.  The HISKP/Bonn preset is shipped as
``irrad_spectroscopy/configs/hiskp.yaml`` and can be selected with
``--config hiskp``; a commented template for other institutes is
``configs/generic.yaml``.
"""
from copy import deepcopy
from pathlib import Path

import yaml

DEFAULT_CONFIG = {
    "detectors": {},
    "paths": {
        "detector_name_regex": r"(?:^|[_-])(D\d+)(?:[_-]|$)",
        "calibration_dirs": [
            "Calibration",
            "calibrations",
            "Calibrations",
            "Caliibrations",
        ],
        "background_dirs": [
            "background",
            "backgrounds",
            "Background",
            "Backgrounds",
            "Untergrund",
            "hintergrund",
        ],
        "background_keywords": ["background", "bg", "untergrund", "hintergrund"],
        "read_mass_from_metadata": True,
    },
    "calibration": {
        "anchors": [
            {"name": "K40", "energy": 1460.83},
            {"name": "Tl208", "energy": 2614.53},
            {"name": "Annih", "energy": 511.0},
        ],
        "rough_peaks": [511.062, 1460.8],
        "tolerance_prop": 0.05,
        "min_matches": 2,
    },
    "isotopes": {
        "search": [
            "48_V",
            "40_K",
            "137_Cs",
            "214_Bi",
            "214_Pb",
            "208_Tl",
            "22_Na",
            "54_Mn",
            "60_Co",
            "65_Zn",
            "59_Fe",
            "56_Co",
            "57_Co",
            "58_Co",
            "85_Sr",
            "108m_Ag",
            "110m_Ag",
            "134_Cs",
            "7_Be",
            "79_Kr",
            "82_Br",
            "122_Sb",
        ],
        "natural_background": {
            "annihilation_511": 511.062,
            "214_Bi_0": 1764.5,
            "214_Pb_0": 351.9,
            "208_Tl_0": 2614.5,
        },
        "natural_background_lines": {
            92.6: "234Th",
            186.21: "226Ra",
            238.63: "212Pb",
            295.22: "214Pb",
            351.93: "214Pb",
            511.0: "annihilation",
            583.19: "208Tl",
            609.31: "214Bi",
            860.56: "208Tl",
            911.20: "228Ac",
            968.97: "228Ac",
            1001.03: "234mPa",
            1120.29: "214Bi",
            1238.11: "214Bi",
            1764.49: "214Bi",
            2204.21: "214Bi",
            2614.51: "208Tl",
        },
    },
    "fitting": {
        "sigma_keV": 0.65,
        "sigma_bounds_keV": [0.3, 2.5],
        "mu_tolerance_keV": 3.0,
        "fit_half_sigma": 8.0,
        "fit_half_min_keV": 10.0,
        "fit_half_max_keV": 50.0,
        "peak_height_significance": 3.0,
        "quality": {
            "chi2_max": 5.0,
            "ratio_min": 0.15,
            "ratio_max": 5.0,
            "significance_min": 2.0,
        },
    },
    "auto_identify": {
        "min_significance": 4.0,
        "min_energy_keV": 20.0,
        "match_tolerance_keV": 0.8,
        "match_tolerance_frac": 0.0008,
        "line_probability_min": 0.05,
        "min_auto_add_energy_keV": 100.0,
        "min_co_lines": 2,
        "max_candidates": 5,
        "corroboration_probability_min": 0.02,
        "corroboration_fraction": 0.1,
    },
    "background_filter": {
        "sigma_window": 3.0,
        "min_window_keV": 1.5,
        "prominence_sigma": 3.0,
        "max_signal_ratio": 1.5,
        "sideband_sigma": 6.0,
        "sideband_min_keV": 4.0,
    },
    "regulatory": {
        "backend": "none",
    },
    "geometry": {
        "distance_cm": 30.0,
        "default_mass_g": 100.0,
        "contact_distance_cm": 1.0,
        "annual_hours": 8760.0,
    },
    "report": {
        "plotly_js": "https://cdn.plot.ly/plotly-2.35.0.min.js",
        "expected_lines": {
            "min_relative_probability": 0.05,
        },
    },
    "spatial_response": {},
}

_ACTIVE_CONFIG = deepcopy(DEFAULT_CONFIG)


def _deep_merge(base, override):
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_merge(base[key], value)
        else:
            base[key] = deepcopy(value)
    return base


def _normalize_config(cfg):
    lines = cfg.get("isotopes", {}).get("natural_background_lines", {})
    cfg["isotopes"]["natural_background_lines"] = {
        float(k): v for k, v in lines.items()
    }
    return cfg


def load_config(path=None, overrides=None):
    """Load YAML config over the built-in defaults and make it active.

    Parameters
    ----------
    path : str or Path, optional
        YAML file with overrides. May contain any subset of the defaults.
    overrides : dict, optional
        Additional dictionary overrides applied after the file.

    Returns
    -------
    dict
        The merged configuration (also set as the active process config).
    """
    global _ACTIVE_CONFIG
    cfg = deepcopy(DEFAULT_CONFIG)
    if path is not None:
        path = Path(path).expanduser()
        if not path.is_file():
            # Allow preset names like --config hiskp / --config generic
            configs_dir = Path(__file__).resolve().parent / "configs"
            for candidate in (
                configs_dir / str(path),
                configs_dir / f"{path}.yaml",
                configs_dir / f"{path}.yml",
            ):
                if candidate.is_file():
                    path = candidate
                    break
        with open(path, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        if not isinstance(data, dict):
            raise ValueError(f"Configuration file {path} must contain a mapping")
        _deep_merge(cfg, data)
    if overrides:
        _deep_merge(cfg, overrides)
    _ACTIVE_CONFIG = _normalize_config(cfg)
    return _ACTIVE_CONFIG


def get_config():
    """Return the currently active configuration dictionary."""
    return _ACTIVE_CONFIG


def reset_config():
    """Reset the active configuration to the built-in defaults."""
    return load_config(None)


def dump_config(path):
    """Write the active configuration to a YAML file."""
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(_ACTIVE_CONFIG, fh, sort_keys=False, allow_unicode=True)
