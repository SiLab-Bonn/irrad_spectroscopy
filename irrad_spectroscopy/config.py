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
        "calibration_keywords": ["calib", "calibration", "eich"],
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
        "line_match_tolerance_keV": 2.0,
        "line_match_tolerance_frac": 0.001,
        "line_match_sigma": 2.0,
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
    "compton": {
        "mode": "auto",
        "shadow_fit": True,
        "estimation": {
            "enabled": False,
            "local_refit": True,
            "suppress_continuum": True,
            "full_spectrum": True,
            "calibration_file": None,
            "max_chi2_red": 2.0,
            "max_activity_pull": 3.0,
        },
        "screening": {
            "min_parent_significance": 30.0,
            "min_parent_count_fraction": 0.05,
            "min_continuum_significance": 5.0,
            "min_edge_significance": 4.0,
            "min_backscatter_significance": 4.0,
            "min_supporting_indicators": 2,
        },
        "response": {
            "max_parents": 3,
            "min_energy_keV": 20.0,
            "backscatter_sigma_keV": 3.0,
            "backscatter_tail_keV": 10.0,
            "multiple_power": 2.0,
            "detectors": {},
        },
        "min_parent_significance": 10.0,
        "n_sigma": 3.0,
        "margin_keV": {"edge": 2.0, "backscatter": 4.0},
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
        # Naturally single-line nuclides (e.g. Cr-51, Mn-54, Zn-65) have no
        # co-lines to corroborate them.  They are accepted only for strong,
        # tightly matching peaks and are flagged as single-line identifications.
        "single_line_tolerance_keV": 0.5,
        "single_line_tolerance_frac": 0.0005,
        "single_line_probability_min": 0.05,
        "single_line_min_significance": 10.0,
        # Consider all passing candidates of an unassigned peak, not only the
        # highest-scoring one, so competing hypotheses survive to the global fit.
        "add_all_passing_candidates": False,
    },
    "hypothesis": {
        # Include plausible unassigned-peak candidates in the global NNLS solver
        # even if they were not auto-added to the isotope search list.
        "include_candidate_pool": False,
        "candidate_min_significance": 10.0,
        # Demote a fitted line if its individual activity disagrees with the
        # isotope activity from the global fit by more than this factor.
        "line_consistency_factor": 100.0,
        "line_consistency_sigma": 5.0,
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
        "reference_warning_days": 30.0,
        "plotly_js": "https://cdn.plot.ly/plotly-2.35.0.min.js",
        "expected_lines": {
            "min_relative_probability": 0.05,
        },
        "background_mismatch": {
            "ratio_min": 0.67,
            "ratio_max": 1.5,
        },
        "laufzettel": {
            "enabled": False,
            "template": None,
            "compile_pdf": True,
        },
    },
    "spatial_response": {},
}

BUNDLED_CONFIG_DIR = Path(__file__).resolve().parent / "configs"
DEFAULT_BUNDLED_CONFIG = BUNDLED_CONFIG_DIR / "hiskp.yaml"

# Set after the loader is defined so the initial active configuration is the
# bundled HISKP preset, independent of the current working directory.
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


def _resolve_preset(path):
    """Resolve bundled preset names (hiskp, generic) to package files."""
    name = str(path)
    for candidate in (
        BUNDLED_CONFIG_DIR / name,
        BUNDLED_CONFIG_DIR / f"{name}.yaml",
        BUNDLED_CONFIG_DIR / f"{name}.yml",
    ):
        if candidate.is_file():
            return candidate
    return None


def _resolve_estimation_calibration(cfg, yaml_path):
    """Resolve relative compton.estimation.calibration_file against the YAML."""
    compton = cfg.get("compton")
    if not isinstance(compton, dict):
        return
    estimation = compton.get("estimation")
    if not isinstance(estimation, dict):
        return
    value = estimation.get("calibration_file")
    if not value:
        return
    p = Path(str(value)).expanduser()
    if not p.is_absolute():
        p = (Path(yaml_path).resolve().parent / p).resolve()
    estimation["calibration_file"] = str(p)


def _resolve_laufzettel_template(cfg, yaml_path):
    """Resolve a relative Laufzettel template path.

    Relative paths are checked against the package directory first (so the
    bundled HISKP template works regardless of the working directory), then
    against the YAML file directory for site-specific overrides.
    """
    report = cfg.get("report")
    if not isinstance(report, dict):
        return
    laufzettel = report.get("laufzettel")
    if not isinstance(laufzettel, dict):
        return
    value = laufzettel.get("template")
    if not value:
        return
    p = Path(str(value)).expanduser()
    if not p.is_absolute():
        package_candidate = Path(__file__).resolve().parent / p
        yaml_candidate = Path(yaml_path).resolve().parent / p
        if package_candidate.is_file():
            p = package_candidate
        elif yaml_candidate.is_file():
            p = yaml_candidate
        else:
            p = package_candidate
    laufzettel["template"] = str(p)


def load_config(path=None, overrides=None):
    """Load YAML config and make it active.

    With no path the bundled ``hiskp.yaml`` preset is loaded over the neutral
    built-in defaults. Explicit YAML files and the ``generic`` preset start
    from the neutral built-in defaults instead, so they never inherit the
    HISKP detector registry, spatial response or regulatory backend.

    Parameters
    ----------
    path : str or Path, optional
        YAML file or bundled preset name (hiskp, generic). May contain any
        subset of the defaults.
    overrides : dict, optional
        Additional dictionary overrides applied after the file.

    Returns
    -------
    dict
        The merged configuration (also set as the active process config).
    """
    global _ACTIVE_CONFIG
    cfg = deepcopy(DEFAULT_CONFIG)
    if path is None:
        yaml_path = DEFAULT_BUNDLED_CONFIG
    else:
        yaml_path = Path(path).expanduser()
        preset = _resolve_preset(path)
        # Bare bundled preset names always win over files shadowing them in cwd.
        if preset is not None and yaml_path.name == str(path):
            yaml_path = preset
        elif not yaml_path.is_file() and preset is not None:
            yaml_path = preset
    if path is not None or yaml_path.is_file():
        with open(yaml_path, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        if not isinstance(data, dict):
            raise ValueError(f"Configuration file {yaml_path} must contain a mapping")
        _deep_merge(cfg, data)
        _resolve_estimation_calibration(cfg, yaml_path)
        _resolve_laufzettel_template(cfg, yaml_path)
    if overrides:
        _deep_merge(cfg, overrides)
    _ACTIVE_CONFIG = _normalize_config(cfg)
    return _ACTIVE_CONFIG


def get_config():
    """Return the currently active configuration dictionary."""
    return _ACTIVE_CONFIG


def reset_config():
    """Reset the active configuration to the default bundled HISKP preset."""
    return load_config(None)


def dump_config(path):
    """Write the active configuration to a YAML file."""
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(_ACTIVE_CONFIG, fh, sort_keys=False, allow_unicode=True)


# Initial active configuration is the bundled HISKP preset, independent of cwd.
_ACTIVE_CONFIG = _deep_merge(
    deepcopy(DEFAULT_CONFIG),
    yaml.safe_load(DEFAULT_BUNDLED_CONFIG.read_text(encoding="utf-8")) or {},
)
_resolve_laufzettel_template(_ACTIVE_CONFIG, DEFAULT_BUNDLED_CONFIG)
_ACTIVE_CONFIG = _normalize_config(_ACTIVE_CONFIG)
