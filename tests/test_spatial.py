import numpy as np

from irrad_spectroscopy.spatial import SpatialRecord, fit_spatial_model, load_manifest


def test_fit_spatial_model_recovers_parameters():
    rng = np.random.default_rng(0)
    k, a, q = 10.0, 2.5, 0.8

    def response(d, u, v):
        deff = d + a
        r2 = deff ** 2 + u ** 2 + v ** 2
        return k * deff ** q / r2 ** ((2.0 + q) / 2.0)

    records = []
    for d in (30.0, 40.0, 50.0):
        for u in (-20.0, -10.0, 0.0, 10.0, 20.0):
            for v, group in ((0.0, "std"), (12.5, "top"), (-12.5, "bot")):
                rate = response(d, u, v) * (1.0 + rng.normal(0, 0.01))
                records.append(
                    SpatialRecord(
                        path=None, group=group, d=d, u=u, v=v,
                        rate=rate, live=600.0, net_counts=rate * 600.0,
                        energy=344.28,
                    )
                )

    model = fit_spatial_model(records, fit_group_offsets=False)
    assert abs(model.a - a) < 0.5
    assert abs(model.q - q) < 0.15
    assert model.rms_log < 0.05

    g_small = model.rectangle_factor(5.0, 5.0, 30.0)
    g_large = model.rectangle_factor(80.0, 80.0, 30.0)
    assert 0.9 < g_small <= 1.0
    assert 0.0 < g_large < g_small
    assert model.rectangle_factor(40.0, 30.0, 40.0) < model.rectangle_factor(40.0, 30.0, 30.0)


def test_load_manifest_resolves_paths(tmp_path):
    spe_dir = tmp_path / "posA"
    spe_dir.mkdir()
    (spe_dir / "spec.Spe").write_text("dummy")
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("path,d,u,v,group\nposA,30,10,0,plane\n")

    entries = load_manifest(manifest, tmp_path)
    assert len(entries) == 1
    assert entries[0]["path"] == spe_dir / "spec.Spe"
    assert entries[0]["d"] == 30.0
    assert entries[0]["u"] == 10.0
    assert entries[0]["group"] == "plane"


def test_hiskp_spatial_config_and_interpolation():
    from irrad_spectroscopy.config import load_config, reset_config
    from irrad_spectroscopy.spatial import (
        configured_rectangle_factors,
        rectangle_factor_from_config,
        spatial_section_for_detector,
    )

    cfg = load_config("irrad_spectroscopy/configs/hiskp.yaml")
    try:
        sec = spatial_section_for_detector(cfg["spatial_response"], detector="D1")
        factors = dict(configured_rectangle_factors(sec, 40.0, 10.0, 30.0))
        assert 0.85 < factors[344.28] < 0.87
        assert 0.87 < factors[1408.0] < 0.90
        # linear interpolation in energy
        g_mid = rectangle_factor_from_config(sec, 40.0, 10.0, 30.0, energy=876.0)
        assert min(factors.values()) < g_mid < max(factors.values())
    finally:
        reset_config()
