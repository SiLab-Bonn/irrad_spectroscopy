#!/usr/bin/env python
"""Reproducible synthetic validation sweep for the detector-response fit."""

import csv
import sys

import numpy as np

from irrad_spectroscopy.compton import compton_edge_energy
from irrad_spectroscopy.compton_response import (
    response_templates,
    review_detector_response,
)

SIGMA = 0.5
PARENT = 320.2
SETTINGS = {"backscatter_tail_keV": 7.0}
SCALES = {"single": 80000, "backscatter": 26000, "multiple": 15000}
SEEDS = (0, 1, 2, 3, 4)
SCENARIOS = ("noise_only", "parent_only", "on_edge", "below_edge", "above_edge", "mismatched_width")
OFFSETS = {"on_edge": 0.0, "below_edge": -1.5, "above_edge": 1.5, "mismatched_width": 0.0}


def _peak(mu, height, sigma=SIGMA):
    return {"peak_fit": {"popt": (mu, sigma, height), "perr": (0.01, 0.003, 5)}}


def _synthesise(scenario, seed, centres):
    rng = np.random.default_rng(seed)
    x = np.arange(20, 350, 0.2)
    y = np.full(x.size, 60.0)
    found = {}
    truth = None
    if scenario != "noise_only":
        y += 5000 * np.exp(-0.5 * ((x - PARENT) / SIGMA) ** 2)
        found["parent"] = _peak(PARENT, 5000)
    if scenario not in ("noise_only", "parent_only"):
        # Mismatched case injects only the broader true detector response.
        width = 0.9 if scenario == "mismatched_width" else SIGMA
        for key, shape in response_templates(x, PARENT, width, SETTINGS).items():
            y += SCALES[key] * shape
        mu = compton_edge_energy(PARENT) + OFFSETS[scenario]
        line = 120 * np.exp(-0.5 * ((x - mu) / SIGMA) ** 2)
        y += line
        truth = float(line.sum())
        line_mu = mu if centres == "known" else mu + rng.normal(0, 0.05)
        found["line"] = _peak(line_mu, 120)
    y += rng.normal(0, 3, x.size)
    return x, y, truth, found


def run():
    rows = []
    for scenario in SCENARIOS:
        centre_modes = ("jittered", "known") if scenario in OFFSETS else ("none",)
        for centres in centre_modes:
            counts = {"fitted": 0, "poor_fit": 0, "not_triggered": 0, "unavailable": 0}
            biases = []
            triggered = 0
            for seed in SEEDS:
                x, y, truth, found = _synthesise(scenario, seed, centres)
                cfg = {"mode": "auto", "response": {"detectors": {"D1": SETTINGS}}}
                res = review_detector_response(
                    x, y, np.full_like(x, 3.0), found, [], SIGMA, cfg, "D1"
                )
                triggered += any(p["selected"] for p in res["screening"])
                status = res["status"]
                counts[status] = counts.get(status, 0) + 1
                if truth is not None and status in ("fitted", "poor_fit"):
                    recovered = [
                        ln.get("area_counts")
                        for ln in res.get("lines", [])
                        if ln.get("peak_id") == "line"
                    ]
                    if recovered and recovered[0] is not None:
                        biases.append(recovered[0] / truth - 1.0)
            rows.append(
                {
                    "scenario": scenario,
                    "mode": "auto",
                    "centres": centres,
                    "seeds": len(SEEDS),
                    "trigger_rate": f"{triggered / len(SEEDS):.3f}",
                    "fitted": counts["fitted"],
                    "poor_fit": counts["poor_fit"],
                    "not_triggered": counts["not_triggered"],
                    "unavailable": counts["unavailable"],
                    "line_area_rel_bias_mean": "" if not biases else f"{np.mean(biases):+.4f}",
                    "line_area_abs_rel_bias_max": (
                        "" if not biases else f"{np.max(np.abs(biases)):.4f}"
                    ),
                }
            )
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    run()
