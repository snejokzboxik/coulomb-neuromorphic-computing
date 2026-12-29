"""Automated unit & data-integrity checks for V0.4 Physical Reservoir Computing."""
from __future__ import annotations

import csv
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/v04"))

from prc04_core import (  # noqa: E402
    CFG,
    G_NOM,
    OUT_DIR,
    build_drive,
    center,
    compute_ipc,
    evolve,
    fit_ridge,
    fit_transform_pca,
    initial,
    make_particles,
)


def _read(name: str) -> list[dict]:
    with (OUT_DIR / f"{name}.csv").open(newline="", encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


class PRC04Checks(unittest.TestCase):
    def test_causality_all_encodings(self):
        u_a = np.random.default_rng(19).uniform(-1.0, 1.0, 48)
        u_b = u_a.copy()
        u_b[24:] *= -1.0
        P = make_particles(2)
        x0 = initial(2, center(G_NOM, P, 260.0), 17)
        for enc in CFG["encodings"]:
            for tau in (0.0, 2.0):
                Sa, ra, ha = build_drive(u_a, encoding=enc, prep=12, tau_ms=tau, steps=32, v_slots=4)
                Sb, rb, hb = build_drive(u_b, encoding=enc, prep=12, tau_ms=tau, steps=32, v_slots=4)
                ya, sta = evolve(G_NOM, P, x0, Sa, ra, ha, 1, 0.0, 1.0, 0.0, 0, 0.0, 1)
                yb, stb = evolve(G_NOM, P, x0, Sb, rb, hb, 1, 0.0, 1.0, 0.0, 0, 0.0, 1)
                self.assertEqual(int(sta[0]), 0)
                self.assertEqual(int(stb[0]), 0)
                mult = 4 if enc == "time_code" else 1
                cut = (12 + 24) * mult * (32 // mult if tau > 0 else 1)
                np.testing.assert_array_equal(ya[: cut - 1], yb[: cut - 1])

    def test_no_test_leakage_ridge_and_pca(self):
        rng = np.random.default_rng(23)
        X1 = [rng.normal(size=(160, 12)), rng.normal(size=(80, 12)), rng.normal(size=(120, 12))]
        Y1 = [rng.normal(size=(160, 2)), rng.normal(size=(80, 2)), rng.normal(size=(120, 2))]
        _, pv1, al1 = fit_ridge(fit_transform_pca(X1, 6), Y1)
        X2 = [X1[0], X1[1], rng.normal(size=(120, 12)) * 100.0 - 50.0]
        Y2 = [Y1[0], Y1[1], rng.normal(size=(120, 2)) * 100.0]
        _, pv2, al2 = fit_ridge(fit_transform_pca(X2, 6), Y2)
        np.testing.assert_array_equal(pv1, pv2)
        np.testing.assert_array_equal(al1, al2)

    def test_ipc_surrogate_suppresses_noise(self):
        rng = np.random.default_rng(31)
        Xr = [rng.normal(size=(400, 12)), rng.normal(size=(200, 12)), rng.normal(size=(300, 12))]
        ur = [rng.uniform(-1.0, 1.0, 400 + 80), rng.uniform(-1.0, 1.0, 200 + 80), rng.uniform(-1.0, 1.0, 300 + 80)]
        res = compute_ipc(Xr, ur, wash=80, max_lag=10, n_surr=15, q=0.999, seed=111)
        self.assertLessEqual(res["IPC_tot_corr"], res["IPC_tot_raw"] + 1e-12)
        self.assertLess(res["IPC_tot_corr"], 0.25)

    def test_archived_v04_tables(self):
        checks = _read("audit_checks")
        self.assertEqual(len(checks), 25)
        self.assertTrue(all(int(r["passed"]) == 1 for r in checks))

        dop = _read("dop853_verify")
        self.assertEqual(len(dop), 8)
        for r in dop:
            self.assertLess(float(r["max_pos_diff_um"]), 1.0)
            self.assertGreater(float(r["readout_corr"]), 0.99999)

        mem = _read("memory_readouts")
        self.assertGreaterEqual(len(mem), 1000)

        bm = _read("benchmarks_main")
        self.assertGreaterEqual(len(bm), 4000)

        ctrl = _read("controls_matched")
        self.assertGreaterEqual(len(ctrl), 2000)
        # Verify uncoupled_free collapse was transparently logged
        self.assertTrue(any(r["model"] == "uncoupled_free" and int(r["status"]) == 2 for r in ctrl))

        # Verify key V0.4 scientific result: N=8 coords MC beats N=1 coords MC
        n8 = [float(r["MC_lin_corr"]) for r in mem if int(r["N"]) == 8 and r["encoding"] == "combined" and float(r["temp_K"]) == 296.0 and r["readout"] == "coords" and r["status"] == "0"]
        n1 = [float(r["MC_lin_corr"]) for r in mem if int(r["N"]) == 1 and r["encoding"] == "combined" and float(r["temp_K"]) == 296.0 and r["readout"] == "coords" and r["status"] == "0"]
        self.assertGreater(float(np.mean(n8)), float(np.mean(n1)) + 2.0)

        # Verify all expected companion tables exist and are non-empty
        for name in (
            "integrator_conv", "literature_platforms", "memory_lags", "memory_virtual",
            "memory_fading", "param_map_Af", "param_1d_sweeps", "param_encodings",
            "param_bandwidth", "dynamics_lyapunov", "dynamics_bifurcation", "dynamics_spectra",
            "robustness_sweep", "robustness_fps", "stats_summary",
        ):
            self.assertGreater(len(_read(name)), 0, name)

    def test_v04_exp_diagrams(self):
        exp_data = ROOT / "data/v04_exp"
        exp_fig = ROOT / "figures/v04_exp"
        for fn in ("trap_eq8_coords.csv", "waveforms_v04_sample.csv", "timecode_slots.csv", "figure_manifest.csv"):
            self.assertTrue((exp_data / fn).exists(), fn)
            self.assertGreater((exp_data / fn).stat().st_size, 50, fn)
        for base in ("fig01_apparatus", "fig02_six_control_circuits", "fig03_waveforms", "fig04_universal_architecture"):
            for ext in ("pdf", "svg", "png"):
                p = exp_fig / f"{base}.{ext}"
                self.assertTrue(p.exists(), p.name)
                self.assertGreater(p.stat().st_size, 1000, p.name)
        for tex in ("fig01_apparatus.tex", "fig02_circuits.tex", "fig03_waveforms.tex", "fig04_universal_arch.tex"):
            self.assertTrue((exp_fig / "sources" / tex).exists(), tex)
