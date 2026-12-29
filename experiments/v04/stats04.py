"""Stage 8 (stats): paired bootstrap CIs, exact permutation tests, Holm-Bonferroni correction, and environment snapshot."""
from __future__ import annotations

import csv
import json
import platform
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/v04"


def _read(name: str) -> list[dict]:
    with (OUT / f"{name}.csv").open(newline="", encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


def _paired_test(a: np.ndarray, b: np.ndarray, seed: int = 42, n_boot: int = 20000):
    """Test H0: mean(a - b) == 0 via paired bootstrap CI & sign-flip permutation p-value."""
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    n = len(diff)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    bmeans = diff[idx].mean(axis=1)
    lo, hi = np.percentile(bmeans, [2.5, 97.5])
    obs = abs(float(diff.mean()))
    if n <= 12:
        # Exact sign-flip enumeration (2^12 = 4096)
        bits = ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1) * 2 - 1
        perm = np.abs((bits * diff[None, :]).mean(axis=1))
        pval = float(np.mean(perm >= obs - 1e-12))
    else:
        signs = rng.choice([-1.0, 1.0], size=(n_boot, n))
        perm = np.abs((signs * diff[None, :]).mean(axis=1))
        pval = float((np.sum(perm >= obs - 1e-12) + 1) / (n_boot + 1))
    return float(diff.mean()), float(lo), float(hi), pval, n


def _holm(rows: list[dict]) -> list[dict]:
    m = len(rows)
    order = sorted(range(m), key=lambda i: rows[i]["p_raw"])
    running = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, rows[idx]["p_raw"] * (m - rank))
        running = max(running, adj)
        rows[idx]["p_holm"] = running
    return rows


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tests = []

    mem = _read("memory_readouts")
    ctrl = _read("controls_matched")
    enc = _read("param_encodings")
    rob = _read("robustness_sweep")

    def add_pair(label, group, vals_a, vals_b, seed_offset):
        keys = sorted(set(vals_a) & set(vals_b))
        if len(keys) < 3:
            return
        a = np.array([vals_a[k] for k in keys], dtype=float)
        b = np.array([vals_b[k] for k in keys], dtype=float)
        md, lo, hi, p, n = _paired_test(a, b, seed=42 + seed_offset)
        tests.append(dict(
            comparison=label, group=group, n_pairs=n,
            mean_a=float(a.mean()), mean_b=float(b.mean()),
            diff_a_minus_b=md, ci_low=lo, ci_high=hi, p_raw=p, p_holm=np.nan,
        ))

    # 1. Readout & particle count effects (memory_readouts)
    for idx, n in enumerate((2, 4, 8)):
        a = {int(r["seed"]): float(r["IPC_nl_corr"]) for r in mem if int(r["N"]) == n and r["encoding"] == "combined" and float(r["temp_K"]) == 296.0 and r["readout"] == "moments" and r["status"] == "0"}
        b = {int(r["seed"]): float(r["IPC_nl_corr"]) for r in mem if int(r["N"]) == n and r["encoding"] == "combined" and float(r["temp_K"]) == 296.0 and r["readout"] == "com" and r["status"] == "0"}
        add_pair(f"N={n}_moments_vs_com_IPC_nl", "readout", a, b, idx)

    for idx, task in enumerate(("MC_lin_corr", "IPC_nl_corr")):
        a8 = {int(r["seed"]): float(r[task]) for r in mem if int(r["N"]) == 8 and r["encoding"] == "combined" and float(r["temp_K"]) == 296.0 and r["readout"] == "coords" and r["status"] == "0"}
        a1 = {int(r["seed"]): float(r[task]) for r in mem if int(r["N"]) == 1 and r["encoding"] == "combined" and float(r["temp_K"]) == 296.0 and r["readout"] == "coords" and r["status"] == "0"}
        add_pair(f"N8_vs_N1_coords_{task}", "scaling", a8, a1, 10 + idx)

    # 2. Causal role of Coulomb interaction (controls_matched, D=6, N=8)
    for idx, (ref_m, task) in enumerate([
        ("local_input_fd", "MC_lin_corr"),
        ("local_input_fd", "IPC_nl_corr"),
        ("local_input_fd", "narma10"),
        ("uncoupled_free", "IPC_nl_corr"),
        ("uncoupled_pinned", "IPC_nl_corr"),
        ("esn_0.85", "MC_lin_corr"),
        ("esn_0.85", "IPC_nl_corr"),
        ("esn_0.85", "narma10"),
    ]):
        n_ref_b = 0 if ref_m == "esn_0.85" else 8
        a = {int(r["seed"]): float(r["value"]) for r in ctrl if r["model"] == "coulomb_full_lin" and r["dim_group"] == "D=6" and int(r["N_ref"]) == 8 and r["task"] == task}
        b = {int(r["seed"]): float(r["value"]) for r in ctrl if r["model"] == ref_m and r["dim_group"] == "D=6" and int(r["N_ref"]) == n_ref_b and r["task"] == task}
        add_pair(f"N8_coulomb_lin_vs_{ref_m}_{task}", "controls_D6", a, b, 20 + idx)

    # Full-coords N=8 Coulomb vs local_input_fd and uncoupled_free
    for idx, (ref_m, task) in enumerate([("local_input_fd", "IPC_nl_corr"), ("uncoupled_free", "IPC_nl_corr"), ("uncoupled_pinned", "IPC_nl_corr")]):
        a = {int(r["seed"]): float(r["value"]) for r in ctrl if r["model"] == "coulomb_full_coords" and r["dim_group"] == "D=24" and int(r["N_ref"]) == 8 and r["task"] == task}
        b = {int(r["seed"]): float(r["value"]) for r in ctrl if r["model"] == ref_m and r["dim_group"] == "D=24" and int(r["N_ref"]) == 8 and r["task"] == task}
        add_pair(f"N8_coulomb_D24_vs_{ref_m}_{task}", "controls_D24", a, b, 40 + idx)

    # 3. Encoding comparisons (N=8)
    for idx, e2 in enumerate(("am", "cap", "fm", "dip_cap")):
        a = {int(r["seed"]): float(r["IPC_tot_corr"]) for r in enc if int(r["N"]) == 8 and r["encoding"] == "combined" and r["status"] == "0"}
        b = {int(r["seed"]): float(r["IPC_tot_corr"]) for r in enc if int(r["N"]) == 8 and r["encoding"] == e2 and r["status"] == "0"}
        add_pair(f"N8_combined_vs_{e2}_IPC_tot", "encoding", a, b, 50 + idx)

    # 4. Reload transfer (coords vs shape9) & recalibration (frozen vs recal900)
    a_sh = {int(r["device"]): float(r["MC_frozen"]) for r in rob if int(r["N"]) == 8 and r["perturbation"] == "reload_new" and r["readout"] == "shape9" and r["status"] == "0"}
    b_co = {int(r["device"]): float(r["MC_frozen"]) for r in rob if int(r["N"]) == 8 and r["perturbation"] == "reload_new" and r["readout"] == "coords" and r["status"] == "0"}
    add_pair("N8_reload_shape9_vs_coords_MC_frozen", "robustness", a_sh, b_co, 60)

    for idx, (pert, lv) in enumerate([("charge", 0.02), ("diam", 0.02), ("flow_mms", 2.0), ("oseen", 0.0)]):
        a_rc = {int(r["device"]): float(r["MC_recal900"]) for r in rob if int(r["N"]) == 8 and r["perturbation"] == pert and abs(float(r["level"]) - lv) < 1e-9 and r["readout"] == "coords" and r["status"] == "0"}
        b_fr = {int(r["device"]): float(r["MC_frozen"]) for r in rob if int(r["N"]) == 8 and r["perturbation"] == pert and abs(float(r["level"]) - lv) < 1e-9 and r["readout"] == "coords" and r["status"] == "0"}
        add_pair(f"N8_{pert}_{lv}_recal900_vs_frozen_MC", "robustness", a_rc, b_fr, 65 + idx)

    # Apply Holm-Bonferroni correction across ALL tests
    tests = _holm(tests)
    with (OUT / "stats_summary.csv").open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(tests[0].keys()))
        w.writeheader()
        w.writerows(tests)

    env = dict(
        python=platform.python_version(),
        platform=platform.platform(),
        versions={k: version(k) for k in ("numpy", "scipy", "numba", "scikit-learn", "matplotlib")},
        n_hypothesis_tests=len(tests),
        n_sig_holm_005=sum(1 for r in tests if r["p_holm"] < 0.05),
    )
    (OUT / "environment.json").write_text(json.dumps(env, indent=2), encoding="utf-8")
    print(f"[stats04] Computed {len(tests)} paired tests ({env['n_sig_holm_005']} significant at Holm p<0.05).", flush=True)
    for r in tests:
        sig = "*" if r["p_holm"] < 0.05 else " "
        print(f" {sig} {r['comparison']:<44} diff={r['diff_a_minus_b']:+.3f} [{r['ci_low']:+.3f},{r['ci_high']:+.3f}] pH={r['p_holm']:.4f}", flush=True)


if __name__ == "__main__":
    if (Path(__file__).resolve().parents[2] / "run_prc04.py").exists():
        raise SystemExit("Use run_prc04.py with a new run ID to protect the archive.")
    main()
