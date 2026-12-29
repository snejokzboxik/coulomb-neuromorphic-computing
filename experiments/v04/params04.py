"""Stage 4 (parameters): 2D (A,f) map, 1D physical sweeps, encoding comparison, and finite bandwidth filter."""
from __future__ import annotations

import csv
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/v04"))

from prc04_core import (  # noqa: E402
    CFG,
    OUT_DIR,
    RHO_AIR,
    ETA_AIR,
    compute_ipc,
    eval_metric,
    extract_readouts,
    fit_ridge,
    make_iid_targets,
    make_particles,
    make_uniform_splits,
    run_single_split,
)


def _write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _eval_one(n, A, f, dc, qm_scale, eta_scale, sym_cycles, gain, samples, enc, tau_ms, seed, wash=80, sizes=(700, 260, 400)):
    P = make_particles(n, ne=80000.0 * qm_scale, eta_scale=eta_scale)
    u_splits = make_uniform_splits(seed, sizes=sizes, wash=wash)
    feats, peaks = [], []
    for j, u in enumerate(u_splits):
        try:
            ys, ysub, st = run_single_split(
                P, u, A=A, f=f, dc=dc, encoding=enc, gain=gain, sym_cycles=sym_cycles,
                prep=100, wash=wash, steps=64, samples=samples, temp=296.0, sigma_um=0.5,
                tau_ms=tau_ms, v_slots=4, seed_init=13,
                seed_therm=31000 + seed * 10 + j, seed_cam=41000 + seed * 10 + j,
                check_bounds=True, viscosity=ETA_AIR * eta_scale,
            )
        except ValueError:
            return dict(status=3, MC_lin_corr=np.nan, IPC_nl_corr=np.nan, IPC_tot_corr=np.nan, narma10=np.nan, dxor12=np.nan, PR=np.nan, max_Re=np.nan)
        if st[0] != 0:
            return dict(status=int(st[0]), MC_lin_corr=np.nan, IPC_nl_corr=np.nan, IPC_tot_corr=np.nan, narma10=np.nan, dxor12=np.nan, PR=np.nan, max_Re=np.nan)
        peaks.append(float(st[3]))
        feats.append(extract_readouts(ys, ysub, virtual=(enc == "time_code")))

    rkey = "virtual4" if enc == "time_code" else (f"multi{samples}" if samples > 1 else "coords")
    Xs = [f[rkey] for f in feats]
    ipc = compute_ipc(Xs, u_splits, wash=wash, max_lag=12, n_surr=199, q=0.95, seed=6100 + seed)
    t_all = [make_iid_targets(u, wash) for u in u_splits]
    p_n10, _, _ = fit_ridge(Xs, [t["narma10"][0] for t in t_all])
    p_xor, _, _ = fit_ridge(Xs, [t["dxor_12"][0] for t in t_all])
    max_re = RHO_AIR * max(peaks) * P[0, 2] / (ETA_AIR * eta_scale)
    return dict(
        status=0,
        MC_lin_corr=ipc["MC_lin_corr"],
        IPC_nl_corr=ipc["IPC_nl_corr"],
        IPC_tot_corr=ipc["IPC_tot_corr"],
        narma10=eval_metric(p_n10, t_all[2]["narma10"][0], "reg"),
        dxor12=eval_metric(p_xor, t_all[2]["dxor_12"][0], "bin"),
        PR=ipc["PR"],
        max_Re=max_re,
    )


def _map_job(j):
    n, A, f, seed = j
    res = _eval_one(n, A, f, 260.0, 1.0, 1.0, 1, 1.0, 1, "combined", 0.0, seed)
    return dict(N=n, A_V=A, f_Hz=f, seed=seed, **res)


def _sweep_job(j):
    kind, val, n, seed = j
    A, f, dc, qm, eta, L, gain, samp = 2500.0, 80.0, 260.0, 1.0, 1.0, 1, 1.0, 1
    if kind == "dc_V":
        dc = val
    elif kind == "qm_scale":
        qm = val
    elif kind == "eta_scale":
        eta = val
    elif kind == "sym_cycles":
        L = int(val)
    elif kind == "gain":
        gain = val
    elif kind == "samples":
        samp = int(val)
    elif kind == "N_particles":
        n = int(val)
    res = _eval_one(n, A, f, dc, qm, eta, L, gain, samp, "combined", 0.0, seed)
    return dict(param=kind, value=val, N=n, seed=seed, **res)


def _enc_job(j):
    n, enc, seed = j
    res = _eval_one(n, 2500.0, 80.0, 260.0, 1.0, 1.0, 1, 1.0, 1, enc, 0.0, seed)
    return dict(N=n, encoding=enc, seed=seed, **res)


def _bw_job(j):
    n, enc, tau, seed = j
    res = _eval_one(n, 2500.0, 80.0, 260.0, 1.0, 1.0, 1, 1.0, 1, enc, tau, seed)
    return dict(N=n, encoding=enc, tau_ms=tau, seed=seed, **res)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(CFG["threads"]) as pool:
        # 1. 2D (A, f) map
        map_jobs = [(n, A, f, s) for n in (4, 8) for A in (1400, 1800, 2100, 2500, 2900, 3300) for f in (50, 60, 70, 80, 95, 115) for s in range(4)]
        print(f"[params04] Running 2D (A,f) map ({len(map_jobs)} runs)...", flush=True)
        _write(OUT_DIR / "param_map_Af.csv", list(pool.map(_map_job, map_jobs)))

        # 2. 1D parameter sweeps
        sjobs = []
        for n in (4, 8):
            for v in (160, 200, 230, 260, 285, 300):
                sjobs.extend(("dc_V", v, n, s) for s in range(5))
            for v in (0.5, 0.75, 1.0, 1.25, 1.5):
                sjobs.extend(("qm_scale", v, n, s) for s in range(5))
            for v in (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0):
                sjobs.extend(("eta_scale", v, n, s) for s in range(5))
            for v in (1, 2, 3, 4, 6):
                sjobs.extend(("sym_cycles", v, n, s) for s in range(5))
            for v in (0.25, 0.5, 1.0, 1.5, 2.0, 3.0):
                sjobs.extend(("gain", v, n, s) for s in range(5))
            for v in (1, 2, 4, 8):
                sjobs.extend(("samples", v, n, s) for s in range(5))
        for n_p in (1, 2, 4, 8, 16):
            sjobs.extend(("N_particles", n_p, n_p, s) for s in range(5))
        print(f"[params04] Running 1D sweeps ({len(sjobs)} runs)...", flush=True)
        _write(OUT_DIR / "param_1d_sweeps.csv", list(pool.map(_sweep_job, sjobs)))

        # 3. Encoding comparison
        ejobs = [(n, enc, s) for n in (2, 4, 8) for enc in CFG["encodings"] for s in range(8)]
        print(f"[params04] Running encoding comparison ({len(ejobs)} runs)...", flush=True)
        _write(OUT_DIR / "param_encodings.csv", list(pool.map(_enc_job, ejobs)))

        # 4. Finite bandwidth LPF sweep
        bjobs = [(n, enc, tau, s) for n in (4, 8) for enc in ("am", "cap", "combined", "fm") for tau in (0.0, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0) for s in range(6)]
        print(f"[params04] Running finite-bandwidth sweep ({len(bjobs)} runs)...", flush=True)
        _write(OUT_DIR / "param_bandwidth.csv", list(pool.map(_bw_job, bjobs)))
    print("[params04] Done.", flush=True)


if __name__ == "__main__":
    if (Path(__file__).resolve().parents[2] / "run_prc04.py").exists():
        raise SystemExit("Use run_prc04.py with a new run ID to protect the archive.")
    main()
