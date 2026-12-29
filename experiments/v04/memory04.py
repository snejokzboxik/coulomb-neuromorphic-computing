"""Stage 2 (memory): Linear, Quadratic, Cross, deg-3 IPC, lag decay, virtual vs spatial nodes, fading memory."""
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
    G_NOM,
    OUT_DIR,
    compute_ipc,
    extract_readouts,
    fit_transform_pca,
    initial,
    center,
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


def _readout_job(job):
    n, seed, enc, temp, sigma = job
    P = make_particles(n)
    u_splits = make_uniform_splits(seed)
    wash = CFG["wash"]
    feats_list = []
    for j, u in enumerate(u_splits):
        ys, ysub, st = run_single_split(
            P, u, encoding=enc, samples=4, temp=temp, sigma_um=sigma,
            seed_init=13, seed_therm=5000 + seed * 10 + j, seed_cam=9000 + seed * 10 + j,
        )
        if st[0] != 0:
            return [dict(N=n, seed=seed, encoding=enc, temp_K=temp, sigma_um=sigma, readout="FAILED", status=int(st[0]), dim=0)], []
        feats_list.append(extract_readouts(ys, ysub, virtual=False))

    readout_names = ["com", "coords", "internal", "velocity", "coords_vel", "multi4", "moments", "shape9"]
    if n >= 2:
        readout_names.append("dists")
    # Also extract 2-phase sub-sampling
    multi2 = [f["multi4"][:, : 2 * 3 * n] for f in feats_list]
    rows = []
    lag_rows = []
    for rname in readout_names + ["multi2", "coords_k3", "coords_k6"]:
        if rname == "multi2":
            Xs = multi2
        elif rname == "coords_k3":
            Xs = fit_transform_pca([f["coords"] for f in feats_list], 3)
        elif rname == "coords_k6":
            Xs = fit_transform_pca([f["coords"] for f in feats_list], 6)
        else:
            Xs = [f[rname] for f in feats_list]
        res = compute_ipc(Xs, u_splits, wash=wash, max_lag=CFG["ipc_max_lag"], n_surr=CFG["ipc_surrogates"], q=CFG["ipc_q"], seed=1100 + seed * 31 + len(rname))
        rows.append(dict(
            N=n, seed=seed, encoding=enc, temp_K=temp, sigma_um=sigma, readout=rname, status=0,
            dim=Xs[0].shape[1], PR=res["PR"], eps_null=res["eps_null"], dambre_floor=res["dambre_floor"],
            lag0_raw=res["lag0_raw"], lag0_corr=res["lag0_corr"],
            MC_lin_raw=res["MC_lin_raw"], MC_lin_corr=res["MC_lin_corr"],
            MC_quad_corr=res["MC_quad_corr"], MC_cross_corr=res["MC_cross_corr"],
            IPC_deg3_corr=res["IPC_deg3_corr"], IPC_nl_corr=res["IPC_nl_corr"],
            IPC_tot_raw=res["IPC_tot_raw"], IPC_tot_corr=res["IPC_tot_corr"],
        ))
        if enc == "combined" and temp == 296.0 and rname in ("com", "coords", "coords_k6", "moments", "shape9"):
            for k in range(len(res["r2_lags_corr"])):
                lag_rows.append(dict(N=n, seed=seed, readout=rname, lag=k, r2_raw=float(res["r2_lags_raw"][k]), r2_corr=float(res["r2_lags_corr"][k])))
    return rows, lag_rows


def _virtual_job(job):
    n, v_slots, seed = job
    P = make_particles(n)
    u_splits = make_uniform_splits(seed)
    wash = CFG["wash"]
    feats_list = []
    for j, u in enumerate(u_splits):
        ys, ysub, st = run_single_split(
            P, u, encoding="time_code", v_slots=v_slots, temp=296.0, sigma_um=0.5,
            seed_init=13, seed_therm=7000 + seed * 10 + j, seed_cam=12000 + seed * 10 + j,
        )
        if st[0] != 0:
            return [dict(N=n, v_slots=v_slots, seed=seed, readout="FAILED", status=int(st[0]), dim=0)]
        feats_list.append(extract_readouts(ys, ysub, virtual=True))
    rows = []
    for rname in ("coords", f"virtual{v_slots}"):
        Xs = [f[rname] for f in feats_list]
        res = compute_ipc(Xs, u_splits, wash=wash, max_lag=CFG["ipc_max_lag"], n_surr=CFG["ipc_surrogates"], q=CFG["ipc_q"], seed=2100 + seed * 17 + v_slots)
        rows.append(dict(
            N=n, v_slots=v_slots, seed=seed, readout=rname, status=0, dim=Xs[0].shape[1],
            PR=res["PR"], MC_lin_corr=res["MC_lin_corr"], MC_quad_corr=res["MC_quad_corr"],
            MC_cross_corr=res["MC_cross_corr"], IPC_deg3_corr=res["IPC_deg3_corr"],
            IPC_nl_corr=res["IPC_nl_corr"], IPC_tot_corr=res["IPC_tot_corr"],
        ))
    return rows


def fading_memory_curves() -> list[dict]:
    """Direct Echo State Property test: ||x1(t) - x2(t)|| from two distinct initial states under common input."""
    rows = []
    u = np.random.default_rng(4242).uniform(-1.0, 1.0, 100)
    for n in (1, 2, 4, 8):
        P = make_particles(n)
        z0 = center(G_NOM, P, 260.0)
        for seed in range(5):
            x1 = initial(n, z0, 100 + seed)
            x2 = initial(n, z0, 200 + seed)
            y1, _, st1 = run_single_split(P, u, encoding="combined", prep=0, wash=0, temp=0.0, sigma_um=0.0, start=x1)
            y2, _, st2 = run_single_split(P, u, encoding="combined", prep=0, wash=0, temp=0.0, sigma_um=0.0, start=x2)
            if st1[0] != 0 or st2[0] != 0:
                rows.append(dict(N=n, seed=seed, cycle=-1, dist_pos_um=np.nan, dist_vel_mms=np.nan, status=int(max(st1[0], st2[0]))))
                continue
            dp = np.linalg.norm((y1[:, :, :3] - y2[:, :, :3]).reshape(len(u), -1), axis=1) * 1e3
            dv = np.linalg.norm((y1[:, :, 3:] - y2[:, :, 3:]).reshape(len(u), -1), axis=1)
            for t in range(len(u)):
                rows.append(dict(N=n, seed=seed, cycle=t + 1, dist_pos_um=float(dp[t]), dist_vel_mms=float(dv[t]), status=0))
    return rows


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    n_seeds = CFG["seeds_confirm"]
    jobs = [(n, s, enc, 296.0, 0.5) for n in CFG["counts"] for enc in ("combined", "dip_cap") for s in range(n_seeds)]
    jobs += [(n, s, "combined", 0.0, 0.0) for n in CFG["counts"] for s in range(4)]
    print(f"[memory04] Running {len(jobs)} readout IPC jobs...", flush=True)
    all_rows, all_lags = [], []
    with ThreadPoolExecutor(CFG["threads"]) as pool:
        for rr, lr in pool.map(_readout_job, jobs):
            all_rows.extend(rr)
            all_lags.extend(lr)
    _write(OUT_DIR / "memory_readouts.csv", all_rows)
    _write(OUT_DIR / "memory_lags.csv", all_lags)

    vjobs = [(n, m, s) for n in (1, 2, 4) for m in (4, 8) for s in range(8)]
    print(f"[memory04] Running {len(vjobs)} virtual-node jobs...", flush=True)
    vrows = []
    with ThreadPoolExecutor(CFG["threads"]) as pool:
        for rr in pool.map(_virtual_job, vjobs):
            vrows.extend(rr)
    _write(OUT_DIR / "memory_virtual.csv", vrows)

    print("[memory04] Running direct fading-memory ESP curves...", flush=True)
    _write(OUT_DIR / "memory_fading.csv", fading_memory_curves())

    # Print quick summary
    for n in CFG["counts"]:
        for rn in ("com", "coords", "coords_k6", "moments", "shape9"):
            sub = [r for r in all_rows if r["N"] == n and r["encoding"] == "combined" and r["temp_K"] == 296.0 and r["readout"] == rn and r["status"] == 0]
            if sub:
                mc = np.mean([r["MC_lin_corr"] for r in sub])
                nl = np.mean([r["IPC_nl_corr"] for r in sub])
                print(f"  N={n} {rn:>10}: MC_lin={mc:.3f}  IPC_nl={nl:.3f}", flush=True)
    print("[memory04] Done.", flush=True)


if __name__ == "__main__":
    if (Path(__file__).resolve().parents[2] / "run_prc04.py").exists():
        raise SystemExit("Use run_prc04.py with a new run ID to protect the archive.")
    main()
