"""Stage 7 (robustness): frozen vs recalibrated performance under disorder, noise, reload, flow, Oseen, and fps decimation."""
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
    center,
    compute_ipc,
    eval_metric,
    extract_readouts,
    fit_ridge,
    initial,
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


def _fit_nominal_models(n: int, seed_nom: int = 0):
    """Train nominal frozen readouts (coords and shape9) on clean nominal N-particle crystal."""
    P = make_particles(n)
    wash = CFG["wash"]
    sizes = (CFG["train"], CFG["valid"], CFG["test"])
    u_sp = make_uniform_splits(seed_nom, sizes=sizes, wash=wash)
    t_all = [make_iid_targets(u, wash) for u in u_sp]
    feats = []
    for j, u in enumerate(u_sp):
        ys, _, st = run_single_split(
            P, u, encoding="combined", prep=120, wash=wash, steps=64,
            temp=296.0, sigma_um=0.5, seed_init=13,
            seed_therm=110000 + j, seed_cam=120000 + j,
        )
        assert st[0] == 0
        feats.append(extract_readouts(ys))

    frozen = {}
    for rn in ("coords", "shape9"):
        X_tr, X_va = feats[0][rn], feats[1][rn]
        mu = X_tr.mean(0)
        sd = np.maximum(X_tr.std(0), 1e-8)
        Z0, Z1 = (X_tr - mu) / sd, (X_va - mu) / sd
        # Linear lag targets 1..10 + NARMA10
        lags_tr = np.column_stack([np.roll(u_sp[0], k) for k in range(1, 11)])[wash:]
        lags_va = np.column_stack([np.roll(u_sp[1], k) for k in range(1, 11)])[wash:]
        _, _, al_mc = fit_ridge([X_tr, X_va, feats[2][rn]], [lags_tr, lags_va, lags_va[:1]])
        G = Z0.T @ Z0
        I = np.eye(G.shape[0])
        mu_l = lags_tr.mean(0)
        W_mc = np.column_stack([np.linalg.solve(G + a * I, Z0.T @ (lags_tr[:, k] - mu_l[k])) for k, a in enumerate(al_mc)])
        n10_tr = t_all[0]["narma10"][0]
        n10_va = t_all[1]["narma10"][0]
        _, _, al_n = fit_ridge([X_tr, X_va, feats[2][rn]], [n10_tr, n10_va, n10_va[:1]])
        mu_n = n10_tr.mean(0)
        W_n = np.linalg.solve(G + al_n[0] * I, Z0.T @ (n10_tr - mu_n))
        frozen[rn] = dict(mu=mu, sd=sd, W_mc=W_mc, mu_l=mu_l, W_n=W_n, mu_n=mu_n)
    return frozen


def _eval_frozen(fr, X_test, u_test, wash):
    Z = (X_test - fr["mu"]) / fr["sd"]
    pred_l = Z @ fr["W_mc"] + fr["mu_l"]
    lags_te = np.column_stack([np.roll(u_test, k) for k in range(1, 11)])[wash:]
    r2 = 1.0 - np.mean((pred_l - lags_te) ** 2, axis=0) / np.maximum(np.var(lags_te, axis=0), 1e-12)
    mc_fr = float(np.clip(r2, 0.0, 1.0).sum())
    n10_te = make_iid_targets(u_test, wash)["narma10"][0]
    p_n = Z @ fr["W_n"] + fr["mu_n"]
    n10_fr = eval_metric(p_n, n10_te, "reg")
    return mc_fr, n10_fr


def _rob_job(args):
    n, pert, level, dev_id, frozen = args
    rng = np.random.default_rng(130000 + n * 1000 + int.from_bytes(pert.encode(), "little") % 997 + dev_id * 17)
    wash = CFG["wash"]
    sizes = (CFG["train"], CFG["valid"], CFG["test"])
    u_sp = make_uniform_splits(50 + dev_id, sizes=sizes, wash=wash)

    diam = np.full(n, 40.0)
    ne = np.full(n, 80000.0)
    temp = 296.0
    sigma_um = 0.5
    flow = 0.0
    oseen = False
    seed_init = 13
    A_nom = 2500.0
    f_nom = 80.0
    if pert == "nominal":
        pass
    elif pert == "charge":
        ne *= 1.0 + level * rng.normal(size=n)
    elif pert == "diam":
        diam *= 1.0 + level * rng.normal(size=n)
        ne *= (diam / 40.0) ** 2
    elif pert == "camera":
        sigma_um = level
    elif pert == "flow_mms":
        flow = level
    elif pert == "temp_0K":
        temp = 0.0
        sigma_um = 0.0
    elif pert == "reload_new":
        seed_init = 500 + dev_id
    elif pert == "oseen":
        oseen = True
    elif pert in ("voltage_jitter", "freq_jitter"):
        pass

    P = make_particles(n, d=diam, ne=ne)
    feats = []
    for j, u in enumerate(u_sp):
        if pert in ("voltage_jitter", "freq_jitter"):
            # Inject multiplicative jitter directly into drive schedule via custom run
            from prc04_core import build_drive, evolve
            start = initial(n, center(G_NOM, P, 260.0), seed_init)
            S, f_ref, h = build_drive(u, A=A_nom, f=f_nom, dc=260.0, encoding="combined", prep=120, steps=64)
            rj = np.random.default_rng(140000 + dev_id * 100 + j)
            if pert == "voltage_jitter":
                S[:, 0] = np.clip(S[:, 0] * (1.0 + level * rj.normal(size=len(S))), 500.0, 4000.0)
            else:
                S[:, 1] = np.clip(S[:, 1] * (1.0 + level * rj.normal(size=len(S))), 40.0, 150.0)
            y_all, st = evolve(G_NOM, P, start, S, f_ref, h, 1, flow, 1.0, temp, 150000 + dev_id * 10 + j, 0.0, 1)
            if st[0] != 0:
                return [dict(N=n, perturbation=pert, level=level, device=dev_id, readout="coords", status=int(st[0]),
                             MC_frozen=np.nan, N10_frozen=np.nan, MC_recal900=np.nan, N10_recal900=np.nan, MC_recal300=np.nan, N10_recal300=np.nan)]
            ys = y_all[120 + wash :].copy()
            if sigma_um > 0:
                ys[:, :, :3] += np.random.default_rng(160000 + dev_id * 10 + j).normal(size=ys[:, :, :3].shape) * (sigma_um * 1e-3)
            feats.append(extract_readouts(ys))
        else:
            ys, _, st = run_single_split(
                P, u, A=A_nom, f=f_nom, dc=260.0, encoding="combined", prep=120, wash=wash,
                steps=64, temp=temp, sigma_um=sigma_um, flow=flow, oseen=oseen,
                seed_init=seed_init, seed_therm=150000 + dev_id * 10 + j, seed_cam=160000 + dev_id * 10 + j,
            )
            if st[0] != 0:
                return [dict(N=n, perturbation=pert, level=level, device=dev_id, readout="coords", status=int(st[0]),
                             MC_frozen=np.nan, N10_frozen=np.nan, MC_recal900=np.nan, N10_recal900=np.nan, MC_recal300=np.nan, N10_recal300=np.nan)]
            feats.append(extract_readouts(ys))

    t_all = [make_iid_targets(u, wash) for u in u_sp]
    rows = []
    for rn in ("coords", "shape9"):
        X_sp = [f[rn] for f in feats]
        mc_fr, n10_fr = _eval_frozen(frozen[rn], X_sp[2], u_sp[2], wash)
        ipc9 = compute_ipc(X_sp, u_sp, wash=wash, max_lag=10, n_surr=199, q=0.95, seed=17000 + dev_id)
        p9, _, _ = fit_ridge(X_sp, [t["narma10"][0] for t in t_all])
        n10_9 = eval_metric(p9, t_all[2]["narma10"][0], "reg")
        # Short recalibration (300 training symbols)
        Xs3 = [X_sp[0][:300], X_sp[1], X_sp[2]]
        us3 = [u_sp[0][: 300 + wash], u_sp[1], u_sp[2]]
        ipc3 = compute_ipc(Xs3, us3, wash=wash, max_lag=10, n_surr=199, q=0.95, seed=18000 + dev_id)
        p3, _, _ = fit_ridge(Xs3, [t_all[0]["narma10"][0][:300], t_all[1]["narma10"][0], t_all[2]["narma10"][0]])
        n10_3 = eval_metric(p3, t_all[2]["narma10"][0], "reg")
        rows.append(dict(
            N=n, perturbation=pert, level=level, device=dev_id, readout=rn, status=0,
            MC_frozen=mc_fr, N10_frozen=n10_fr,
            MC_recal900=ipc9["MC_lin_raw"], N10_recal900=n10_9,
            MC_recal300=ipc3["MC_lin_raw"], N10_recal300=n10_3,
        ))
    return rows


def fps_decimation() -> list[dict]:
    """Sub-cycle / multi-cycle camera decimation and timing phase jitter at N=8, 80 Hz."""
    rows = []
    P = make_particles(8)
    wash = CFG["wash"]
    sizes = (CFG["train"], CFG["valid"], CFG["test"])
    for seed in range(6):
        u_sp = make_uniform_splits(70 + seed, sizes=sizes, wash=wash)
        t_all = [make_iid_targets(u, wash) for u in u_sp]
        raw_sp = []
        for j, u in enumerate(u_sp):
            ys, _, st = run_single_split(
                P, u, encoding="combined", prep=120, wash=wash, steps=64, temp=296.0, sigma_um=0.5,
                seed_init=13, seed_therm=190000 + seed * 10 + j, seed_cam=195000 + seed * 10 + j,
            )
            if st[0] != 0:
                break
            raw_sp.append(ys[:, :, :3].reshape(len(ys), -1))
        if len(raw_sp) < 3:
            continue
        # Frame-rate decimation: sample-and-hold every stride cycles (80/stride fps)
        for stride in (1, 2, 3, 4, 5):
            fps = round(80.0 / stride, 2)
            Xs = []
            for arr in raw_sp:
                idx = (np.arange(len(arr)) // stride) * stride
                Xs.append(arr[idx])
            ipc = compute_ipc(Xs, u_sp, wash=wash, max_lag=10, n_surr=199, q=0.95, seed=21000 + seed * 10 + stride)
            pn, _, _ = fit_ridge(Xs, [t["narma10"][0] for t in t_all])
            rows.append(dict(kind="fps_decimation", param=fps, seed=seed, MC_lin_corr=ipc["MC_lin_corr"], IPC_nl_corr=ipc["IPC_nl_corr"], narma10=eval_metric(pn, t_all[2]["narma10"][0], "reg")))

        # Phase jitter at 80 fps (emulated via velocity*dt_jitter)
        for pj_rad in (0.01, 0.03, 0.05, 0.10):
            dt_j = pj_rad / (2.0 * np.pi * 80.0)
            Xs_j = []
            for j, u in enumerate(u_sp):
                ys, _, st = run_single_split(
                    P, u, encoding="combined", prep=120, wash=wash, steps=64, temp=296.0, sigma_um=0.5,
                    seed_init=13, seed_therm=190000 + seed * 10 + j, seed_cam=195000 + seed * 10 + j,
                )
                rj = np.random.default_rng(22000 + seed * 100 + j + int(pj_rad * 1000))
                pos = ys[:, :, :3] + ys[:, :, 3:] * rj.normal(0.0, dt_j, size=(len(ys), 1, 1))
                Xs_j.append(pos.reshape(len(ys), -1))
            ipc = compute_ipc(Xs_j, u_sp, wash=wash, max_lag=10, n_surr=199, q=0.95, seed=23000 + seed)
            pn, _, _ = fit_ridge(Xs_j, [t["narma10"][0] for t in t_all])
            rows.append(dict(kind="phase_jitter_rad", param=pj_rad, seed=seed, MC_lin_corr=ipc["MC_lin_corr"], IPC_nl_corr=ipc["IPC_nl_corr"], narma10=eval_metric(pn, t_all[2]["narma10"][0], "reg")))
    return rows


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("[robustness04] Fitting nominal frozen readouts for N=4 and N=8...", flush=True)
    fr4 = _fit_nominal_models(4)
    fr8 = _fit_nominal_models(8)

    configs = [
        ("nominal", 0.0),
        ("temp_0K", 0.0),
        ("reload_new", 0.0),
        ("oseen", 0.0),
        ("charge", 0.01), ("charge", 0.02), ("charge", 0.05), ("charge", 0.10),
        ("diam", 0.01), ("diam", 0.02), ("diam", 0.05), ("diam", 0.10),
        ("camera", 0.1), ("camera", 0.5), ("camera", 1.0), ("camera", 2.0), ("camera", 5.0), ("camera", 10.0),
        ("voltage_jitter", 0.001), ("voltage_jitter", 0.005), ("voltage_jitter", 0.01), ("voltage_jitter", 0.02),
        ("freq_jitter", 0.001), ("freq_jitter", 0.005), ("freq_jitter", 0.01),
        ("flow_mms", 0.5), ("flow_mms", 1.0), ("flow_mms", 2.0), ("flow_mms", 5.0),
    ]
    jobs = [(n, p, lv, d, fr4 if n == 4 else fr8) for n in (4, 8) for (p, lv) in configs for d in range(12)]
    print(f"[robustness04] Running {len(jobs)} robustness device evaluations...", flush=True)
    all_rows = []
    with ThreadPoolExecutor(CFG["threads"]) as pool:
        for rr in pool.map(_rob_job, jobs):
            all_rows.extend(rr)
    _write(OUT_DIR / "robustness_sweep.csv", all_rows)

    print("[robustness04] Running camera fps decimation & phase jitter...", flush=True)
    _write(OUT_DIR / "robustness_fps.csv", fps_decimation())
    print("[robustness04] Done.", flush=True)


if __name__ == "__main__":
    if (Path(__file__).resolve().parents[2] / "run_prc04.py").exists():
        raise SystemExit("Use run_prc04.py with a new run ID to protect the archive.")
    main()
