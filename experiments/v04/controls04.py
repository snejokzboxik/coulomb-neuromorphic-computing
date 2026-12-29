"""Stage 6 (controls): matched-dimension comparison vs random, linear, delay line, ESN, uncoupled, and linearized equilibrium."""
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
    ar2_stream,
    build_drive,
    center,
    compute_eq_jacobians,
    compute_ipc,
    digital_control_features,
    drive,
    eval_metric,
    evolve,
    evolve_linearized,
    extract_readouts,
    fit_ridge,
    fit_transform_pca,
    initial,
    mackey_glass_stream,
    make_iid_targets,
    make_particles,
    make_uniform_splits,
    run_single_split,
    waveform_stream,
)


def _write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _get_eq_model(n: int):
    P = make_particles(n)
    x0 = initial(n, center(G_NOM, P, 260.0), 13)
    y_eq, st = evolve(G_NOM, P, x0, drive(240, 2500.0, 80.0, 260.0), 80.0, 64, 1, 0.0, 1.0, 0.0, 0, 0.0, 1)
    assert st[0] == 0
    r_eq = y_eq[-40:, :, :3].mean(axis=0)
    J_c, J_dc, J_rf, F_dc0, F_rf0, F_dip0 = compute_eq_jacobians(G_NOM, P, r_eq)
    return P, r_eq.reshape(-1), J_c, J_dc, J_rf, F_dc0, F_rf0, F_dip0


def _score_model(model_name, dim_label, X_splits, u_splits, Y_dict, wash, seed, n_ref):
    ipc = compute_ipc(X_splits, u_splits, wash=wash, max_lag=12, n_surr=16, q=0.999, seed=3100 + seed)
    rows = [
        dict(seed=seed, model=model_name, dim_group=dim_label, dim=X_splits[0].shape[1], N_ref=n_ref, metric="MC_lin_corr", task="MC_lin_corr", value=ipc["MC_lin_corr"], status=0),
        dict(seed=seed, model=model_name, dim_group=dim_label, dim=X_splits[0].shape[1], N_ref=n_ref, metric="IPC_nl_corr", task="IPC_nl_corr", value=ipc["IPC_nl_corr"], status=0),
        dict(seed=seed, model=model_name, dim_group=dim_label, dim=X_splits[0].shape[1], N_ref=n_ref, metric="IPC_tot_corr", task="IPC_tot_corr", value=ipc["IPC_tot_corr"], status=0),
        dict(seed=seed, model=model_name, dim_group=dim_label, dim=X_splits[0].shape[1], N_ref=n_ref, metric="PR", task="PR", value=ipc["PR"], status=0),
    ]
    for tname, (Y_sp, kind, mname) in Y_dict.items():
        pred, _, _ = fit_ridge(X_splits, Y_sp)
        rows.append(dict(seed=seed, model=model_name, dim_group=dim_label, dim=X_splits[0].shape[1], N_ref=n_ref, metric=mname, task=tname, value=eval_metric(pred, Y_sp[2], kind), status=0))
    return rows


def _run_linearized_splits(eq_pack, u_splits, wash, seed, sigma_um=0.5, eps=1e-3):
    """Exact tangent-linearized RF+Coulomb crystal along the true periodic u=0 orbit.

    Computes delta_r(t) = (r(eps*u) - r(0)) / eps with pure linear Stokes-Cunningham drag
    (drag=0) and matched temperature/camera-noise variance at the exact operating point.
    """
    P, _, _, _, _, _, _, _ = eq_pack
    outs = []
    for j, u in enumerate(u_splits):
        S0, f_ref, h = build_drive(np.zeros_like(u), encoding="combined", prep=120, steps=64)
        Se, _, _ = build_drive(u * eps, encoding="combined", prep=120, steps=64)
        start = initial(len(P), center(G_NOM, P, 260.0), 13)
        y0, st0 = evolve(G_NOM, P, start, S0, f_ref, h, 0, 0.0, 1.0, 0.0, 0, 0.0, 1)
        ye, ste = evolve(G_NOM, P, start, Se, f_ref, h, 0, 0.0, 1.0, 296.0 * (eps * eps), 81000 + seed * 10 + j, 0.0, 1)
        if st0[0] != 0 or ste[0] != 0:
            return None
        dy = (ye[120 + wash :] - y0[120 + wash :]) / eps
        # Re-add base equilibrium offset so readout geometry is identical to full crystal
        ys = y0[120 + wash :] + dy
        if sigma_um > 0:
            ys = ys.copy()
            ys[:, :, :3] += np.random.default_rng(91000 + seed * 10 + j).normal(size=ys[:, :, :3].shape) * (sigma_um * 1e-3)
        outs.append(extract_readouts(ys))
    return outs


def _run_physical_splits(P, u_splits, wash, seed, coupling=1.0, samples=1, sigma_um=0.5, temp=296.0, dc_offsets=None):
    outs = []
    for j, u in enumerate(u_splits):
        if dc_offsets is None:
            ys, ysub, st = run_single_split(
                P, u, encoding="combined", prep=120, wash=wash, steps=64, samples=samples,
                temp=temp, sigma_um=sigma_um, coupling=coupling, seed_init=13,
                seed_therm=82000 + seed * 10 + j, seed_cam=92000 + seed * 10 + j,
            )
            if st[0] != 0:
                return None
            outs.append(extract_readouts(ys, ysub))
        else:
            # Pinned independent 1-particle traps at distinct operating offsets
            parts = []
            for idx, (A_i, dc_i) in enumerate(dc_offsets):
                ys, _, st = run_single_split(
                    make_particles(1), u, A=A_i, dc=dc_i, encoding="combined", prep=120, wash=wash, steps=64,
                    temp=temp, sigma_um=sigma_um, coupling=0.0, seed_init=13 + idx,
                    seed_therm=83000 + seed * 100 + idx * 10 + j, seed_cam=93000 + seed * 100 + idx * 10 + j,
                )
                if st[0] != 0:
                    return None
                parts.append(ys[:, :, :3].reshape(len(ys), 3))
            arr = np.concatenate(parts, axis=1)
            outs.append({"coords": arr})
    return outs


def _job(args):
    seed, eq4, eq8 = args
    wash = CFG["wash"]
    sizes = (CFG["train"], CFG["valid"], CFG["test"])
    u_sp = make_uniform_splits(seed, sizes=sizes, wash=wash)
    t_all = [make_iid_targets(u, wash) for u in u_sp]
    Y_iid = {k: ([t[k][0] for t in t_all], t_all[0][k][1], "nrmse" if t_all[0][k][1] == "reg" else "bal_acc") for k in t_all[0]}

    # Also evaluate AR2, Waveform, MG1 on same control suite
    ar_s = [ar2_stream(sz + wash, 30000 + seed * 10 + j) for j, sz in enumerate(sizes)]
    mg_s = [mackey_glass_stream(sz + wash, 50000 + seed * 10 + j) for j, sz in enumerate(sizes)]
    wf_s = [waveform_stream((sz + wash) // 8 + 1, 8, 40000 + seed * 10 + j) for j, sz in enumerate(sizes)]

    rows = []

    # 1. Digital controls at D=6 and D=12
    for d in (6, 12):
        for mname in ("random_pred", "direct_linear", "delay_line", "esn_0.3", "esn_0.6", "esn_0.85", "esn_0.95"):
            if mname == "direct_linear" and d == 12:
                continue
            X_d = digital_control_features(u_sp, mname, d, wash, seed)
            rows.extend(_score_model(mname, f"D={d}", X_d, u_sp, Y_iid, wash, seed, 0))
            # Extra temporal tasks for ESN_0.85 and delay_line at D=6
            if d == 6 and mname in ("esn_0.85", "delay_line", "direct_linear"):
                for ttag, seq_u, y_sp, kind, mn in [
                    ("ar2_1step", [p[0] for p in ar_s], [p[1][wash:, None] for p in ar_s], "reg", "nrmse"),
                    ("mg_1step", [p[0] for p in mg_s], [p[1][wash:, None] for p in mg_s], "reg", "nrmse"),
                    ("waveform_3cls", [p[0][: sz + wash] for p, sz in zip(wf_s, sizes)], [np.eye(3)[p[1][wash : sz + wash]] for p, sz in zip(wf_s, sizes)], "mc3", "bal_acc"),
                ]:
                    Xd_t = digital_control_features(seq_u, mname, d, wash, seed)
                    pr, _, _ = fit_ridge(Xd_t, y_sp)
                    rows.append(dict(seed=seed, model=mname, dim_group=f"D={d}", dim=Xd_t[0].shape[1], N_ref=0, metric=mn, task=ttag, value=eval_metric(pr, y_sp[2], kind), status=0))

    # 2. Single particle matched to D=6 (2 phases/cycle)
    f1 = _run_physical_splits(make_particles(1), u_sp, wash, seed, coupling=1.0, samples=2)
    if f1 is not None:
        rows.extend(_score_model("single_particle", "D=6", [f["multi2"] for f in f1], u_sp, Y_iid, wash, seed, 1))

    # 3. N=4 and N=8: full Coulomb, uncoupled free, uncoupled pinned, linearized equilibrium
    pinned_8 = [(2300 + 60 * k, 240 + 6 * k) for k in range(8)]
    for n, eqp in ((4, eq4), (8, eq8)):
        P = make_particles(n)
        f_full = _run_physical_splits(P, u_sp, wash, seed, coupling=1.0)
        f_unc = _run_physical_splits(P, u_sp, wash, seed, coupling=0.0)
        f_pin = _run_physical_splits(P, u_sp, wash, seed, coupling=0.0, dc_offsets=pinned_8[:n])
        f_lin = _run_linearized_splits(eqp, u_sp, wash, seed)

        if f_full is not None:
            rows.extend(_score_model("coulomb_full_lin", "D=6", fit_transform_pca([f["coords"] for f in f_full], 6), u_sp, Y_iid, wash, seed, n))
            rows.extend(_score_model("coulomb_full_moments", "D=6", [f["moments"] for f in f_full], u_sp, Y_iid, wash, seed, n))
            rows.extend(_score_model("coulomb_full_coords", f"D={3*n}", [f["coords"] for f in f_full], u_sp, Y_iid, wash, seed, n))
            if n == 8:
                rows.extend(_score_model("coulomb_full_lin", "D=12", fit_transform_pca([f["coords"] for f in f_full], 12), u_sp, Y_iid, wash, seed, n))
                # Extra benchmarks for N=8 matched D=6
                for ttag, seq_u, y_sp, kind, mn in [
                    ("ar2_1step", [p[0] for p in ar_s], [p[1][wash:, None] for p in ar_s], "reg", "nrmse"),
                    ("mg_1step", [p[0] for p in mg_s], [p[1][wash:, None] for p in mg_s], "reg", "nrmse"),
                    ("waveform_3cls", [p[0][: sz + wash] for p, sz in zip(wf_s, sizes)], [np.eye(3)[p[1][wash : sz + wash]] for p, sz in zip(wf_s, sizes)], "mc3", "bal_acc"),
                ]:
                    ft = _run_physical_splits(P, seq_u, wash, seed, coupling=1.0)
                    if ft is not None:
                        for mn_key, Xk in [("coulomb_full_lin", fit_transform_pca([f["coords"] for f in ft], 6)), ("coulomb_full_moments", [f["moments"] for f in ft])]:
                            pr, _, _ = fit_ridge(Xk, y_sp)
                            rows.append(dict(seed=seed, model=mn_key, dim_group="D=6", dim=6, N_ref=8, metric=mn, task=ttag, value=eval_metric(pr, y_sp[2], kind), status=0))
        if f_unc is not None:
            rows.extend(_score_model("uncoupled_free", "D=6", fit_transform_pca([f["coords"] for f in f_unc], 6), u_sp, Y_iid, wash, seed, n))
            rows.extend(_score_model("uncoupled_free", f"D={3*n}", [f["coords"] for f in f_unc], u_sp, Y_iid, wash, seed, n))
        else:
            rows.append(dict(seed=seed, model="uncoupled_free", dim_group=f"D={3*n}", dim=3 * n, N_ref=n, metric="status", task="collapse", value=2.0, status=2))
        if f_pin is not None:
            rows.extend(_score_model("uncoupled_pinned", "D=6", fit_transform_pca([f["coords"] for f in f_pin], 6), u_sp, Y_iid, wash, seed, n))
            rows.extend(_score_model("uncoupled_pinned", f"D={3*n}", [f["coords"] for f in f_pin], u_sp, Y_iid, wash, seed, n))
        if f_lin is not None:
            rows.extend(_score_model("linearized_eq", "D=6", fit_transform_pca([f["coords"] for f in f_lin], 6), u_sp, Y_iid, wash, seed, n))
            rows.extend(_score_model("linearized_eq", f"D={3*n}", [f["coords"] for f in f_lin], u_sp, Y_iid, wash, seed, n))
            if n == 8:
                rows.extend(_score_model("linearized_eq", "D=12", fit_transform_pca([f["coords"] for f in f_lin], 12), u_sp, Y_iid, wash, seed, n))
    return rows


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("[controls04] Computing exact equilibrium Jacobians for N=4 and N=8...", flush=True)
    eq4 = _get_eq_model(4)
    eq8 = _get_eq_model(8)
    jobs = [(s, eq4, eq8) for s in range(CFG["seeds_confirm"])]
    print(f"[controls04] Running {len(jobs)} matched-dimension control suites...", flush=True)
    all_rows = []
    with ThreadPoolExecutor(CFG["threads"]) as pool:
        for rr in pool.map(_job, jobs):
            all_rows.extend(rr)
    _write(OUT_DIR / "controls_matched.csv", all_rows)

    for m in ("direct_linear", "delay_line", "esn_0.85", "single_particle", "uncoupled_free", "uncoupled_pinned", "linearized_eq", "coulomb_full_lin", "coulomb_full_moments"):
        sub = [r for r in all_rows if r["model"] == m and r["dim_group"] == "D=6" and r["task"] in ("MC_lin_corr", "IPC_nl_corr", "narma10") and (r["N_ref"] in (0, 1, 8))]
        if sub:
            mc = np.mean([r["value"] for r in sub if r["task"] == "MC_lin_corr"])
            nl = np.mean([r["value"] for r in sub if r["task"] == "IPC_nl_corr"])
            n10 = np.mean([r["value"] for r in sub if r["task"] == "narma10"])
            print(f"  D=6 {m:>22}: MC_lin={mc:.3f}  IPC_nl={nl:.3f}  NARMA10={n10:.3f}", flush=True)
    print("[controls04] Done.", flush=True)


if __name__ == "__main__":
    main()
