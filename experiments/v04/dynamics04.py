"""Stage 5 (dynamics): unforced & conditional Lyapunov exponents, bifurcations, spectra, and memory-nonlinearity trade-off."""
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
    build_drive,
    center,
    compute_ipc,
    drive,
    eval_metric,
    evolve,
    fit_ridge,
    initial,
    mackey_glass_stream,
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


def _benettin_ftle(P, A, f, dc, u_seq, n_renorm=120, prep=100, steps=64, eps=1e-6, seed_dir=41):
    """Finite-time largest Lyapunov exponent (per RF cycle AND per second) using Benettin renormalization."""
    n = len(P)
    x0 = initial(n, center(G_NOM, P, dc), 13)
    # Prepare base state
    y_prep, st = evolve(G_NOM, P, x0, drive(prep, A, f, dc), f, steps, 1, 0.0, 1.0, 0.0, 0, 0.0, 1)
    if st[0] != 0:
        return np.nan, np.nan, int(st[0]), None
    xb = y_prep[-1].copy()
    rng = np.random.default_rng(seed_dir)
    dvec = rng.normal(size=xb.shape)
    dvec[:, 3:] *= 10.0  # balance velocity vs mm position scales
    dvec /= np.linalg.norm(dvec) + 1e-30
    xp = xb + eps * dvec

    logs = []
    phase = 0.0
    bif_x = []
    for k in range(n_renorm):
        uk = u_seq[k] if u_seq is not None else 0.0
        S = drive(1, A + (125.0 * uk if u_seq is not None else 0.0), f, dc + (8.0 * uk if u_seq is not None else 0.0))
        yb, stb = evolve(G_NOM, P, xb, S, f, steps, 1, 0.0, 1.0, 0.0, 0, phase, 1)
        yp, stp = evolve(G_NOM, P, xp, S, f, steps, 1, 0.0, 1.0, 0.0, 0, phase, 1)
        if stb[0] != 0 or stp[0] != 0:
            return np.nan, np.nan, int(max(stb[0], stp[0])), None
        xb_n = yb[-1]
        xp_n = yp[-1]
        diff = xp_n - xb_n
        norm = float(np.linalg.norm(diff))
        if norm < 1e-18 or not np.isfinite(norm):
            return np.nan, np.nan, 4, None
        logs.append(np.log(norm / eps))
        xp = xb_n + eps * (diff / norm)
        xb = xb_n.copy()
        phase = float(stb[6])
        if k >= n_renorm - 40:
            bif_x.append(float(xb[0, 0] * 1e3))  # um

    # Discard first 20 transient renorm steps
    mean_log = float(np.mean(logs[20:]))
    return mean_log, mean_log * f, 0, bif_x


def _job(job):
    n, f, A = job
    P = make_particles(n)
    dc = 260.0
    u_lyap = np.random.default_rng(888).uniform(-1.0, 1.0, 140)
    lam_u, lam_u_s, st_u, bif = _benettin_ftle(P, A, f, dc, None, n_renorm=120, prep=100, steps=64, seed_dir=41)
    lam_c, lam_c_s, st_c, _ = _benettin_ftle(P, A, f, dc, u_lyap, n_renorm=120, prep=100, steps=64, seed_dir=43)

    # Spectral diagnostics on unforced steady orbit (4 samples/cycle for 64 cycles)
    x0 = initial(n, center(G_NOM, P, dc), 13)
    y_sp, st_sp = evolve(G_NOM, P, x0, drive(180, A, f, dc), f, 64, 1, 0.0, 1.0, 0.0, 0, 0.0, 4)
    ratio_2t = np.nan
    spec_ent = np.nan
    mean_corr = np.nan
    spec_rows = []
    if st_sp[0] == 0:
        seg = y_sp[116 * 4 :, :, :3]  # 64 cycles * 4 samples = 256 points
        sig = seg[:, 0, 0] - seg[:, 0, 0].mean()
        pwr = np.abs(np.fft.rfft(sig)) ** 2
        freqs = np.fft.rfftfreq(len(sig), d=1.0 / (4.0 * f))
        tot = float(pwr[1:].sum()) + 1e-30
        pnorm = pwr[1:] / tot
        spec_ent = float(-np.sum(pnorm * np.log(pnorm + 1e-30)) / np.log(len(pnorm)))
        # Power near f/2 vs near f
        i_half = int(np.argmin(np.abs(freqs - 0.5 * f)))
        i_main = int(np.argmin(np.abs(freqs - f)))
        ratio_2t = float(pwr[i_half] / (pwr[i_main] + 1e-30))
        if f in (55.0, 80.0) and A in (1700.0, 2300.0, 2600.0, 3050.0, 3350.0) and n == 8:
            for fr, pw in zip(freqs, pwr):
                spec_rows.append(dict(N=n, f_Hz=f, A_V=A, freq_Hz=float(fr), power=float(pw)))
        # Also record correlation across particle DOFs
        mat = seg.reshape(len(seg), -1)
        stds = mat.std(axis=0)
        valid_cols = stds > 1e-9
        if valid_cols.sum() >= 2:
            cm = np.abs(np.corrcoef(mat[:, valid_cols].T))
            iu = np.triu_indices_from(cm, k=1)
            mean_corr = float(cm[iu].mean())

    # Paired PRC metrics (average of 3 seeds, 296 K, 0.5 um)
    mc_list, nl_list, tot_list, n10_list, mg1_list, pr_list = [], [], [], [], [], []
    prc_st = 0
    for seed in range(3):
        u_sp = make_uniform_splits(seed, sizes=(700, 260, 400), wash=80)
        Xs = []
        ok = True
        for j, u in enumerate(u_sp):
            ys, _, st = run_single_split(
                P, u, A=A, f=f, dc=dc, encoding="combined", prep=100, wash=80,
                steps=64, temp=296.0, sigma_um=0.5, seed_init=13,
                seed_therm=61000 + seed * 10 + j, seed_cam=71000 + seed * 10 + j,
            )
            if st[0] != 0:
                prc_st = int(st[0])
                ok = False
                break
            Xs.append(ys[:, :, :3].reshape(len(ys), -1))
        if not ok:
            break
        ipc = compute_ipc(Xs, u_sp, wash=80, max_lag=12, n_surr=199, q=0.95, seed=8100 + seed)
        t_all = [make_iid_targets(u, 80) for u in u_sp]
        p10, _, _ = fit_ridge(Xs, [t["narma10"][0] for t in t_all])
        mc_list.append(ipc["MC_lin_corr"])
        nl_list.append(ipc["IPC_nl_corr"])
        tot_list.append(ipc["IPC_tot_corr"])
        pr_list.append(ipc["PR"])
        n10_list.append(eval_metric(p10, t_all[2]["narma10"][0], "reg"))

        # MG1
        mg_s = [mackey_glass_stream(sz + 80, 90000 + seed * 10 + j) for j, sz in enumerate((700, 260, 400))]
        Xmg = []
        for j, (u_m, _, _) in enumerate(mg_s):
            ys, _, st = run_single_split(
                P, u_m, A=A, f=f, dc=dc, encoding="combined", prep=100, wash=80,
                steps=64, temp=296.0, sigma_um=0.5, seed_init=13,
                seed_therm=65000 + seed * 10 + j, seed_cam=75000 + seed * 10 + j,
            )
            if st[0] != 0:
                Xmg = None
                break
            Xmg.append(ys[:, :, :3].reshape(len(ys), -1))
        if Xmg is not None:
            Ymg = [p[1][80:, None] for p in mg_s]
            pmg, _, _ = fit_ridge(Xmg, Ymg)
            mg1_list.append(eval_metric(pmg, Ymg[2], "reg"))

    row = dict(
        N=n, f_Hz=f, A_V=A, status_unforced=st_u, status_cond=st_c, status_prc=prc_st,
        lam_unforced_cyc=lam_u, lam_unforced_s=lam_u_s,
        lam_cond_cyc=lam_c, lam_cond_s=lam_c_s,
        ratio_2T=ratio_2t, spectral_entropy=spec_ent, mean_dof_corr=mean_corr,
        PR=float(np.mean(pr_list)) if pr_list else np.nan,
        MC_lin_corr=float(np.mean(mc_list)) if mc_list else np.nan,
        IPC_nl_corr=float(np.mean(nl_list)) if nl_list else np.nan,
        IPC_tot_corr=float(np.mean(tot_list)) if tot_list else np.nan,
        narma10=float(np.mean(n10_list)) if n10_list else np.nan,
        mg_1step=float(np.mean(mg1_list)) if mg1_list else np.nan,
    )
    bif_rows = [dict(N=n, f_Hz=f, A_V=A, sample_idx=i, x0_um=xv) for i, xv in enumerate(bif)] if bif else []
    return row, bif_rows, spec_rows


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    As = [float(a) for a in range(1400, 3600, 150)]
    jobs = [(n, f, A) for n in (2, 4, 8) for f in (55.0, 80.0) for A in As]
    print(f"[dynamics04] Running {len(jobs)} Lyapunov/bifurcation/PRC sweeps...", flush=True)
    drows, brows, srows = [], [], []
    with ThreadPoolExecutor(CFG["threads"]) as pool:
        for r, b, s in pool.map(_job, jobs):
            drows.append(r)
            brows.extend(b)
            srows.extend(s)
    _write(OUT_DIR / "dynamics_lyapunov.csv", drows)
    _write(OUT_DIR / "dynamics_bifurcation.csv", brows)
    _write(OUT_DIR / "dynamics_spectra.csv", srows)
    n_chaotic = sum(1 for r in drows if np.isfinite(r["lam_cond_cyc"]) and r["lam_cond_cyc"] > 0.01)
    print(f"[dynamics04] Done. Positive conditional FTLE (>0.01/cyc) points: {n_chaotic}/{len(drows)}", flush=True)


if __name__ == "__main__":
    if (Path(__file__).resolve().parents[2] / "run_prc04.py").exists():
        raise SystemExit("Use run_prc04.py with a new run ID to protect the archive.")
    main()
