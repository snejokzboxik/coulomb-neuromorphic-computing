"""Stage 1 (audit): units, causality, leakage, convergence, DOP853 cross-check, IPC null, literature table."""
from __future__ import annotations

import csv
import sys
from concurrent.futures import ThreadPoolExecutor
from math import cos, pi, sqrt
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/v04"))

from prc04_core import (  # noqa: E402
    CFG,
    ETA_AIR,
    G_NOM,
    MFP_AIR,
    OUT_DIR,
    RHO_AIR,
    build_drive,
    center,
    compute_ipc,
    evolve,
    field,
    fit_ridge,
    fit_transform_pca,
    initial,
    K,
    make_particles,
    make_uniform_splits,
    run_single_split,
)


def check_units_and_causality() -> list[dict]:
    rows = []
    P = make_particles(8)
    m_ng = float(P[0, 0] * 1e12)
    qm = float(P[0, 1] / P[0, 0])
    gamma0 = float(P[0, 3])
    tau_ms = 1000.0 / gamma0
    d_m = float(P[0, 2])
    Kn = MFP_AIR / d_m
    Cc = 1.0 + 1.257 * Kn
    v_typ = 0.05  # 50 mm/s peak micromotion
    Re_typ = RHO_AIR * v_typ * d_m / ETA_AIR
    rows.append(dict(check="mass_40um_SiO2_ng", value=round(m_ng, 5), expected=73.72271, tol=1e-3, passed=int(abs(m_ng - 73.72271) < 1e-3), note="rho=2200 kg/m3"))
    rows.append(dict(check="qm_C_per_kg", value=round(qm, 8), expected=1.73857e-4, tol=1e-6, passed=int(abs(qm - 1.73857e-4) < 1e-6), note="80000 e"))
    rows.append(dict(check="gamma0_s-1", value=round(gamma0, 4), expected=92.69, tol=0.2, passed=int(abs(gamma0 - 92.69) < 0.2), note="Stokes + Cunningham"))
    rows.append(dict(check="relax_tau_ms", value=round(tau_ms, 4), expected=10.79, tol=0.05, passed=int(abs(tau_ms - 10.79) < 0.05), note="1/gamma0"))
    rows.append(dict(check="Knudsen_number", value=round(Kn, 6), expected=0.0033, tol=5e-4, passed=int(abs(Kn - 0.0033) < 5e-4), note="mfp=132 nm / 40 um"))
    rows.append(dict(check="Cunningham_Cc", value=round(Cc, 6), expected=1.004148, tol=1e-4, passed=int(abs(Cc - 1.004148) < 1e-4), note="1+1.257*Kn"))
    rows.append(dict(check="Re_at_50mms", value=round(Re_typ, 5), expected=0.13187, tol=1e-3, passed=int(abs(Re_typ - 0.13187) < 1e-3), note="Schiller-Naumann active"))

    # Bitwise causality for all 6 encodings + tau_ms=2.0 ms LPF
    u_a = np.random.default_rng(101).uniform(-1.0, 1.0, 80)
    u_b = u_a.copy()
    u_b[40:] *= -1.0
    P4 = make_particles(4)
    x0 = initial(4, center(G_NOM, P4, 260.0), 17)
    for enc in CFG["encodings"]:
        for tau in (0.0, 2.0):
            Sa, ref_a, ha = build_drive(u_a, encoding=enc, prep=20, tau_ms=tau, steps=32, v_slots=4)
            Sb, ref_b, hb = build_drive(u_b, encoding=enc, prep=20, tau_ms=tau, steps=32, v_slots=4)
            ya, sta = evolve(G_NOM, P4, x0, Sa, ref_a, ha, 1, 0.0, 1.0, 0.0, 0, 0.0, 1)
            yb, stb = evolve(G_NOM, P4, x0, Sb, ref_b, hb, 1, 0.0, 1.0, 0.0, 0, 0.0, 1)
            mult = 4 if enc == "time_code" else 1
            cut = (20 + 40) * mult * (32 // mult if tau > 0 else 1)
            # Check strictly BEFORE boundary (cut - 1) so right-step boundary pulse does not enter
            diff = float(np.max(np.abs(ya[: cut - 1] - yb[: cut - 1])))
            ok = int(sta[0] == 0 and stb[0] == 0 and diff == 0.0)
            rows.append(dict(check=f"causality_{enc}_tau{int(tau)}", value=diff, expected=0.0, tol=0.0, passed=ok, note="bitwise prefix match"))

    # Zero test-set leakage in fit_ridge and fit_transform_pca
    rng = np.random.default_rng(303)
    X_s = [rng.normal(size=(200, 12)), rng.normal(size=(100, 12)), rng.normal(size=(150, 12))]
    Y_s = [rng.normal(size=(200, 2)), rng.normal(size=(100, 2)), rng.normal(size=(150, 2))]
    X_p = fit_transform_pca(X_s, 6)
    _, pv1, al1 = fit_ridge(X_p, Y_s)
    X_s2 = [X_s[0], X_s[1], rng.normal(size=(150, 12)) * 50.0 + 100.0]
    Y_s2 = [Y_s[0], Y_s[1], rng.normal(size=(150, 2)) * 99.0]
    X_p2 = fit_transform_pca(X_s2, 6)
    _, pv2, al2 = fit_ridge(X_p2, Y_s2)
    leak_diff = float(max(np.max(np.abs(pv1 - pv2)), np.max(np.abs(al1 - al2))))
    rows.append(dict(check="no_test_leakage_ridge_pca", value=leak_diff, expected=0.0, tol=0.0, passed=int(leak_diff == 0.0), note="val preds & alphas invariant to test"))

    # Finite-sample IPC inflation on pure random noise features
    for dim in (3, 6, 12, 24):
        Xr = [rng.normal(size=(900, dim)), rng.normal(size=(350, dim)), rng.normal(size=(500, dim))]
        ur = [rng.uniform(-1.0, 1.0, 900 + 120), rng.uniform(-1.0, 1.0, 350 + 120), rng.uniform(-1.0, 1.0, 500 + 120)]
        res = compute_ipc(Xr, ur, wash=120, max_lag=12, n_surr=20, q=0.999, seed=700 + dim)
        rows.append(dict(
            check=f"ipc_null_inflation_D{dim}",
            value=round(res["IPC_tot_raw"], 5),
            expected=round(res["IPC_tot_corr"], 5),
            tol=0.5,
            passed=int(res["IPC_tot_corr"] <= res["IPC_tot_raw"] + 1e-12),
            note=f"raw={res['IPC_tot_raw']:.4f}, corr={res['IPC_tot_corr']:.4f}, eps={res['eps_null']:.4f}",
        ))

    # Free-fall check for zero-voltage zero-drag exactness (1 cycle stays inside [0.4, 6.1] mm)
    P1 = make_particles(1)
    x_ff = np.array([[0.0, 0.0, 4.0, 0.0, 0.0, 0.0]])
    S_ff = np.tile(np.array([0.0, 80.0, 0.0, 0.0, 0.0, 0.0, 0.0]), (1, 1))
    t_ff = 1.0 / 80.0
    z_exp = 4.0 - 0.5 * 9810.0 * t_ff * t_ff
    v_exp = -9810.0 * t_ff
    P_nodrag = P1.copy()
    P_nodrag[:, 3] = 0.0
    y_ff, st_ff = evolve(G_NOM, P_nodrag, x_ff, S_ff, 80.0, 64, 0, 0.0, 0.0, 0.0, 0, 0.0, 1)
    err_ff = float(max(abs(y_ff[-1, 0, 2] - z_exp), abs(y_ff[-1, 0, 5] - v_exp) * 1e-2))
    rows.append(dict(check="free_fall_gravity_sign", value=round(err_ff, 8), expected=0.0, tol=1e-2, passed=int(st_ff[0] == 0 and err_ff < 1e-2), note=f"z={y_ff[-1,0,2]:.5f} exp={z_exp:.5f}"))
    return rows


def integrator_convergence() -> list[dict]:
    rows = []
    u_short = np.random.default_rng(505).uniform(-1.0, 1.0, 100)
    splits = make_uniform_splits(0, sizes=(350, 150, 200), wash=60)
    for n in (1, 2, 4, 8):
        P = make_particles(n)
        x0 = initial(n, center(G_NOM, P, 260.0), 13)
        S, ref, _ = build_drive(u_short, encoding="combined", prep=40, steps=256)
        y_ref, _ = evolve(G_NOM, P, x0, S, ref, 256, 1, 0.0, 1.0, 0.0, 0, 0.0, 1)
        for h in (32, 48, 64, 96, 128, 256):
            y_h, st_h = evolve(G_NOM, P, x0, S, ref, h, 1, 0.0, 1.0, 0.0, 0, 0.0, 1)
            diff_um = float(np.max(np.abs(y_h[:, :, :3] - y_ref[:, :, :3])) * 1e3)
            rms_um = float(np.sqrt(np.mean((y_h[:, :, :3] - y_ref[:, :, :3]) ** 2)) * 1e3)
            # Downstream MC_lin at this h
            Xs = []
            ok = True
            for j, u in enumerate(splits):
                ys, _, st = run_single_split(P, u, steps=h, prep=60, wash=60, temp=0.0, sigma_um=0.0, seed_init=13)
                if st[0] != 0:
                    ok = False
                    break
                Xs.append(ys[:, :, :3].reshape(len(ys), -1))
            if ok:
                ipc = compute_ipc(Xs, splits, wash=60, max_lag=10, n_surr=10, seed=900 + h)
                mc_lin = ipc["MC_lin_corr"]
                ipc_nl = ipc["IPC_nl_corr"]
            else:
                mc_lin, ipc_nl = np.nan, np.nan
            rows.append(dict(N=n, steps=h, status=int(st_h[0]), max_pos_err_um=diff_um, rms_pos_err_um=rms_um, MC_lin_corr=mc_lin, IPC_nl_corr=ipc_nl))
    return rows


def dop853_crosscheck() -> list[dict]:
    """Independent DOP853 ODE solver cross-check on driven trajectories (N=1,2,4,8)."""
    rows = []
    for n in (1, 2, 4, 8):
        P = make_particles(n)
        x0 = initial(n, center(G_NOM, P, 260.0), 13)
        for n_cyc in (40, 120):
            u = np.random.default_rng(777 + n).uniform(-1.0, 1.0, n_cyc)
            S, f_ref, _ = build_drive(u, encoding="combined", prep=20, steps=64)
            y_v, st_v = evolve(G_NOM, P, x0, S, f_ref, 64, 1, 0.0, 1.0, 0.0, 0, 0.0, 1)
            T_cyc = 1.0 / f_ref
            # Integrate piecewise per cycle with DOP853 to resolve exact command boundaries
            state = x0.reshape(-1).copy()
            y_dop = np.zeros_like(y_v)
            for idx in range(len(S)):
                A, f, dc, dx, dy, ph, ez = S[idx]
                t0 = idx * T_cyc
                t1 = (idx + 1) * T_cyc

                def rhs(t, z, A=A, f=f, dc=dc, dx=dx, dy=dy, ph=ph, ez=ez):
                    xx = z.reshape(n, 6)
                    dz = np.zeros((n, 6))
                    rf = A * cos(2.0 * pi * f * t)
                    neg = -A * cos(2.0 * pi * f * t + ph)
                    uu = np.array([rf + dx, neg + dy, rf - dx, neg - dy, dc])
                    acc = np.zeros((n, 3))
                    for i in range(n):
                        E = field(xx[i, 0], xx[i, 1], xx[i, 2], uu, G_NOM)
                        qm = 1e6 * (P[i, 1] / P[i, 0])
                        acc[i, 0] = qm * E[0]
                        acc[i, 1] = qm * E[1]
                        acc[i, 2] = qm * (E[2] + ez) - 9810.0
                    for i in range(n):
                        for j in range(i):
                            dv = xx[i, :3] - xx[j, :3]
                            r2 = float(dv @ dv)
                            fac = 1e9 * K * P[i, 1] * P[j, 1] / (r2 * sqrt(r2))
                            acc[i] += fac * dv / P[i, 0]
                            acc[j] -= fac * dv / P[j, 0]
                    for i in range(n):
                        spd = float(np.linalg.norm(xx[i, 3:])) * 1e-3
                        Re = RHO_AIR * spd * P[i, 2] / ETA_AIR
                        gamma = P[i, 3] * (1.0 + 0.15 * (Re ** 0.687))
                        dz[i, :3] = xx[i, 3:]
                        dz[i, 3:] = acc[i] - gamma * xx[i, 3:]
                    return dz.reshape(-1)

                sol = solve_ivp(rhs, (t0, t1), state, method="DOP853", rtol=1e-9, atol=1e-11)
                state = sol.y[:, -1].copy()
                y_dop[idx] = state.reshape(n, 6)

            diff_um = np.abs(y_v[:, :, :3] - y_dop[:, :, :3]) * 1e3
            max_um = float(diff_um.max())
            rms_um = float(np.sqrt(np.mean(diff_um ** 2)))
            a = y_v[20:, :, :3].reshape(-1)
            b = y_dop[20:, :, :3].reshape(-1)
            corr = float(np.corrcoef(a - a.mean(), b - b.mean())[0, 1])
            rows.append(dict(N=n, cycles=n_cyc, status=int(st_v[0]), max_pos_diff_um=round(max_um, 6), rms_pos_diff_um=round(rms_um, 6), readout_corr=round(corr, 10)))
    return rows


def literature_table() -> list[dict]:
    """Curated table of verified primary PRC literature platforms & benchmarks."""
    return [
        dict(platform="Photonic delay", ref="Appeltant et al., Nat. Commun. 2011", doi="10.1038/ncomms1476", domain="Optoelectronic", media="Hardware", timescale_s=1e-6, nodes_eff=400, typical_task="Spoken digits / Santa Fe", year=2011),
        dict(platform="MEMS oscillator", ref="Coulombe et al., PLOS ONE 2017", doi="10.1371/journal.pone.0178663", domain="Mechanical", media="Simulation", timescale_s=1e-3, nodes_eff=100, typical_task="Parity / spoken digits", year=2017),
        dict(platform="MEMS delay-coupled", ref="Dion et al., J. Appl. Phys. 2018", doi="10.1063/1.5038038", domain="Mechanical", media="Experiment", timescale_s=1e-3, nodes_eff=400, typical_task="Parity / NARMA / spoken digits", year=2018),
        dict(platform="Soft compliant body", ref="Hauser et al., Biol. Cybern. 2012", doi="10.1007/s00422-012-0516-4", domain="Mechanical", media="Simulation", timescale_s=1e-1, nodes_eff=40, typical_task="NARMA / Volterra", year=2012),
        dict(platform="Duffing oscillator array", ref="Jensen et al., JCND 2021", doi="10.1115/1.4051088", domain="Nonlinear osc.", media="Simulation", timescale_s=1e-2, nodes_eff=30, typical_task="IPC / memory-nonlinearity", year=2021),
        dict(platform="Active matter swarms", ref="Lymburn et al., Chaos 2021", doi="10.1063/5.0039745", domain="Active matter", media="Simulation", timescale_s=1e-1, nodes_eff=100, typical_task="MC / forecasting", year=2021),
        dict(platform="Colloidal oscillators", ref="Heuthe et al., Commun. AI 2026", doi="10.1038/s44488-026-00001-3", domain="Colloidal", media="Experiment", timescale_s=1.0, nodes_eff=30, typical_task="Mackey-Glass / anomaly", year=2026),
        dict(platform="Trapped-ion quantum RC", ref="Angelatos et al., PRX 2021", doi="10.1103/PhysRevX.11.041062", domain="Quantum trap", media="Simulation", timescale_s=1e-5, nodes_eff=20, typical_task="Quantum state readout", year=2021),
        dict(platform="Image-driven 1-sphere RF", ref="Romanova et al., RAMT 2026", doi="10.17586/2687-0568-2026-8-3-151-158", domain="RF trap (air)", media="Simulation", timescale_s=1.25e-2, nodes_eff=64, typical_task="m/Q estimation", year=2026),
        dict(platform="Hybrid RF+optical Ising", ref="Soboleva et al., IEEE Magn. Lett. 2026", doi="10.1109/LMAG.2026.3706952", domain="Hybrid trap", media="Simulation", timescale_s=1e-2, nodes_eff=16, typical_task="Ising / spatial bifurcation", year=2026),
        dict(platform="RF Coulomb crystal PRC (this)", ref="V0.4 study (2026)", doi="local", domain="RF trap (air)", media="Simulation", timescale_s=1.25e-2, nodes_eff=24, typical_task="MC / IPC / NARMA / MG", year=2026),
    ]


def _write(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("[audit04] Running unit, causality, leakage, IPC-null checks...", flush=True)
    checks = check_units_and_causality()
    _write(OUT_DIR / "audit_checks.csv", checks)
    n_fail = sum(1 for r in checks if not r["passed"])
    print(f"[audit04] Checks: {len(checks)-n_fail}/{len(checks)} passed", flush=True)
    for r in checks:
        if not r["passed"]:
            print("  FAIL:", r, flush=True)

    print("[audit04] Running integrator convergence (steps=32..256)...", flush=True)
    conv = integrator_convergence()
    _write(OUT_DIR / "integrator_conv.csv", conv)

    print("[audit04] Running independent DOP853 cross-check (N=1,2,4,8)...", flush=True)
    dop = dop853_crosscheck()
    _write(OUT_DIR / "dop853_verify.csv", dop)
    for r in dop:
        print(f"  DOP853 N={r['N']} cyc={r['cycles']}: max={r['max_pos_diff_um']} um, rms={r['rms_pos_diff_um']} um, corr={r['readout_corr']}", flush=True)

    _write(OUT_DIR / "literature_platforms.csv", literature_table())
    print("[audit04] Saved all audit tables.", flush=True)


if __name__ == "__main__":
    main()
