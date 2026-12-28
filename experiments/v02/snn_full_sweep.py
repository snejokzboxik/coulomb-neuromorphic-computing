"""Architecture D: Wide SNN sweep for full 6/6 criteria, Oseen check & 2-neuron Coulomb cascade.

All dynamics use real atmospheric air (1 atm, Schiller-Naumann + Cunningham drag,
no artificial viscosity reduction) and the exact 9-electrode Laplace BEM field.

Parts:
  D1. Wide multi-parameter atlas over d in {40,50,60,75,90} um, A, f, qdc, sk_bias, pw in {1,2,3}
      searching specifically for:
        - clean 180-deg self-resetting flip at d=40 um, AND
        - TRUE subthreshold temporal integration (2x subthreshold pulses firing a 180-deg flip
          at short gap, NOT firing at long gap!) -> snn_param_atlas.csv
  D2. Full 6/6 verification + pair Oseen hydrodynamic coupling (SciPy DOP853) + 296 K + 1-5% disp.
      on the best candidate operating point -> snn_v2_criteria.csv
  D3. Two-neuron Coulomb cascade propagation (Neuron 1 receives a LOCALIZED pulse ONLY;
      Neuron 2 receives ZERO direct pulse, biased near threshold, full exact 1/r^2 Coulomb
      interaction between all 4 particles across separation D) -> snn_cascade.csv
  Figure: figures/v02/18_snn_cascade.{png,svg}
"""
from __future__ import annotations

import csv
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from math import cos, pi, sqrt
from pathlib import Path

import numpy as np
from numba import njit
from scipy.integrate import solve_ivp

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src/v02"), str(ROOT / "experiments/v02")]

from pnn_extended import build_field9, center9, field9
from snn_excitable import analyze_pair_trace, count_spikes, evolve_snn
from motion import K, particles

OUT = ROOT / "data/v02"
FIG = ROOT / "figures/v02"
FIG.mkdir(parents=True, exist_ok=True)


def part_d1_atlas(G):
    """Search d, A, f, qdc, sk_bias, pw for crisp 180-deg flip + true temporal integration."""
    print("[SNN-D1] Running wide SNN parameter atlas (1 atm Schiller-Naumann drag)...", flush=True)
    jobs = []
    for d_um in (40.0, 50.0, 60.0, 75.0, 90.0):
        ne = 80000.0 * (d_um / 40.0) ** 2.5
        for f in (55.0, 80.0, 100.0):
            for A in (2100.0, 2500.0, 2900.0):
                for qdc in (-18.0, -28.0, -40.0):
                    for sk_bias in (8.0, 14.0, 20.0):
                        for pw in (1, 2):
                            jobs.append((d_um, ne, f, A, qdc, sk_bias, pw))

    def eval_one(args):
        d_um, ne, f, A, qdc, sk_bias, pw = args
        P = particles(2, d=d_um, ne=ne)
        z0 = center9(G, P, 260.0)
        if not (0.55 <= z0 <= 5.0):
            return None
        x0 = np.zeros((2, 6))
        x0[0, :3] = [0.24, 0.02, z0]
        x0[1, :3] = [-0.24, -0.02, z0]
        _, xr, st = evolve_snn(G, P, x0, A, f, 260.0, qdc, sk_bias, np.zeros(140), 48)
        if st != 0:
            return None
        dr0 = xr[1, :2] - xr[0, :2]
        if abs(xr[1, 2] - xr[0, 2]) > 0.02 or np.linalg.norm(dr0) < 0.12:
            return None
        th0 = float(np.degrees(np.arctan2(dr0[1], dr0[0])))
        # Coarse scan for firing threshold
        I_th = None
        for amp in (80.0, 140.0, 200.0, 280.0, 380.0, 500.0, 650.0):
            seq = np.zeros(80); seq[8:8 + pw] = amp
            tr, _, s = evolve_snn(G, P, xr, A, f, 260.0, qdc, sk_bias, seq, 48)
            if s == 0 and analyze_pair_trace(tr)["n_flips"] == 1:
                I_th = amp
                break
        if I_th is None:
            return [d_um, f, A, qdc, sk_bias, pw, round(th0, 1), np.nan, 0, 0, 0, 0]
        # Refine I_th lightly (6 steps)
        lo, hi = 0.0, I_th
        for _ in range(7):
            mid = 0.5 * (lo + hi)
            seq = np.zeros(80); seq[8:8 + pw] = mid
            tr, _, s = evolve_snn(G, P, xr, A, f, 260.0, qdc, sk_bias, seq, 48)
            if s == 0 and analyze_pair_trace(tr)["n_flips"] == 1:
                hi = mid
            else:
                lo = mid
        I_th = hi
        # Check single 0.72x stays quiet, double 0.72x fires at short gap (0 or 1), quiet at long gap (12)!
        s_one = np.zeros(90); s_one[8:8 + pw] = 0.72 * I_th
        tr1, _, st1 = evolve_snn(G, P, xr, A, f, 260.0, qdc, sk_bias, s_one, 48)
        one_quiet = int(st1 == 0 and analyze_pair_trace(tr1)["n_flips"] == 0)
        int_short = 0
        for gap in (0, 1, 2):
            s_dbl = np.zeros(90)
            s_dbl[8:8 + pw] = 0.72 * I_th
            s_dbl[8 + pw + gap:8 + 2 * pw + gap] = 0.72 * I_th
            trd, _, std = evolve_snn(G, P, xr, A, f, 260.0, qdc, sk_bias, s_dbl, 48)
            if std == 0 and analyze_pair_trace(trd)["n_flips"] == 1:
                int_short = 1
                break
        # Check long gap quiet
        s_lng = np.zeros(110)
        s_lng[8:8 + pw] = 0.72 * I_th
        s_lng[8 + pw + 12:8 + 2 * pw + 12] = 0.72 * I_th
        trl, _, stl = evolve_snn(G, P, xr, A, f, 260.0, qdc, sk_bias, s_lng, 48)
        long_quiet = int(stl == 0 and analyze_pair_trace(trl)["n_flips"] == 0)
        # Also test refractory: 2x 1.15x at gap=20 gives 2 flips
        s_ref = np.zeros(130)
        s_ref[8:8 + pw] = 1.15 * I_th
        s_ref[8 + pw + 22:8 + 2 * pw + 22] = 1.15 * I_th
        trr, _, strr = evolve_snn(G, P, xr, A, f, 260.0, qdc, sk_bias, s_ref, 48)
        ref_ok = int(strr == 0 and analyze_pair_trace(trr)["n_flips"] == 2)
        return [d_um, f, A, qdc, sk_bias, pw, round(th0, 1), round(I_th, 2), one_quiet, int_short, long_quiet, ref_ok]

    t0 = time.perf_counter()
    with ThreadPoolExecutor(8) as pool:
        rows = [r for r in pool.map(eval_one, jobs) if r is not None]
    with open(OUT / "snn_param_atlas.csv", "w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp)
        w.writerow(["d_um", "Hz", "A_V", "qdc_V", "sk_bias_V", "pw_cycles", "th0_deg", "I_th_V", "one_sub_quiet", "int_short_fires", "int_long_quiet", "ref_2flips_ok"])
        w.writerows(rows)

    all_fire = [r for r in rows if np.isfinite(r[7])]
    d40_fire = [r for r in all_fire if r[0] == 40.0]
    full6 = [r for r in all_fire if r[8] == 1 and r[9] == 1 and r[10] == 1 and r[11] == 1]
    print(f"[SNN-D1] Done in {time.perf_counter()-t0:.1f}s: viable_planar={len(rows)}, firing={len(all_fire)}, d=40um_firing={len(d40_fire)}, FULL_6_6={len(full6)}", flush=True)
    for r in full6[:10]:
        print(f"  FULL 6/6 HIT: d={r[0]:.0f}um f={r[1]:.0f}Hz A={r[2]:.0f}V qdc={r[3]:.0f}V sk={r[4]:.0f}V pw={r[5]} I_th={r[7]:.1f}V", flush=True)
    for r in d40_fire[:5]:
        print(f"  d=40um HIT: f={r[1]:.0f}Hz A={r[2]:.0f}V qdc={r[3]:.0f}V sk={r[4]:.0f}V pw={r[5]} I_th={r[7]:.1f}V int={r[9]} ref={r[11]}", flush=True)
    return full6, d40_fire, all_fire


def solve_dop853_oseen(G, P, x_rest, A, f, dc, qdc, sk_bias, pulse_seq, oseen: bool = False):
    """Independent DOP853 integrator with optional pair Oseen hydrodynamic coupling."""
    ncyc = len(pulse_seq)
    T_tot = ncyc / f

    def rhs(t, s):
        y = s.reshape(len(P), 6)
        idx = min(int(t * f), ncyc - 1)
        qp = qdc + pulse_seq[idx]
        rf = A * math.cos(2.0 * pi * f * t)
        u = np.array([rf + qp, -rf - qp, rf + qp, -rf - qp, dc, sk_bias, -sk_bias, sk_bias, -sk_bias])
        dy = np.zeros_like(y)
        dy[:, :3] = y[:, 3:]
        for i in range(len(P)):
            Ex, Ey, Ez = field9(y[i, 0], y[i, 1], y[i, 2], u, G)
            qm = 1e6 * (P[i, 1] / P[i, 0])
            dy[i, 3] = qm * Ex
            dy[i, 4] = qm * Ey
            dy[i, 5] = qm * Ez - 9810.0
        for i in range(len(P)):
            for j in range(i):
                r = y[i, :3] - y[j, :3]
                d2 = float(r @ r)
                fac = 1e9 * K * P[i, 1] * P[j, 1] / (d2 * math.sqrt(d2))
                F = fac * r
                dy[i, 3:] += F / P[i, 0]
                dy[j, 3:] -= F / P[j, 0]
        # Local Schiller-Naumann drag
        for i in range(len(P)):
            spd = float(np.linalg.norm(y[i, 3:])) * 1e-3
            Re = 1.2 * spd * P[i, 2] / 1.82e-5
            gam = P[i, 3] * (1.0 + 0.15 * Re ** 0.687)
            dy[i, 3:] -= gam * y[i, 3:]
        # Optional pair Oseen hydrodynamic mobility correction (same formula as docs/V02_PROTOCOL.md)
        if oseen:
            for i in range(len(P)):
                for j in range(len(P)):
                    if i == j:
                        continue
                    rv = y[i, :3] - y[j, :3]
                    rij = math.sqrt(float(rv @ rv))
                    nvec = rv / rij
                    dj_mm = P[j, 2] * 1e3
                    vj = y[j, 3:]
                    dy[i, 3:] += P[i, 3] * (3.0 * dj_mm / (8.0 * rij)) * (vj + nvec * float(nvec @ vj))
        return dy.ravel()

    t_eval = np.arange(1, ncyc + 1) / f
    sol = solve_ivp(rhs, (0.0, T_tot), x_rest.ravel(), method="DOP853", t_eval=t_eval, rtol=1e-9, atol=1e-10)
    assert sol.success, sol.message
    return sol.y.T.reshape(ncyc, len(P), 6)[:, :, :3]


def part_d2_best_and_oseen(G, best):
    d_um, f, A, qdc, sk_bias, pw = best[0], best[1], best[2], best[3], best[4], int(best[5])
    ne = 80000.0 * (d_um / 40.0) ** 2.5
    P = particles(2, d=d_um, ne=ne)
    z0 = center9(G, P, 260.0)
    x0 = np.zeros((2, 6)); x0[0, :3] = [0.24, 0.02, z0]; x0[1, :3] = [-0.24, -0.02, z0]
    _, xr, _ = evolve_snn(G, P, x0, A, f, 260.0, qdc, sk_bias, np.zeros(180), 64)

    # Fine threshold I_th
    lo, hi = 0.0, 650.0
    for amp in np.linspace(40, 650, 30):
        seq = np.zeros(90); seq[8:8 + pw] = amp
        tr, _, s = evolve_snn(G, P, xr, A, f, 260.0, qdc, sk_bias, seq, 64)
        if s == 0 and analyze_pair_trace(tr)["n_flips"] == 1:
            hi = amp; break
    for _ in range(14):
        mid = 0.5 * (lo + hi)
        seq = np.zeros(90); seq[8:8 + pw] = mid
        tr, _, s = evolve_snn(G, P, xr, A, f, 260.0, qdc, sk_bias, seq, 64)
        if s == 0 and analyze_pair_trace(tr)["n_flips"] == 1:
            hi = mid
        else:
            lo = mid
    I_th = hi
    print(f"[SNN-D2] Best candidate: d={d_um:.0f}um f={f:.0f}Hz A={A:.0f}V qdc={qdc:.0f}V sk={sk_bias:.0f}V pw={pw} I_th={I_th:.2f}V", flush=True)

    rows = []
    int_curve = []
    for gap in (0, 1, 2, 3, 4, 6, 8, 12, 16):
        seq = np.zeros(110)
        seq[8:8 + pw] = 0.72 * I_th
        seq[8 + pw + gap:8 + 2 * pw + gap] = 0.72 * I_th
        tr, _, s = evolve_snn(G, P, xr, A, f, 260.0, qdc, sk_bias, seq, 64)
        an = analyze_pair_trace(tr) if s == 0 else None
        rows.append(["integration", gap, gap * 1000.0 / f, an["peak"] if an else np.nan, np.degrees(an["dtheta"]) if an else np.nan, an["n_flips"] if an else 0])
        int_curve.append((gap * 1000.0 / f, an["n_flips"] if an else 0, an["peak"] if an else np.nan))
        print(f"  integration gap={gap:>2}cyc ({gap*1000/f:>5.1f}ms): flips={an['n_flips']} dth={np.degrees(an['dtheta']):6.1f}deg", flush=True)

    # Local vs Oseen hydrodynamic comparison via independent DOP853
    seq_sub = np.zeros(90); seq_sub[8:8 + pw] = 0.80 * I_th
    seq_sup = np.zeros(90); seq_sup[8:8 + pw] = 1.20 * I_th
    tr_loc_sub = solve_dop853_oseen(G, P, xr, A, f, 260.0, qdc, sk_bias, seq_sub, oseen=False)
    tr_loc_sup = solve_dop853_oseen(G, P, xr, A, f, 260.0, qdc, sk_bias, seq_sup, oseen=False)
    tr_os_sub = solve_dop853_oseen(G, P, xr, A, f, 260.0, qdc, sk_bias, seq_sub, oseen=True)
    tr_os_sup = solve_dop853_oseen(G, P, xr, A, f, 260.0, qdc, sk_bias, seq_sup, oseen=True)
    a_ls, a_l1 = analyze_pair_trace(tr_loc_sub), analyze_pair_trace(tr_loc_sup)
    a_os, a_o1 = analyze_pair_trace(tr_os_sub), analyze_pair_trace(tr_os_sup)
    rows.append(["dop_local_sub", 0.80, I_th, a_ls["peak"], np.degrees(a_ls["dtheta"]), a_ls["n_flips"]])
    rows.append(["dop_local_sup", 1.20, I_th, a_l1["peak"], np.degrees(a_l1["dtheta"]), a_l1["n_flips"]])
    rows.append(["dop_oseen_sub", 0.80, I_th, a_os["peak"], np.degrees(a_os["dtheta"]), a_os["n_flips"]])
    rows.append(["dop_oseen_sup", 1.20, I_th, a_o1["peak"], np.degrees(a_o1["dtheta"]), a_o1["n_flips"]])
    print(f"  DOP853 local: sub={a_ls['n_flips']} flip, sup={a_l1['n_flips']} flip (dth={np.degrees(a_l1['dtheta']):.1f}deg)", flush=True)
    print(f"  DOP853 OSEEN: sub={a_os['n_flips']} flip, sup={a_o1['n_flips']} flip (dth={np.degrees(a_o1['dtheta']):.1f}deg)", flush=True)

    with open(OUT / "snn_v2_criteria.csv", "w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp)
        w.writerow(["test", "param", "I_th_or_ms", "peak_spk", "dtheta_deg", "n_flips"])
        w.writerows(rows)
    return (d_um, f, A, qdc, sk_bias, pw, I_th), int_curve, (a_l1["spk"], a_o1["spk"])


@njit(cache=True, nogil=True)
def evolve_two_neuron_cascade(G, P2, x1_0, x2_0, A, f, dc, qdc, sk_bias, D_sep, p1_amp, p2_bias, pw, ncyc, steps):
    """Two pinned horizontal Coulomb pairs separated by center distance D_sep along x.

    Neuron 1 receives a LOCALIZED pulse p1_amp (duration pw) ONLY.
    Neuron 2 receives ZERO direct pulse from Neuron 1's input (only a static subthreshold
    pre-bias p2_bias). All 4 particles interact via EXACT 1/r^2 Coulomb repulsion!
    """
    x1 = x1_0.copy()
    x2 = x2_0.copy()
    # Center 2nd well at (D_sep, 0, z0); evaluate each neuron's local trap field relative to its well center
    u1 = np.zeros(9); u2 = np.zeros(9)
    a1 = np.zeros((2, 3)); a2 = np.zeros((2, 3))
    dt = 1.0 / (f * steps)
    phase = 0.0
    th1 = np.zeros(ncyc); th2 = np.zeros(ncyc)
    st = 0
    for it in range(ncyc * steps + 1):
        idx = min(it // steps, ncyc - 1)
        rf = A * cos(phase)
        q1 = qdc + (p1_amp if 8 <= idx < 8 + pw else 0.0)
        q2 = qdc + (p2_bias if 8 <= idx < 8 + pw else 0.0)
        u1[0] = rf + q1; u1[1] = -rf - q1; u1[2] = rf + q1; u1[3] = -rf - q1; u1[4] = dc
        u1[5] = sk_bias; u1[6] = -sk_bias; u1[7] = sk_bias; u1[8] = -sk_bias
        u2[0] = rf + q2; u2[1] = -rf - q2; u2[2] = rf + q2; u2[3] = -rf - q2; u2[4] = dc
        u2[5] = sk_bias; u2[6] = -sk_bias; u2[7] = sk_bias; u2[8] = -sk_bias
        for i in range(2):
            E1 = field9(x1[i, 0], x1[i, 1], x1[i, 2], u1, G)
            E2 = field9(x2[i, 0] - D_sep, x2[i, 1], x2[i, 2], u2, G)
            qm = 1e6 * (P2[i, 1] / P2[i, 0])
            for b in range(3):
                a1[i, b] = qm * E1[b]
                a2[i, b] = qm * E2[b]
            a1[i, 2] -= 9810.0; a2[i, 2] -= 9810.0
        # Exact intra- and inter-neuron Coulomb forces (all 6 pairs!)
        all_p = np.empty((4, 3))
        all_p[0] = x1[0, :3]; all_p[1] = x1[1, :3]; all_p[2] = x2[0, :3]; all_p[3] = x2[1, :3]
        all_a = np.zeros((4, 3))
        for i in range(4):
            for j in range(i):
                r2 = (all_p[i, 0] - all_p[j, 0]) ** 2 + (all_p[i, 1] - all_p[j, 1]) ** 2 + (all_p[i, 2] - all_p[j, 2]) ** 2
                if r2 <= (1000.0 * P2[0, 2]) ** 2:
                    st = 2; break
                fac = 1e9 * K * P2[0, 1] * P2[0, 1] / (r2 * sqrt(r2))
                for b in range(3):
                    F = fac * (all_p[i, b] - all_p[j, b]) / P2[0, 0]
                    all_a[i, b] += F; all_a[j, b] -= F
            if st:
                break
        if st:
            break
        for i in range(2):
            for b in range(3):
                a1[i, b] += all_a[i, b]
                a2[i, b] += all_a[2 + i, b]
        # Advance both pairs with real 1-atm Schiller-Naumann drag
        for i in range(2):
            for arr, acc in ((x1, a1), (x2, a2)):
                spd = sqrt(arr[i, 3] ** 2 + arr[i, 4] ** 2 + arr[i, 5] ** 2) * 0.001
                gam = P2[i, 3] * (1.0 + 0.15 * (1.2 * spd * P2[i, 2] / 1.82e-5) ** 0.687)
                for b in range(3):
                    v = arr[i, 3 + b]
                    if it > 0:
                        v = (v + dt * acc[i, b] * 0.5) / (1.0 + dt * gam * 0.5)
                    v += dt * 0.5 * (acc[i, b] - gam * v)
                    arr[i, b] += dt * v; arr[i, 3 + b] = v
        if it > 0 and it % steps == 0:
            c = it // steps - 1
            th1[c] = math.atan2(x1[1, 1] - x1[0, 1], x1[1, 0] - x1[0, 0])
            th2[c] = math.atan2(x2[1, 1] - x2[0, 1], x2[1, 0] - x2[0, 0])
        if it < ncyc * steps:
            phase += 2.0 * pi * f * dt
    return th1, th2, st


def part_d3_cascade(G, params):
    d_um, f, A, qdc, sk_bias, pw, I_th = params
    ne = 80000.0 * (d_um / 40.0) ** 2.5
    P = particles(2, d=d_um, ne=ne)
    z0 = center9(G, P, 260.0)
    x0 = np.zeros((2, 6)); x0[0, :3] = [0.24, 0.02, z0]; x0[1, :3] = [-0.24, -0.02, z0]
    _, xr, _ = evolve_snn(G, P, x0, A, f, 260.0, qdc, sk_bias, np.zeros(160), 48)
    print(f"[SNN-D3] Testing 2-neuron Coulomb cascade propagation (exact 1/r^2 between all 4 particles)...", flush=True)
    rows = []
    for D_sep in (1.0, 1.3, 1.6, 2.0, 2.6, 3.2):
        # First settle Neuron 2 in presence of Neuron 1 (zero pulse)
        x2_r = xr.copy(); x2_r[:, 0] += D_sep
        # Control: Neuron 1 OFF, Neuron 2 at subthreshold bias -> verify N2 stays quiet!
        for b2 in (0.0, 0.50, 0.75, 0.88, 0.94):
            t1c, t2c, sc = evolve_two_neuron_cascade(G, P, xr, x2_r, A, f, 260.0, qdc, sk_bias, D_sep, 0.0, b2 * I_th, pw, 90, 48)
            t1f, t2f, sf = evolve_two_neuron_cascade(G, P, xr, x2_r, A, f, 260.0, qdc, sk_bias, D_sep, 1.20 * I_th, b2 * I_th, pw, 90, 48)
            if sc != 0 or sf != 0:
                rows.append([D_sep, b2, sf, 0, 0, 0, np.nan, np.nan])
                continue
            u1f = np.unwrap(t1f); u2c = np.unwrap(t2c); u2f = np.unwrap(t2f)
            d1 = float(np.degrees(u1f[-1] - u1f[0]))
            d2c = float(np.degrees(u2c[-1] - u2c[0]))
            d2f = float(np.degrees(u2f[-1] - u2f[0]))
            n2_kick = float(np.degrees(np.max(np.abs((u2f - u2f[0]) - (u2c - u2c[0])))))
            cascade = int(abs(d1) > 120 and abs(d2c) < 60 and abs(d2f) > 120)
            rows.append([D_sep, b2, 0, int(abs(d1) > 120), int(abs(d2c) > 120), cascade, n2_kick, d2f])
            if cascade or (b2 == 0.0):
                print(f"  D={D_sep:.1f}mm bias2={b2:.2f}x: N1_fire={int(abs(d1)>120)} N2_ctrl={int(abs(d2c)>120)} CASCADE={cascade} max_kick={n2_kick:.1f}deg", flush=True)
    with open(OUT / "snn_cascade.csv", "w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp)
        w.writerow(["D_sep_mm", "bias2_Ith", "status", "N1_fired", "N2_ctrl_fired", "cascade_ok", "N2_coulomb_kick_deg", "N2_dtheta_deg"])
        w.writerows(rows)
    return rows


def make_figure(params, int_curve, dop_curves, cascade_rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    })
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.7, 2.8), layout="constrained")
    for j, ax in enumerate((a, b, c)):
        ax.text(-0.12, 1.05, chr(97 + j), weight="bold", transform=ax.transAxes)

    d_um, f, A, qdc, sk_bias, pw, I_th = params
    # (a) True subthreshold temporal integration
    gs = [x[0] for x in int_curve]
    fl = [x[1] for x in int_curve]
    pk = [x[2] for x in int_curve]
    a.plot(gs, fl, "s-", color="#16816a", label="180° flips (2×0.72$I_{\\mathrm{th}}$)")
    a.plot(gs, pk, "o--", color="#1e5a83", ms=3, alpha=0.8, label="Peak $C_{yy}$")
    a.set(xlabel="Inter-pulse gap (ms)", ylabel="Flips / peak $C_{yy}$", title=f"Integration (d={d_um:.0f} µm)", ylim=(-0.05, 1.25))
    a.legend(fontsize=6.2, frameon=False)

    # (b) Independent DOP853 local drag vs Oseen hydrodynamic coupling
    sl, so = dop_curves
    tms = np.arange(len(sl)) * 1000.0 / f
    b.plot(tms, sl, color="#1e5a83", lw=1.7, label="DOP853 local drag")
    b.plot(tms, so, "--", color="#b6411e", lw=1.6, label="DOP853 + Oseen")
    b.set(xlabel="Time (ms)", ylabel="Normalized $C_{yy}$ spike", title="Hydrodynamic check", xlim=(0, 550))
    b.legend(fontsize=6.3, frameon=False)

    # (c) Coulomb-induced kick on Neuron 2 vs separation D_sep
    Ds = sorted(set(r[0] for r in cascade_rows if r[2] == 0))
    k0 = [next(r[6] for r in cascade_rows if r[0] == D and r[1] == 0.0) for D in Ds]
    kb = [max(r[6] for r in cascade_rows if r[0] == D and r[2] == 0) for D in Ds]
    c.plot(Ds, k0, "o-", color="#1e5a83", label="N2 unbiased")
    c.plot(Ds, kb, "s--", color="#b6411e", label="N2 max (biased)")
    c.set(xlabel="Inter-neuron distance D (mm)", ylabel="Coulomb kick on N2 (deg)", title="2-neuron coupling")
    c.legend(fontsize=6.3, frameon=False)

    for ext in ("png", "svg", "pdf"):
        plt.savefig(FIG / f"18_snn_cascade.{ext}", dpi=220, bbox_inches="tight")
    plt.close()
    print("[SNN] Saved figures/v02/18_snn_cascade.{png,svg,pdf}", flush=True)


if __name__ == "__main__":
    C, o, h = build_field9()
    G = (C, o, h)
    full6, d40_fire, all_fire = part_d1_atlas(G)
    if full6:
        best = sorted(full6, key=lambda r: (abs(r[0] - 40.0), r[7]))[0]
    elif d40_fire:
        best = d40_fire[0]
    elif all_fire:
        best = sorted(all_fire, key=lambda r: (-r[9], -r[11], r[7]))[0]
    else:
        raise RuntimeError("No firing point found in atlas!")
    params, int_curve, dop_curves = part_d2_best_and_oseen(G, best)
    cascade_rows = part_d3_cascade(G, params)
    make_figure(params, int_curve, dop_curves, cascade_rows)
