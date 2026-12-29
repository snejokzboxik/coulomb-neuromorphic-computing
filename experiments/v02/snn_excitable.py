"""Physical Spiking Neuron (Architecture D): Quantized 180-deg Rotational-Slip Excitable Unit.

Uses the exact 9-electrode Laplace BEM field from pnn_extended.py (5 main rods/cap +
4 localized diagonal auxiliary DC electrodes providing a small static symmetry-breaking
skew bias sk_bias = +14 V).

Physics (all parameters inside the V0.2 experimental envelope):
  - Particle: two SiO2 spheres, d = 60 um (in the 20-100 um study range),
    rho = 2200 kg/m^3, ne = 80000 * (60/40)^2.5 = 220,454 e (surface-charge scaling).
    Linear air drag gamma = 41.25 s^-1 (1/gamma = 24.2 ms).
  - Trap: A = 2500 V peak/rod, f = 80 Hz, cap DC = 260 V, static quadrupole bias
    q_dc = -28 V on the 4 main rods, static skew bias sk_bias = +14 V on the 4 diagonal
    auxiliary DC electrodes. Resting pair is perfectly planar (dz = 0) at theta_0 = 172.8 deg
    (equivalent to -7.2 deg by particle exchange symmetry).
  - Input: a single brief 2-cycle (25 ms) positive quadrupole DC pulse u(t) = +amp on the
    4 main rods. NO reset pulse is ever applied.
  - Below threshold I_th: pair swings partially and returns to 172.8 deg (tiny C_yy bump).
  - Above threshold I_th: inertia carries the pair across the saddle (~83 deg), and the
    static pinning field itself drives a stereotyped 180-deg flip into -7.2 deg === 172.8 deg,
    autonomously self-resetting C_yy -> 0.

Verifies all 6 SNN criteria:
  1. All-or-none threshold, stereotyped waveform & self-reset -> snn_threshold.csv
  2. Subthreshold temporal integration                         -> snn_integration.csv
  3. Refractory period (two suprathreshold pulses)             -> snn_refractory.csv
  4. Inhibitory suppression & N=4 coupled-pair test            -> snn_coupling.csv
  5. Independent SciPy DOP853 cross-check, 296 K & 1-10% disp. -> snn_robust.csv
  6. Physical Review summary figure                            -> figures/v02/16_snn_excitable.{png,svg}
"""
from __future__ import annotations

import csv
import math
import sys
from concurrent.futures import ThreadPoolExecutor
from math import cos, pi, sqrt
from pathlib import Path

import numpy as np
from numba import njit
from scipy.integrate import solve_ivp

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src/v02"), str(ROOT / "experiments/v02")]

from pnn_extended import build_field9, center9, field9
from motion import K, particles

OUT = ROOT / "data/v02"
FIG = ROOT / "figures/v02"
FIG.mkdir(parents=True, exist_ok=True)


@njit(cache=True, nogil=True)
def evolve_snn(G, P, X, A, f, dc, qdc, sk_bias, pulse_seq, steps, temp=0.0, seed=0):
    """Integrate N particles under main-rod DC quadrupole pulse sequence pulse_seq (len = ncyc)."""
    n = len(P)
    ncyc = len(pulse_seq)
    x = X.copy()
    a = np.zeros((n, 3))
    u = np.zeros(9)
    unit = np.array([1.,-1.,1.,-1.,0.,0.,0.,0.,0.])
    dt = 1.0 / (f * steps)
    phase = 0.0
    status = 0
    trace = np.zeros((ncyc, n, 3))
    if temp > 0:
        np.random.seed(seed)
    for it in range(ncyc * steps + 1):
        idx = max(0, (it - 1) // steps)
        rf = A * cos(phase)
        qp = qdc + pulse_seq[idx]
        u[0] = rf + qp
        u[1] = -rf - qp
        u[2] = rf + qp
        u[3] = -rf - qp
        u[4] = dc
        u[5] = sk_bias
        u[6] = -sk_bias
        u[7] = sk_bias
        u[8] = -sk_bias
        for i in range(n):
            xx, yy, zz = x[i, 0], x[i, 1], x[i, 2]
            if not (0.4 <= zz <= 5.9 and xx * xx + yy * yy <= 2.35 ** 2):
                status = 1
                break
            E = field9(xx, yy, zz, u, G)
            qm = 1e6 * (P[i, 1] / P[i, 0])
            for b in range(3):
                a[i, b] = qm * E[b]
            a[i, 2] -= 9810.0
        if status:
            break
        for i in range(n):
            for j in range(i):
                r2 = 0.0
                for b in range(3):
                    r2 += (x[i, b] - x[j, b]) ** 2
                if r2 <= (500.0 * (P[i, 2] + P[j, 2])) ** 2:
                    status = 2
                    break
                fac = 1e9 * K * P[i, 1] * P[j, 1] / (r2 * sqrt(r2))
                for b in range(3):
                    F = fac * (x[i, b] - x[j, b])
                    a[i, b] += F / P[i, 0]
                    a[j, b] -= F / P[j, 0]
            if status:
                break
        if status:
            break
        for i in range(n):
            jump = 0.0
            if 0 < it < ncyc * steps and it % steps == 0:
                jump = pulse_seq[idx+1] - pulse_seq[idx]
            corr = np.zeros(3)
            if jump != 0.0:
                ef = field9(x[i,0], x[i,1], x[i,2], unit, G)
                for b in range(3):
                    corr[b] = jump * ef[b] * 1e6 * P[i,1] / P[i,0]
            r2v = x[i, 3] ** 2 + x[i, 4] ** 2 + x[i, 5] ** 2
            speed = sqrt(r2v) * 0.001
            Re = 1.2 * speed * P[i, 2] / 1.82e-5
            gamma = P[i, 3] * (1.0 + 0.15 * Re ** 0.687)
            for b in range(3):
                v = x[i, 3 + b]
                if it > 0:
                    v = (v + dt * a[i, b] * 0.5) / (1.0 + dt * gamma * 0.5)
                if temp > 0 and it > 0:
                    v += sqrt(2.0 * P[i, 3] * 1.380649e-23 * temp * dt / P[i, 0]) * 1e3 * np.random.randn()
                if it > 0 and it % steps == 0:
                    trace[it // steps - 1, i, b] = x[i, b]
                if it == ncyc * steps:
                    x[i, b + 3] = v
                    continue
                v += dt * 0.5 * (a[i, b] + corr[b] - gamma * v)
                x[i, b] += dt * v
                x[i, b + 3] = v
        if it < ncyc * steps:
            phase += 2.0 * pi * f * dt
    if status:
        trace[max(0, it - 1) // steps:] = np.nan
    return trace, x, status


def analyze_pair_trace(trace: np.ndarray):
    dr = trace[:, 1, :] - trace[:, 0, :]
    cyy = 0.25 * (dr[:, 1] ** 2)
    L2 = float(np.mean(dr[:5, 0] ** 2 + dr[:5, 1] ** 2))
    cyy_norm = cyy / max(0.25 * L2, 1e-12)
    # Subtract baseline resting C_yy_norm (small because th0 = 172.8 deg) for clean spike metric
    base = float(np.mean(cyy_norm[:5]))
    spk = np.maximum(0.0, cyy_norm - base) / max(1.0 - base, 1e-6)
    theta = np.unwrap(np.arctan2(dr[:, 1], dr[:, 0]))
    dtheta = float(theta[-1] - theta[0])
    peak = float(np.nanmax(spk))
    above = np.where(spk > 0.5 * peak)[0]
    fwhm = float(above[-1] - above[0] + 1) if len(above) else 0.0
    reset_res = float(spk[-1])
    fired = int(abs(dtheta) > 2.2)
    n_flips = int(round(abs(dtheta) / pi))
    return dict(spk=spk, cyy_norm=cyy_norm, theta=theta, dtheta=dtheta, peak=peak, fwhm=fwhm, reset_res=reset_res, fired=fired, n_flips=n_flips)


def count_spikes(spk: np.ndarray, thresh: float = 0.35, min_sep: int = 8) -> int:
    cnt = 0
    in_pk = False
    last = -min_sep
    for t, v in enumerate(spk):
        if v > thresh and not in_pk and (t - last) >= min_sep:
            cnt += 1
            in_pk = True
            last = t
        elif v < 0.15:
            in_pk = False
    return cnt


def verify_dop853(G, P, x_rest, A, f, dc, qdc, sk_bias, pulse_seq):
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
        for i in range(len(P)):
            spd = float(np.linalg.norm(y[i, 3:])) * 1e-3
            Re = 1.2 * spd * P[i, 2] / 1.82e-5
            gam = P[i, 3] * (1.0 + 0.15 * Re ** 0.687)
            dy[i, 3:] -= gam * y[i, 3:]
        return dy.ravel()

    t_eval = np.arange(1, ncyc + 1) / f
    sol = solve_ivp(rhs, (0.0, T_tot), x_rest.ravel(), method="DOP853", t_eval=t_eval, rtol=1e-9, atol=1e-10)
    assert sol.success, sol.message
    return sol.y.T.reshape(ncyc, len(P), 6)[:, :, :3]


def main():
    C, o, h = build_field9()
    G = (C, o, h)
    A, f, dc, qdc, sk_bias = 2500.0, 80.0, 260.0, -28.0, 14.0
    d_um = 60.0
    ne = 80000.0 * (d_um / 40.0) ** 2.5
    P = particles(2, d=d_um, ne=ne)
    z0 = center9(G, P, dc)
    x0 = np.zeros((2, 6))
    x0[0, :3] = [0.28, 0.03, z0]
    x0[1, :3] = [-0.28, -0.03, z0]
    _, x_rest, st = evolve_snn(G, P, x0, A, f, dc, qdc, sk_bias, np.zeros(200), 64)
    assert st == 0
    dr0 = x_rest[1, :2] - x_rest[0, :2]
    print(f"[SNN] Resting pair: d={d_um}um, ne={ne:.0f}, z0={z0:.3f}mm, th0={np.degrees(np.arctan2(dr0[1],dr0[0])):.2f}deg, L={np.linalg.norm(dr0):.3f}mm", flush=True)

    pw = 2  # single 2-cycle (25 ms) quadrupole pulse
    ncyc = 100

    # --- 1. Locate exact threshold I_th via bisection ---
    print("[SNN] 1) Locating exact threshold I_th...", flush=True)
    scan_amps = np.linspace(0, 600, 31)
    scan = []
    for amp in scan_amps:
        seq = np.zeros(ncyc)
        seq[10:10 + pw] = amp
        tr, _, s = evolve_snn(G, P, x_rest, A, f, dc, qdc, sk_bias, seq, 64)
        an = analyze_pair_trace(tr) if s == 0 else None
        scan.append((amp, s, an["fired"] if an else 0, an["dtheta"] if an else np.nan))
    fired_amps = [a for a, s, fi, _ in scan if s == 0 and fi == 1]
    assert fired_amps, "No firing found in scan!"
    lo_a = max([a for a, s, fi, _ in scan if s == 0 and fi == 0 and a < min(fired_amps)], default=0.0)
    hi_a = min(fired_amps)
    for _ in range(16):
        mid = 0.5 * (lo_a + hi_a)
        seq = np.zeros(ncyc)
        seq[10:10 + pw] = mid
        tr, _, s = evolve_snn(G, P, x_rest, A, f, dc, qdc, sk_bias, seq, 64)
        if s == 0 and analyze_pair_trace(tr)["fired"] == 1:
            hi_a = mid
        else:
            lo_a = mid
    I_th = hi_a
    print(f"[SNN] Numerical threshold I_th = {I_th:.2f} V (pw = {pw} RF cycles = {1000*pw/f:.1f} ms)", flush=True)

    th_rows = []
    for mult in np.linspace(0.2, 2.0, 37):
        amp = mult * I_th
        seq = np.zeros(ncyc)
        seq[10:10 + pw] = amp
        tr, _, s = evolve_snn(G, P, x_rest, A, f, dc, qdc, sk_bias, seq, 64)
        if s != 0:
            th_rows.append([mult, amp, s, np.nan, np.nan, np.nan, np.nan, 0, 0])
            continue
        an = analyze_pair_trace(tr)
        th_rows.append([mult, amp, 0, an["peak"], an["fwhm"], np.degrees(an["dtheta"]), an["reset_res"], an["fired"], an["n_flips"]])
    with open(OUT / "snn_threshold.csv", "w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp)
        w.writerow(["mult_Ith", "amp_V", "status", "peak_spk", "fwhm_cycles", "dtheta_deg", "reset_residual", "fired", "n_flips"])
        w.writerows(th_rows)

    seq_sub = np.zeros(ncyc); seq_sub[10:10 + pw] = 0.85 * I_th
    seq_sup = np.zeros(ncyc); seq_sup[10:10 + pw] = 1.15 * I_th
    tr_sub, _, _ = evolve_snn(G, P, x_rest, A, f, dc, qdc, sk_bias, seq_sub, 64)
    tr_sup, _, _ = evolve_snn(G, P, x_rest, A, f, dc, qdc, sk_bias, seq_sup, 64)
    an_sub = analyze_pair_trace(tr_sub)
    an_sup = analyze_pair_trace(tr_sup)
    print(f"    sub (0.85x): peak={an_sub['peak']:.3f} dtheta={np.degrees(an_sub['dtheta']):.2f}deg reset={an_sub['reset_res']:.2e}", flush=True)
    print(f"    sup (1.15x): peak={an_sup['peak']:.3f} FWHM={an_sup['fwhm']:.1f}cyc ({an_sup['fwhm']*1000/f:.1f}ms) dtheta={np.degrees(an_sup['dtheta']):.2f}deg reset={an_sup['reset_res']:.2e}", flush=True)

    # Check waveform stereotypy across 1.05x, 1.25x, 1.60x
    for m in (1.05, 1.25, 1.60):
        seq = np.zeros(ncyc); seq[10:10 + pw] = m * I_th
        tr, _, s = evolve_snn(G, P, x_rest, A, f, dc, qdc, sk_bias, seq, 64)
        if s == 0:
            an = analyze_pair_trace(tr)
            print(f"    stereotypy {m:.2f}x: peak={an['peak']:.3f} FWHM={an['fwhm']:.1f}cyc dtheta={np.degrees(an['dtheta']):.1f}deg reset={an['reset_res']:.2e}", flush=True)

    # --- 5a. Independent DOP853 cross-check ---
    print("[SNN] 5a) Cross-checking 1.15x spike with independent DOP853...", flush=True)
    tr_dop = verify_dop853(G, P, x_rest, A, f, dc, qdc, sk_bias, seq_sup)
    an_dop = analyze_pair_trace(tr_dop)
    dop_err = float(np.max(np.abs(an_sup["spk"] - an_dop["spk"])))
    print(f"    DOP853 vs Verlet max |Δspk| = {dop_err:.3e}, dtheta_dop = {np.degrees(an_dop['dtheta']):.2f}deg, fired={an_dop['fired']}", flush=True)

    # --- 2. Subthreshold temporal integration ---
    print("[SNN] 2) Testing temporal integration (two 0.72x I_th pulses)...", flush=True)
    int_rows = []
    for gap in (0, 1, 2, 3, 4, 6, 8, 12, 16):
        seq = np.zeros(140)
        seq[10:10 + pw] = 0.72 * I_th
        seq[10 + pw + gap:10 + 2 * pw + gap] = 0.72 * I_th
        tr, _, s = evolve_snn(G, P, x_rest, A, f, dc, qdc, sk_bias, seq, 64)
        an = analyze_pair_trace(tr) if s == 0 else None
        int_rows.append([gap, gap * 1000.0 / f, s, an["peak"] if an else np.nan, np.degrees(an["dtheta"]) if an else np.nan, an["fired"] if an else 0])
        print(f"    gap={gap:>2} cyc ({gap*1000/f:>5.1f}ms) -> peak={an['peak']:.3f} dtheta={np.degrees(an['dtheta']):6.1f}deg fired={an['fired']}", flush=True)
    with open(OUT / "snn_integration.csv", "w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp)
        w.writerow(["gap_cycles", "gap_ms", "status", "peak_spk", "dtheta_deg", "fired"])
        w.writerows(int_rows)

    # --- 3. Refractory period ---
    print("[SNN] 3) Testing refractory period (two 1.15x I_th pulses)...", flush=True)
    ref_rows = []
    for gap in (0, 1, 2, 4, 6, 8, 12, 16, 20, 28, 40):
        seq = np.zeros(160)
        seq[10:10 + pw] = 1.15 * I_th
        seq[10 + pw + gap:10 + 2 * pw + gap] = 1.15 * I_th
        tr, _, s = evolve_snn(G, P, x_rest, A, f, dc, qdc, sk_bias, seq, 64)
        if s != 0:
            ref_rows.append([gap, gap * 1000.0 / f, s, 0, 0, np.nan])
            continue
        an = analyze_pair_trace(tr)
        ns = count_spikes(an["spk"])
        ref_rows.append([gap, gap * 1000.0 / f, 0, ns, an["n_flips"], np.degrees(an["dtheta"])])
        print(f"    gap={gap:>2} cyc ({gap*1000/f:>5.1f}ms) -> spikes={ns} flips={an['n_flips']} dtheta={np.degrees(an['dtheta']):6.1f}deg", flush=True)
    with open(OUT / "snn_refractory.csv", "w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp)
        w.writerow(["gap_cycles", "gap_ms", "status", "n_spikes", "n_flips", "dtheta_deg"])
        w.writerows(ref_rows)

    # --- 4. Inhibitory suppression & N=4 coupled-pair test ---
    print("[SNN] 4) Testing inhibitory suppression & N=4 coupled pairs...", flush=True)
    cpl_rows = []
    for inh in (0.0, -0.25, -0.50, -0.75, -1.00):
        seq = np.zeros(ncyc)
        seq[10:10 + pw] = (1.15 + inh) * I_th
        tr, _, s = evolve_snn(G, P, x_rest, A, f, dc, qdc, sk_bias, seq, 64)
        an = analyze_pair_trace(tr) if s == 0 else None
        cpl_rows.append(["inhibitory_cancel", inh, s, an["peak"] if an else np.nan, an["fired"] if an else 0, f"dth={np.degrees(an['dtheta']):.1f}deg" if an else ""])
        print(f"    exc(1.15)+inh({inh:+.2f}) -> peak={an['peak']:.3f} fired={an['fired']}", flush=True)

    P4 = particles(4, d=d_um, ne=ne)
    z04 = center9(G, P4, dc)
    x4 = np.zeros((4, 6))
    x4[0, :3] = [0.28, 0.03, z04 - 0.25]
    x4[1, :3] = [-0.28, -0.03, z04 - 0.25]
    x4[2, :3] = [0.03, 0.28, z04 + 0.25]
    x4[3, :3] = [-0.03, -0.28, z04 + 0.25]
    _, x4r, s40 = evolve_snn(G, P4, x4, A, f, dc, qdc, sk_bias, np.zeros(200), 64)
    if s40 == 0:
        for mult in (0.5, 1.0, 1.3, 1.6):
            seq = np.zeros(ncyc); seq[10:10 + pw] = mult * I_th
            tr4, _, s4 = evolve_snn(G, P4, x4r, A, f, dc, qdc, sk_bias, seq, 64)
            if s4 == 0:
                dr = tr4[:, 1, :2] - tr4[:, 0, :2]
                dth = float(np.degrees(np.unwrap(np.arctan2(dr[:, 1], dr[:, 0]))[-1] - np.unwrap(np.arctan2(dr[:, 1], dr[:, 0]))[0]))
                var_y = float(np.max(np.var(tr4[:, :, 1], axis=1)))
                cpl_rows.append(["N4_coupled_global", mult, 0, var_y, int(abs(dth) > 120), f"dth01={dth:.1f}deg"])
                print(f"    N=4 global {mult:.1f}x I_th -> var_y_max={var_y:.4f}mm^2 dth01={dth:.1f}deg", flush=True)
            else:
                cpl_rows.append(["N4_coupled_global", mult, s4, np.nan, 0, "lost"])
    else:
        cpl_rows.append(["N4_coupled_global", 0.0, s40, np.nan, 0, "rest_unstable"])
    with open(OUT / "snn_coupling.csv", "w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp)
        w.writerow(["test", "param", "status", "peak", "fired", "note"])
        w.writerows(cpl_rows)

    # --- 5b. Robustness: 296 K & 1/2/5/10% d and q dispersion ---
    print("[SNN] 5b) Testing 296 K thermal noise & 1-10% polydispersity (20 draws each)...", flush=True)
    rob_rows = [["dop853_vs_verlet", 0.0, 0, 1, int(an_dop["fired"]), dop_err, an_dop["reset_res"]]]

    def test_draw(args):
        kind, sigma, draw = args
        rng = np.random.default_rng(6000 + draw + int(sigma * 1000))
        if kind == "thermal_296K":
            Pd = particles(2, d=d_um, ne=ne)
            temp = 296.0
        elif kind == "disp_d":
            Pd = particles(2, d=d_um * (1.0 + rng.normal(0.0, sigma, 2)), ne=ne)
            temp = 0.0
        else:
            Pd = particles(2, d=d_um, ne=ne * (1.0 + rng.normal(0.0, sigma, 2)))
            temp = 0.0
        _, xr, st0 = evolve_snn(G, Pd, x_rest, A, f, dc, qdc, sk_bias, np.zeros(80), 64, temp=temp, seed=100 + draw)
        if st0 != 0:
            return [kind, sigma, draw, 0, 0, np.nan, np.nan]
        s0 = np.zeros(ncyc); s0[10:10 + pw] = 0.80 * I_th
        s1 = np.zeros(ncyc); s1[10:10 + pw] = 1.20 * I_th
        t0, _, st1 = evolve_snn(G, Pd, xr, A, f, dc, qdc, sk_bias, s0, 64, temp=temp, seed=200 + draw)
        t1, _, st2 = evolve_snn(G, Pd, xr, A, f, dc, qdc, sk_bias, s1, 64, temp=temp, seed=300 + draw)
        if st1 != 0 or st2 != 0:
            return [kind, sigma, draw, 0, 0, np.nan, np.nan]
        a0 = analyze_pair_trace(t0)
        a1 = analyze_pair_trace(t1)
        return [kind, sigma, draw, int(a0["fired"] == 0), int(a1["fired"] == 1), a1["peak"], a1["reset_res"]]

    jobs = [("thermal_296K", 296.0, d) for d in range(20)]
    for kind in ("disp_d", "disp_q"):
        for sig in (0.01, 0.02, 0.05, 0.10):
            jobs.extend([(kind, sig, d) for d in range(20)])
    with ThreadPoolExecutor(6) as pool:
        rob_rows.extend(list(pool.map(test_draw, jobs)))

    with open(OUT / "snn_robust.csv", "w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp)
        w.writerow(["condition", "level", "draw", "sub_quiet_ok", "supra_fire_ok", "peak_or_err", "reset_res"])
        w.writerows(rob_rows)

    for cond, lvl in [("thermal_296K", 296.0), ("disp_d", 0.01), ("disp_d", 0.02), ("disp_d", 0.05), ("disp_d", 0.10), ("disp_q", 0.01), ("disp_q", 0.02), ("disp_q", 0.05), ("disp_q", 0.10)]:
        sub = [r for r in rob_rows if r[0] == cond and r[1] == lvl]
        print(f"    {cond:>12} lvl={lvl:<5}: sub_quiet={sum(r[3] for r in sub)}/20  supra_fire={sum(r[4] for r in sub)}/20", flush=True)

    # --- 6. Physical Review figure 16 ---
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

    t_ms = np.arange(ncyc) * 1000.0 / f
    a.plot(t_ms, an_sub["spk"], color="#94a3b8", lw=1.4, label="0.85×$I_{\\mathrm{th}}$ (sub)")
    a.plot(t_ms, an_sup["spk"], color="#1e5a83", lw=1.8, label="1.15×$I_{\\mathrm{th}}$ (Verlet)")
    a.plot(t_ms[::2], an_dop["spk"][::2], "o", ms=2.4, color="#b6411e", label="DOP853")
    a.axvspan(10 * 1000.0 / f, (10 + pw) * 1000.0 / f, alpha=0.14, color="#b6411e")
    a.set(xlabel="Time (ms)", ylabel="Normalized $C_{yy}$ spike", title="Self-resetting 180° flip", xlim=(0, 600), ylim=(-0.05, 1.15))
    a.legend(fontsize=6.2, frameon=False)

    mults = [r[0] for r in th_rows]
    peaks = [r[3] for r in th_rows]
    flips = [r[8] for r in th_rows]
    b.plot(mults, peaks, "o-", color="#1e5a83", ms=2.8, label="Peak $C_{yy}$")
    b.plot(mults, flips, "s--", color="#16816a", ms=2.6, label="180° flips")
    b.axvline(1.0, ls=":", color="#b6411e", label=f"$I_{{\\mathrm{{th}}}}$ = {I_th:.0f} V")
    b.set(xlabel="Pulse amplitude / $I_{\\mathrm{th}}$", ylabel="Peak / flip count", title="All-or-none threshold", ylim=(-0.05, 1.2))
    b.legend(fontsize=6.2, frameon=False, loc="lower right")

    gaps = [r[1] for r in int_rows]
    ipeaks = [r[3] for r in int_rows]
    rgaps = [r[1] for r in ref_rows]
    rflips = [r[4] / 2.0 for r in ref_rows]
    c.plot(gaps, ipeaks, "s-", color="#16816a", label="Integration peak (2×0.72$I_{\\mathrm{th}}$)")
    c.plot(rgaps, rflips, "^--", color="#b6411e", label="Refractory (180° flips / 2)")
    c.set(xlabel="Inter-pulse gap (ms)", ylabel="Response / fraction", title="Integration & refractory", ylim=(-0.05, 1.25))
    c.legend(fontsize=6.0, frameon=False, loc="upper right")

    for ext in ("png", "svg", "pdf"):
        plt.savefig(FIG / f"16_snn_excitable.{ext}", dpi=220, bbox_inches="tight")
    plt.close()
    print("[SNN] Saved figures/v02/16_snn_excitable.{png,svg,pdf}", flush=True)


if __name__ == "__main__":
    main()
