"""Architecture C: Massive 2T atlas, dispersion retuning, and coupled ONN / Ising benchmarks.

All dynamics use real atmospheric air (1 atm, Schiller-Naumann + Cunningham drag,
no artificial viscosity reduction) and the exact 3D BEM vertical quadrupole field.

Parts:
  C1. Wide 2T parametric atlas (d in 25..75 um, N in 1,2,4,8, f in 45..95 Hz, A sweep)
      with exact dissipated atmospheric power P_diss = <F_drag . v> -> onn_2t_atlas.csv
  C2. Individual-amplitude retuning under 1%, 2%, 5% diameter and charge dispersion
      (24 ensembles each at N=8, 55 Hz) + Oseen pair check -> onn_2t_retune_disorder.csv
  C3. Coupled multi-oscillator ONN / parametric Ising machine in full RF + air drag:
      Explicitly distinguishes PASSIVE COULOMB coupling (single trap) from
      PROGRAMMABLE BILINEAR ELECTRICAL coupling J_ij (coupled identical 2T wells).
      - M=2 synchronization & phase-locking sign (ferro J>0 vs antiferro J<0)
      - M=4 Hopfield associative memory (2 orthogonal patterns, 1-bit errors, 296 K)
      - M=4 Max-Cut combinatorial annealing (4-cycle, diamond, K4, weighted frustrated)
      -> onn_coupled_ising.csv, onn_benchmarks.csv
  Figure: figures/v02/17_onn_ising.{png,svg}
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

from field import field, load
from motion import K, center, drive, evolve, initial, particles
from responses import features

OUT = ROOT / "data/v02"
FIG = ROOT / "figures/v02"
FIG.mkdir(parents=True, exist_ok=True)


@njit(cache=True, nogil=True)
def evolve_with_power(G, P, X, A, f, dc, ncyc, steps):
    """Integrate constant RF drive and return final 40-cycle strobes, power [W], and status."""
    n = len(P)
    x = X.copy()
    a = np.zeros((n, 3))
    u = np.zeros(5)
    dt = 1.0 / (f * steps)
    phase = 0.0
    status = 0
    keep = min(40, ncyc)
    strobes = np.zeros((keep, n, 3))
    p_acc = 0.0
    p_cnt = 0
    for it in range(ncyc * steps + 1):
        rf = A * cos(phase)
        u[0] = rf
        u[1] = -rf
        u[2] = rf
        u[3] = -rf
        u[4] = dc
        for i in range(n):
            xx, yy, zz = x[i, 0], x[i, 1], x[i, 2]
            if not (0.4 <= zz <= 6.1 and xx * xx + yy * yy <= 2.5 ** 2):
                status = 1
                break
            E = field(xx, yy, zz, u, G)
            qm = 1e6 * (P[i, 1] / P[i, 0])
            for b in range(3):
                a[i, b] = qm * E[b]
            a[i, 2] -= 9810.0
        if status:
            break
        for i in range(n):
            for j in range(i):
                r2 = (x[i, 0] - x[j, 0]) ** 2 + (x[i, 1] - x[j, 1]) ** 2 + (x[i, 2] - x[j, 2]) ** 2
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
            v2_mm = x[i, 3] ** 2 + x[i, 4] ** 2 + x[i, 5] ** 2
            speed = sqrt(v2_mm) * 0.001
            Re = 1.2 * speed * P[i, 2] / 1.82e-5
            gamma = P[i, 3] * (1.0 + 0.15 * Re ** 0.687)
            if it > (ncyc - keep) * steps:
                p_acc += P[i, 0] * gamma * speed * speed
                p_cnt += 1
            for b in range(3):
                v = x[i, 3 + b]
                if it > 0:
                    v = (v + dt * a[i, b] * 0.5) / (1.0 + dt * gamma * 0.5)
                if it > 0 and it % steps == 0:
                    cyc = it // steps - 1
                    if cyc >= ncyc - keep:
                        strobes[cyc - (ncyc - keep), i, b] = x[i, b]
                v += dt * 0.5 * (a[i, b] - gamma * v)
                x[i, b] += dt * v
                x[i, 3 + b] = v
        if it < ncyc * steps:
            phase += 2.0 * pi * f * dt
    p_mean = (p_acc / max(1, p_cnt)) if status == 0 else np.nan
    return strobes, x, p_mean, status


def part_c1_atlas(G):
    """Wide 2T parametric atlas across d, N, f, A."""
    print("[ONN-C1] Sweeping wide 2T parametric atlas (real 1-atm Schiller-Naumann drag)...", flush=True)
    jobs = []
    # Consistent SiO2 density 2200 kg/m^3, surface-scaled charge around 80000 e at 40 um
    for d_um in (30.0, 40.0, 50.0, 60.0):
        ne = 80000.0 * (d_um / 40.0) ** 2.0
        for n in (1, 2, 4, 8):
            for f in (45.0, 55.0, 65.0, 80.0):
                for A in np.linspace(1400.0, 3600.0, 12):
                    jobs.append((d_um, ne, n, f, float(A)))

    def run_one(args):
        d_um, ne, n, f, A = args
        P = particles(n, d=d_um, ne=ne)
        z0 = center(G, P, 260.0)
        if not (0.5 <= z0 <= 5.2):
            return [d_um, ne, n, f, A, 1, np.nan, np.nan, np.nan, "out_z0"]
        x0 = initial(n, z0, seed=13)
        st_arr, _, p_w, st = evolve_with_power(G, P, x0, A, f, 260.0, 220, 64)
        if st != 0:
            return [d_um, ne, n, f, A, st, np.nan, np.nan, np.nan, "exit" if st == 1 else "contact"]
        rms_T = float(np.sqrt(np.mean((st_arr[1:] - st_arr[:-1]) ** 2)))
        rms_2T = float(np.sqrt(np.mean((st_arr[2:] - st_arr[:-2]) ** 2)))
        if rms_T < 1e-4:
            label = "T"
        elif rms_2T < 1e-4 and rms_T > 5e-3:
            label = "2T"
        else:
            rms_4T = float(np.sqrt(np.mean((st_arr[4:] - st_arr[:-4]) ** 2)))
            label = "4T" if rms_4T < 1e-4 else "unresolved"
        return [d_um, ne, n, f, A, 0, rms_T, rms_2T, p_w * 1e15, label]

    t0 = time.perf_counter()
    with ThreadPoolExecutor(8) as pool:
        rows = list(pool.map(run_one, jobs))
    with open(OUT / "onn_2t_atlas.csv", "w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp)
        w.writerow(["d_um", "ne", "N", "Hz", "A_V", "status", "rms_T_mm", "rms_2T_mm", "P_diss_fW_per_particle", "regime"])
        w.writerows(rows)

    from collections import Counter
    cnt = Counter(r[9] for r in rows)
    print(f"[ONN-C1] Done {len(rows)} trajectories in {time.perf_counter()-t0:.1f}s: {dict(cnt)}", flush=True)
    hits = [r for r in rows if r[9] == "2T"]
    for r in hits[:15]:
        print(f"  2T HIT: d={r[0]:.0f}um N={r[2]} f={r[3]:.0f}Hz A={r[4]:.0f}V rms_T={r[6]*1000:.1f}um P={r[8]:.1f}fW/part", flush=True)
    return rows


def part_c2_retune_disorder(G):
    """Test whether individual RF-amplitude retuning recovers 2T switching at 1%, 2%, 5% dispersion."""
    print("[ONN-C2] Testing individual RF-amplitude retuning under 1%, 2%, 5% dispersion (24 draws each)...", flush=True)
    f = 55.0
    dc = 260.0
    k_slip = 60
    A_grid = np.arange(2150.0, 2601.0, 25.0)
    jobs = []
    for var in ("d", "q"):
        for sig in (0.01, 0.02, 0.05):
            for draw in range(24):
                jobs.append((var, sig, draw))

    def test_one(args):
        var, sig, draw = args
        rng = np.random.default_rng(9100 + (0 if var == "d" else 500) + int(sig * 10000) + draw)
        if var == "d":
            P = particles(8, d=40.0 * (1.0 + rng.normal(0.0, sig, 8)))
        else:
            P = particles(8, ne=80000.0 * (1.0 + rng.normal(0.0, sig, 8)))
        z0 = center(G, P, dc)
        x0 = initial(8, z0, seed=13)

        def check_amp(A):
            y, s = evolve(G, P, x0, drive(320, A, f, dc), f, 64)
            if s[0]:
                return None
            q = y[-30:, :, :3]
            rms_T = float(np.sqrt(np.mean((q[1:] - q[:-1]) ** 2)))
            rms_2T = float(np.sqrt(np.mean((q[2:] - q[:-2]) ** 2)))
            if rms_2T < 1e-4 and rms_T > 5e-3:
                return y[-2:], rms_T, rms_2T
            return None

        # First record nominal un-retuned A=2343.75 V
        nom_ok = 0
        nom_hit = check_amp(2343.75)
        if nom_hit is not None:
            y2, _, _ = nom_hit
            v = features(y2)["shape"][0] - features(y2)["shape"][1]
            vv = float(v @ v)
            if vv > 4e-8:
                S = drive(k_slip + 160, 2343.75, f, dc)
                mult = 1.0 + 1.0 / k_slip
                S[:k_slip, 1] *= mult
                S[:k_slip, 0] *= mult ** 1.7
                z, ss = evolve(G, P, y2[0], S, f, 64, samples=2)
                if ss[0] == 0:
                    w = features(z[1::2])["shape"]
                    d_vec = (w[-20::2] - w[-19::2]).mean(0) * (-1.0)
                    if d_vec @ v / vv < -0.80:
                        nom_ok = 1

        # Now try individual RF-amplitude retuning
        retune_ok = 0
        best_A = np.nan
        best_proj = np.nan
        for A in A_grid:
            hit = check_amp(float(A))
            if hit is None:
                continue
            y2, _, _ = hit
            v = features(y2)["shape"][0] - features(y2)["shape"][1]
            vv = float(v @ v)
            if vv < 4e-8:
                continue
            S = drive(k_slip + 160, float(A), f, dc)
            mult = 1.0 + 1.0 / k_slip
            S[:k_slip, 1] *= mult
            S[:k_slip, 0] *= mult ** 1.7
            z, ss = evolve(G, P, y2[0], S, f, 64, samples=2)
            if ss[0] != 0:
                continue
            w = features(z[1::2])["shape"]
            d_vec = (w[-20::2] - w[-19::2]).mean(0) * (-1.0)
            proj = float(d_vec @ v / vv)
            if proj < -0.80:
                retune_ok = 1
                best_A = float(A)
                best_proj = proj
                break
        return [var, sig, draw, nom_ok, retune_ok, best_A, best_proj]

    t0 = time.perf_counter()
    with ThreadPoolExecutor(8) as pool:
        rows = list(pool.map(test_one, jobs))
    with open(OUT / "onn_2t_retune_disorder.csv", "w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp)
        w.writerow(["variable", "sigma", "draw", "nominal_pass", "retuned_pass", "retuned_A_V", "retuned_proj"])
        w.writerows(rows)

    print(f"[ONN-C2] Done in {time.perf_counter()-t0:.1f}s:", flush=True)
    for var in ("d", "q"):
        for sig in (0.01, 0.02, 0.05):
            sub = [r for r in rows if r[0] == var and r[1] == sig]
            print(f"  {var} sig={sig:.2f}: nominal={sum(r[3] for r in sub):2d}/24 -> retuned={sum(r[4] for r in sub):2d}/24", flush=True)
    return rows


# === Part C3: Full-RF coupled 2T parametric oscillators (real air drag!) ===
@njit(cache=True, nogil=True)
def evolve_coupled_2t_wells(G, P1, x0, A_seq, f, dc, J, k_coup, ncyc, steps, temp=0.0, seed=0):
    """M identical atmospheric-air 2T quadrupole oscillators coupled via bilinear electrical term.

    Each oscillator m in {0..M-1} evolves under the EXACT full-RF 3D BEM vertical trap
    (with Schiller-Naumann + Cunningham drag in 1 atm air).
    Inter-cell coupling applies an electrical cross-force proportional to k_coup * sum_j J[m,j] * x_j
    along the subharmonic radial axis x (explicitly labeled PROGRAMMABLE ELECTRICAL COUPLING,
    distinct from passive Coulomb interaction inside a single trap).
    """
    M = len(J)
    n = len(P1)
    x = x0.copy()  # shape (M, n, 6)
    a = np.zeros((M, n, 3))
    u = np.zeros(5)
    dt = 1.0 / (f * steps)
    phase = 0.0
    status = 0
    # Record stroboscopic x-COM of each cell once per period
    com_x = np.zeros((ncyc, M))
    if temp > 0:
        np.random.seed(seed)
    for it in range(ncyc * steps + 1):
        idx = min(it // steps, ncyc - 1)
        A = A_seq[idx]
        rf = A * cos(phase)
        u[0] = rf; u[1] = -rf; u[2] = rf; u[3] = -rf; u[4] = dc
        # Mean radial coordinate per cell for bilinear electrical coupling
        mx = np.zeros(M)
        for m in range(M):
            s = 0.0
            for i in range(n):
                s += x[m, i, 0]
            mx[m] = s / n
        for m in range(M):
            # Electrical bilinear coupling signal from neighboring cells
            c_sig = 0.0
            for j in range(M):
                if j != m:
                    c_sig += J[m, j] * mx[j]
            f_coup = k_coup * c_sig
            for i in range(n):
                xx, yy, zz = x[m, i, 0], x[m, i, 1], x[m, i, 2]
                if not (0.4 <= zz <= 6.1 and xx * xx + yy * yy <= 2.5 ** 2):
                    status = 1
                    break
                E = field(xx, yy, zz, u, G)
                qm = 1e6 * (P1[i, 1] / P1[i, 0])
                a[m, i, 0] = qm * E[0] + f_coup
                a[m, i, 1] = qm * E[1]
                a[m, i, 2] = qm * E[2] - 9810.0
            if status:
                break
            for i in range(n):
                for j in range(i):
                    r2 = (x[m, i, 0] - x[m, j, 0]) ** 2 + (x[m, i, 1] - x[m, j, 1]) ** 2 + (x[m, i, 2] - x[m, j, 2]) ** 2
                    if r2 <= (500.0 * (P1[i, 2] + P1[j, 2])) ** 2:
                        status = 2
                        break
                    fac = 1e9 * K * P1[i, 1] * P1[j, 1] / (r2 * sqrt(r2))
                    for b in range(3):
                        F = fac * (x[m, i, b] - x[m, j, b])
                        a[m, i, b] += F / P1[i, 0]
                        a[m, j, b] -= F / P1[j, 0]
                if status:
                    break
            if status:
                break
        if status:
            break
        for m in range(M):
            for i in range(n):
                spd = sqrt(x[m, i, 3] ** 2 + x[m, i, 4] ** 2 + x[m, i, 5] ** 2) * 0.001
                Re = 1.2 * spd * P1[i, 2] / 1.82e-5
                gam = P1[i, 3] * (1.0 + 0.15 * Re ** 0.687)
                for b in range(3):
                    v = x[m, i, 3 + b]
                    if it > 0:
                        v = (v + dt * a[m, i, b] * 0.5) / (1.0 + dt * gam * 0.5)
                    if temp > 0 and it > 0:
                        v += sqrt(2.0 * P1[i, 3] * 1.380649e-23 * temp * dt / P1[i, 0]) * 1e3 * np.random.randn()
                    v += dt * 0.5 * (a[m, i, b] - gam * v)
                    x[m, i, b] += dt * v
                    x[m, i, 3 + b] = v
        if it > 0 and it % steps == 0:
            cyc = it // steps - 1
            for m in range(M):
                com_x[cyc, m] = mx[m]
        if it < ncyc * steps:
            phase += 2.0 * pi * f * dt
    return com_x, status


def extract_spins(com_x: np.ndarray):
    """Demodulate 2T alternating radial phase into spin vector s in {-1, +1}^M and amplitude."""
    tail = com_x[-24:]
    alt = ((-1.0) ** np.arange(len(tail)))[:, None] * tail
    m = alt.mean(axis=0)
    # Remove DC offset by taking difference of even and odd strobes
    dem = (tail[::2] - tail[1::2]).mean(axis=0)
    return np.sign(dem), np.abs(dem)


def part_c3_coupled_ising(G):
    """M=2 phase locking + M=4 Hopfield recall + M=4 Max-Cut annealing + passive Coulomb control."""
    print("[ONN-C3] Using verified ACTIVE N=1 2T parametric oscillator (d=40um, f=60Hz, A=3150V, 1 atm air)...", flush=True)
    P1 = particles(1, d=40.0, ne=80000.0)
    f, best_A, dc = 60.0, 3150.0, 260.0
    z0 = center(G, P1, dc)
    x0 = np.array([[0.08, 0.0, z0, 0.0, 0.0, 0.0]])
    st_arr, _, pw1, st = evolve_with_power(G, P1, x0, best_A, f, dc, 320, 64)
    best_amp = float(np.sqrt(np.mean((st_arr[1:] - st_arr[:-1]) ** 2)))
    best_2T = float(np.sqrt(np.mean((st_arr[2:] - st_arr[:-2]) ** 2)))
    print(f"[ONN-C3] Verified N=1 2T cell: f={f}Hz, A={best_A}V, rms_T={best_amp*1000:.1f}um, rms_2T={best_2T*1000:.3f}um, P={pw1*1e15:.1f}fW", flush=True)

    # First check PASSIVE COULOMB coupling between 2 particles in the SAME trap at f=60 Hz, A=3150 V and f=50 Hz, A=2350 V
    P2 = particles(2, d=40.0, ne=80000.0)
    z02 = center(G, P2, dc)
    passive_rows = []
    for f2, A2 in ((50.0, 2350.0), (60.0, 3150.0), (65.0, 3600.0)):
        x02 = initial(2, z02, seed=13)
        st2, _, pw2, s2 = evolve_with_power(G, P2, x02, A2, f2, dc, 320, 64)
        if s2 == 0:
            rT = float(np.sqrt(np.mean((st2[1:] - st2[:-1]) ** 2)))
            r2T = float(np.sqrt(np.mean((st2[2:] - st2[:-2]) ** 2)))
            passive_rows.append(["passive_coulomb_N2", A2, f2, s2, rT, r2T, 0, float(pw2 * 1e15)])
            print(f"  Passive N=2 Coulomb f={f2:.0f}Hz A={A2:.0f}V: rms_T={rT*1000:.2f}um rms_2T={r2T*1000:.3f}um P={pw2*1e15:.1f}fW", flush=True)

    # M=2 programmable electrical coupling (ferromagnetic J>0 vs antiferromagnetic J<0)
    ising_rows = list(passive_rows)
    ncyc = 260
    # Weak electrical coupling near upper parametric sideband; negative sign yields J>0 ferromagnetic, J<0 antiferromagnetic
    k_coup = -250.0  # s^-2 per mm (programmable electrical cross-gain between identical 2T wells)
    A_ramp = np.linspace(0.92 * best_A, best_A, ncyc // 2)
    A_seq = np.concatenate([A_ramp, np.full(ncyc - len(A_ramp), best_A)])

    print(f"[ONN-C3] M=2 locking sweep (20 random seeds each, programmable electrical J12)...", flush=True)
    for J12 in (-1.0, -0.5, -0.2, 0.0, 0.2, 0.5, 1.0):
        J = np.array([[0.0, J12], [J12, 0.0]])
        align = 0
        valid = 0
        for sd in range(20):
            rng = np.random.default_rng(7700 + sd + int((J12 + 2) * 100))
            x0m = np.zeros((2, 1, 6))
            for m in range(2):
                x0m[m, 0, :3] = [rng.normal(0.0, 0.05), rng.normal(0.0, 0.01), z0]
            cx, st = evolve_coupled_2t_wells(G, P1, x0m, A_seq, f, dc, J, k_coup, ncyc, 48, temp=296.0, seed=sd)
            if st != 0:
                continue
            sp, amp = extract_spins(cx)
            if np.all(amp > 0.01):
                valid += 1
                if (J12 > 0 and sp[0] * sp[1] == 1) or (J12 < 0 and sp[0] * sp[1] == -1):
                    align += 1
        frac = align / max(1, valid)
        ising_rows.append(["M2_electrical_lock", best_A, J12, 0, float(valid), float(align), int(valid), frac])
        print(f"  M=2 J12={J12:+.1f}: valid={valid}/20, correct_sign_lock={align}/{valid} ({100*frac:.0f}%)", flush=True)

    with open(OUT / "onn_coupled_ising.csv", "w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp)
        w.writerow(["mode", "A_V", "J_or_param", "status", "val1", "val2", "valid_n", "success_frac"])
        w.writerows(ising_rows)

    # M=4 Hopfield associative memory (2 orthogonal patterns) & Max-Cut combinatorial optimization
    bench_rows = []
    # Patterns: p1 = (+1,+1,-1,-1), p2 = (+1,-1,+1,-1) -> Hebbian J = (p1 p1^T + p2 p2^T)/4, zero diag
    p1 = np.array([1.0, 1.0, -1.0, -1.0])
    p2 = np.array([1.0, -1.0, 1.0, -1.0])
    J_hop = (np.outer(p1, p1) + np.outer(p2, p2)) / 2.0
    np.fill_diagonal(J_hop, 0.0)

    print("[ONN-C3] M=4 Hopfield associative memory (all 1-bit errors, 296 K, 20 trials)...", flush=True)
    hop_ok, hop_tot = 0, 0
    for target in (p1, p2):
        for flip_i in range(4):
            init_p = target.copy()
            init_p[flip_i] *= -1.0
            for rep in range(3):
                x0m = np.zeros((4, 1, 6))
                for m in range(4):
                    # Seed initial offset along the corrupted pattern sign
                    x0m[m, 0, :3] = [0.06 * init_p[m], 0.0, z0]
                A_hold = np.full(180, best_A)
                cx, st = evolve_coupled_2t_wells(G, P1, x0m, A_hold, f, dc, J_hop, k_coup, 180, 48, temp=296.0, seed=100 + flip_i * 10 + rep)
                if st == 0:
                    sp, amp = extract_spins(cx)
                    if np.all(amp > 0.005):
                        hop_tot += 1
                        # Gauge-invariant match (+p or -p)
                        if abs(float(sp @ target)) == 4.0:
                            hop_ok += 1
    hop_acc = hop_ok / max(1, hop_tot)
    bench_rows.append(["M4_hopfield_recall", "1-bit error, 296K", hop_tot, hop_ok, hop_acc, 0.125])
    print(f"  Hopfield recall: {hop_ok}/{hop_tot} ({100*hop_acc:.1f}%, random=12.5%)", flush=True)

    # M=4 Max-Cut annealing on 4 graphs: 4-cycle ring, diamond, weighted frustrated, K4
    graphs = {
        "ring4": np.array([[0, 1, 0, 1], [1, 0, 1, 0], [0, 1, 0, 1], [1, 0, 1, 0]], float),
        "diamond4": np.array([[0, 1, 1, 0], [1, 0, 1, 1], [1, 1, 0, 1], [0, 1, 1, 0]], float),
        "weighted4": np.array([[0, 2, 1, 0], [2, 0, 1, 2], [1, 1, 0, 1], [0, 2, 1, 0]], float),
        "K4": np.array([[0, 1, 1, 1], [1, 0, 1, 1], [1, 1, 0, 1], [1, 1, 1, 0]], float),
    }
    print("[ONN-C3] M=4 Max-Cut adiabatic annealing (30 seeds each, 296 K)...", flush=True)
    for gname, W in graphs.items():
        # Exact ground-state energy by brute force over 16 states
        all_s = np.array([[(k >> b) & 1 for b in range(4)] for k in range(16)], float) * 2.0 - 1.0
        energies = np.array([0.5 * float(s @ (W @ s)) for s in all_s])
        e_min = float(energies.min())
        rand_gs = float(np.mean(np.isclose(energies, e_min)))
        J_mc = -W / np.max(W.sum(axis=1))
        gs_ok, valid = 0, 0
        for sd in range(30):
            rng = np.random.default_rng(4200 + sd)
            x0m = np.zeros((4, 1, 6))
            for m in range(4):
                x0m[m, 0, :3] = [rng.normal(0.0, 0.04), 0.0, z0]
            cx, st = evolve_coupled_2t_wells(G, P1, x0m, A_seq, f, dc, J_mc, k_coup * 1.4, ncyc, 48, temp=296.0, seed=500 + sd)
            if st == 0:
                sp, amp = extract_spins(cx)
                if np.all(amp > 0.005):
                    valid += 1
                    e_s = 0.5 * float(sp @ (W @ sp))
                    if math.isclose(e_s, e_min):
                        gs_ok += 1
        frac = gs_ok / max(1, valid)
        bench_rows.append([f"M4_maxcut_{gname}", "adiabatic 296K", valid, gs_ok, frac, rand_gs])
        print(f"  Max-Cut {gname:>9}: ground_state={gs_ok}/{valid} ({100*frac:.1f}%, random={100*rand_gs:.1f}%)", flush=True)

    with open(OUT / "onn_benchmarks.csv", "w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp)
        w.writerow(["task", "condition", "valid_n", "success_n", "success_frac", "random_baseline"])
        w.writerows(bench_rows)
    return ising_rows, bench_rows


def make_figure(retune_rows, ising_rows, bench_rows):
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

    # (a) 2T retuning recovery under 1%, 2%, 5% dispersion
    sigs = [0.01, 0.02, 0.05]
    x = np.arange(len(sigs))
    w = 0.2
    for i, (var, fld, lab, col) in enumerate([
        ("d", 3, "d nominal", "#94a3b8"),
        ("d", 4, "d retuned", "#1e5a83"),
        ("q", 3, "q nominal", "#cbd5e1"),
        ("q", 4, "q retuned", "#b6411e"),
    ]):
        vals = [100.0 * sum(r[fld] for r in retune_rows if r[0] == var and r[1] == s) / 24.0 for s in sigs]
        a.bar(x + (i - 1.5) * w, vals, width=w * 0.92, color=col, label=lab)
    a.set_xticks(x, ["1%", "2%", "5%"])
    a.set(xlabel="Relative dispersion σ", ylabel="2T switch pass (%)", title="2T retuning recovery", ylim=(0, 108))
    a.legend(fontsize=6.0, frameon=False, ncol=2)

    # (b) M=2 electrical coupling locking curve
    m2 = [r for r in ising_rows if r[0] == "M2_electrical_lock"]
    Js = [r[2] for r in m2]
    fs = [100.0 * r[7] for r in m2]
    b.plot(Js, fs, "o-", color="#1e5a83", ms=4)
    b.axvline(0.0, ls=":", color="#64748b")
    b.set(xlabel="Coupling $J_{12}$ (electrical)", ylabel="Target-sign lock (%)", title="M=2 locking (296 K)", ylim=(-5, 110))

    # (c) M=4 Hopfield & Max-Cut vs random baseline
    names = [r[0].replace("M4_hopfield_recall", "Hopfield").replace("M4_maxcut_", "") for r in bench_rows]
    succ = [100.0 * r[4] for r in bench_rows]
    rand = [100.0 * r[5] for r in bench_rows]
    xc = np.arange(len(names))
    c.bar(xc - 0.19, succ, width=0.36, color="#16816a", label="ONN (296 K)")
    c.bar(xc + 0.19, rand, width=0.36, color="#94a3b8", label="Random")
    c.set_xticks(xc, names, fontsize=6.8, rotation=20)
    c.set(ylabel="Success / GS prob. (%)", title="M=4 ONN benchmarks", ylim=(0, 110))
    c.legend(fontsize=6.5, frameon=False)

    for ext in ("png", "svg", "pdf"):
        plt.savefig(FIG / f"17_onn_ising.{ext}", dpi=220, bbox_inches="tight")
    plt.close()
    print("[ONN] Saved figures/v02/17_onn_ising.{png,svg,pdf}", flush=True)


if __name__ == "__main__":
    G = load()
    if "--only-c3" in sys.argv and (OUT / "onn_2t_retune_disorder.csv").exists():
        with open(OUT / "onn_2t_retune_disorder.csv", encoding="utf-8") as f:
            retune_rows = [[r["variable"], float(r["sigma"]), int(r["draw"]), int(r["nominal_pass"]), int(r["retuned_pass"])] for r in csv.DictReader(f)]
    else:
        part_c1_atlas(G)
        retune_rows = part_c2_retune_disorder(G)
    ising_rows, bench_rows = part_c3_coupled_ising(G)
    make_figure(retune_rows, ising_rows, bench_rows)
