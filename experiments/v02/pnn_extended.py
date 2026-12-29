"""Extended Trainable PNN (Architecture B) with 4 localized diagonal auxiliary electrodes.

Builds an exact 9-conductor Laplace basis via single-layer BEM collocation:
  0..3: main RF/DC rods at (+a,0), (0,+a), (-a,0), (0,-a), a=3.45 mm, r=0.35 mm, z in [-3,13] mm
  4:    end cap at (0,0), r=1.4 mm, z in [-3,0] mm
  5..8: auxiliary DC control electrodes at (+-2.65, +-2.65) mm, r=0.35 mm, z in [0.2, 3.4] mm
        (safely outside the r<=2.5 mm particle region and clear of the main rods).

Evaluates:
  1. Interaction-Hessian control Jacobian singular values (5-ch vs 9-ch) -> pnn_jacobian_9ch.csv
  2. Matched-budget (45 validation evals) strict ablation on N=4 (and N=8 check):
       fixed vs gain_only vs field_only (input gains LOCKED!) vs tuned (joint)
     across 5 independent seeds, 2 readouts (physical 9-D shape+CoM and full 3N coords),
     and camera noise sigma = 0, 0.5, 1.0, 2.0 um -> pnn_extended.csv
  3. Physical Review summary figure -> figures/v02/15_pnn_extended.{png,svg}
"""
from __future__ import annotations

import csv
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from math import cos, pi, sin, sqrt
from pathlib import Path

import numpy as np
from numba import njit, prange
from scipy.linalg import solve
from scipy.ndimage import spline_filter
from scipy.spatial.distance import cdist
from scipy.stats import qmc

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src/v02"), str(ROOT / "experiments/v02")]

from field import field as spline_field5
from motion import K, e, initial, particles
from memory import predict
from train import generate
from sklearn.neural_network import MLPClassifier, MLPRegressor

OUT = ROOT / "data/v02"
TMP = ROOT / "runs/pnn_ext"
FIG = ROOT / "figures/v02"
TMP.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)


def panels9(n: int = 8, n_aux: int = 6):
    """Exact 9-electrode panel discretization (5 main + 4 diagonal auxiliary)."""
    pts, sizes, labels = [], [], []

    def ring(x, y, r, z, width, count, label):
        a = np.arange(count) * 2.0 * pi / count
        pts.extend(np.stack([x + r * np.cos(a), y + r * np.sin(a), np.full_like(a, z)], 1))
        sizes.extend([[width, r * 2.0 * pi / count]] * count)
        labels.extend([label] * count)

    def cylinder(x, y, R, z, L, m, k, label):
        for h in range(k):
            ring(x, y, R, z + (h + 0.5) * L / k, L / k, m, label)
        nr = max(1, round(m / 6))
        for i in range(nr):
            for t in (z, z + L):
                ring(x, y, R * (i + 0.5) / nr, t, R / nr, 4 * max(1, round((i + 0.5) * pi / 2)), label)

    for i, (x, y) in enumerate(((3.45, 0.0), (0.0, 3.45), (-3.45, 0.0), (0.0, -3.45))):
        cylinder(x, y, 0.35, -3.0, 16.0, n, round(16.0 * n / 3.0), i)
    cylinder(0.0, 0.0, 1.4, -3.0, 3.0, n * 4, round(3.0 * n / 2.2), 4)

    # 4 localized diagonal auxiliary DC electrodes (clear of r<=2.5 and rods at 3.45)
    d = 2.65
    for i, (x, y) in enumerate(((d, d), (-d, d), (-d, -d), (d, -d))):
        cylinder(x, y, 0.35, 0.2, 3.2, n_aux, round(3.2 * n_aux / 0.9), 5 + i)

    return np.array(pts), np.array(sizes), np.eye(9)[labels]


@njit(parallel=True, cache=True)
def potential9(x, p, q):
    val = np.empty((len(x), 9))
    for i in prange(len(x)):
        s = np.zeros(9)
        for j in range(len(p)):
            rr = 0.0
            for k in range(3):
                rr += (p[j, k] - x[i, k]) ** 2
            h = 1.0 / sqrt(rr)
            for l in range(9):
                s[l] += q[j, l] * h
        for l in range(9):
            val[i, l] = s[l]
    return val


def build_field9(step: float = 0.125):
    cache = TMP / "field9.npz"
    if cache.exists():
        d = np.load(cache)
        return d["C"], float(d["o"]), float(d["h"])
    t0 = time.perf_counter()
    p, s, b = panels9(n=8, n_aux=6)
    u, v = s.T
    M = cdist(p, p)
    np.fill_diagonal(M, 1.0 / (2.0 * np.arcsinh(v / u) / v + 2.0 * np.arcsinh(u / v) / u))
    np.reciprocal(M, out=M)
    q = solve(M, b, assume_a="sym", check_finite=False)
    print(f"[PNN9] BEM solved: {len(p)} panels, 9 conductors in {time.perf_counter()-t0:.1f}s", flush=True)
    xy = np.arange(-round(2.65 / step), round(2.65 / step) + 1) * step
    z = np.arange(0.025, 6.51, step)
    pts = np.stack(np.meshgrid(xy, xy, z, indexing="ij"), -1)
    V = potential9(pts.reshape(-1, 3), p, q).reshape(*pts.shape[:3], 9)
    C = np.stack([spline_filter(V[..., i]) for i in range(9)], axis=-1)
    np.savez(cache, C=C, o=float(xy[0]), h=float(step), p=p, q=q)
    return C, float(xy[0]), float(step)


@njit(cache=True)
def field9(x, y, z, U, G):
    C, o, h = G
    w = np.empty((3, 4))
    d = np.empty((3, 4))
    ids = np.empty(3, np.int64)
    for k, t in enumerate(((x - o) / h, (y - o) / h, (z - 0.025) / h)):
        j = int(t)
        ids[k] = j - 1
        s = t - j
        r = 1.0 - s
        w[k, 0] = r ** 3 / 6.0
        w[k, 1] = (4.0 - 6.0 * s * s + 3.0 * s ** 3) / 6.0
        w[k, 2] = (4.0 - 6.0 * r * r + 3.0 * r ** 3) / 6.0
        w[k, 3] = s ** 3 / 6.0
        d[k, 0] = -r * r / 2.0
        d[k, 1] = -2.0 * s + 1.5 * s * s
        d[k, 2] = 2.0 * r - 1.5 * r * r
        d[k, 3] = s * s / 2.0
    a = b = c = 0.0
    for i in range(4):
        for j in range(4):
            v = dz = 0.0
            for k in range(4):
                s = 0.0
                for l in range(9):
                    s += C[ids[0] + i, ids[1] + j, ids[2] + k, l] * U[l]
                v += w[2, k] * s
                dz += d[2, k] * s
            a -= d[0, i] * w[1, j] * v
            b -= w[0, i] * d[1, j] * v
            c -= w[0, i] * w[1, j] * dz
    return a / h, b / h, c / h


def center9(G, P, dc=260.0):
    z = np.linspace(0.45, 5.2, 240)
    U = np.zeros(9)
    U[4] = dc
    E = np.array([field9(0.0, 0.0, v, U, G)[2] for v in z])
    return float(np.interp(9.81 / (P[:, 1] / P[:, 0]).mean() / 1000.0, E[::-1], z[::-1]))


@njit(cache=True, nogil=True)
def evolve9(G, P, X, A, f, dc, qdc, dx, dy, aux4, ncyc, steps):
    """Fast 9-electrode constant-drive evolution; returns final (N,6) and status."""
    n = len(P)
    x = X.copy()
    a = np.zeros((n, 3))
    u = np.zeros(9)
    dt = 1.0 / (f * steps)
    phase = 0.0
    status = 0
    for it in range(ncyc * steps + 1):
        rf = A * cos(phase)
        u[0] = rf + qdc + dx
        u[1] = -rf - qdc + dy
        u[2] = rf + qdc - dx
        u[3] = -rf - qdc - dy
        u[4] = dc
        for l in range(4):
            u[5 + l] = aux4[l]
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
            r2v = 0.0
            for b in range(3):
                r2v += x[i, b + 3] ** 2
            speed = sqrt(r2v) * 0.001
            Re = 1.2 * speed * P[i, 2] / 1.82e-5
            gamma = P[i, 3] * (1.0 + 0.15 * Re ** 0.687)
            for b in range(3):
                v = x[i, 3 + b]
                if it > 0:
                    v = (v + dt * a[i, b] * 0.5) / (1.0 + dt * gamma * 0.5)
                if it == ncyc * steps:
                    x[i, b + 3] = v
                    continue
                v += dt * 0.5 * (a[i, b] - gamma * v)
                x[i, b] += dt * v
                x[i, b + 3] = v
        if it < ncyc * steps:
            phase += 2.0 * pi * f * dt
    return x, status


@njit(cache=True, nogil=True)
def eval_batch9(G, P, x0, A, f, dc, qdc, bx, by, aux_skew, aux_dip, aux_oct, gx, gy, inputs, ncyc, steps):
    """Evaluate all M (u,v) examples from prepared state x0. Returns (M, 3N) and ok flag."""
    M = len(inputs)
    n = len(P)
    out_arr = np.empty((M, 3 * n))
    aux4 = np.empty(4)
    # Input encoding: u -> main x-dipole + diagonal skew torque; v -> end cap + diagonal dipole
    for m in range(M):
        uu = inputs[m, 0]
        vv = inputs[m, 1]
        dx = bx + gx * uu
        dy = by + 0.5 * gy * vv
        dcu = dc + gy * vv
        # Auxiliary 4 diagonal DC electrodes: static tuning + input-coupled modulation
        aux4[0] = aux_skew + aux_dip + aux_oct + 0.5 * gx * uu
        aux4[1] = -aux_skew + aux_dip - aux_oct - 0.5 * gx * uu
        aux4[2] = aux_skew - aux_dip + aux_oct + 0.5 * gy * vv
        aux4[3] = -aux_skew - aux_dip - aux_oct - 0.5 * gy * vv
        xf, st = evolve9(G, P, x0, A, f, dcu, qdc, dx, dy, aux4, ncyc, steps)
        if st != 0:
            out_arr[m, :] = np.nan
            continue
        for i in range(n):
            for b in range(3):
                out_arr[m, 3 * i + b] = xf[i, b]
    return out_arr, np.isfinite(out_arr).all()


def shape_features(X: np.ndarray, n: int) -> np.ndarray:
    """Physical low-dim readout: CoM (3) + central covariance eigenvalues/components (6) = 9 features."""
    pos = X.reshape(len(X), n, 3)
    com = pos.mean(axis=1)
    rel = pos - com[:, None, :]
    cov = np.stack([(rel[:, :, i] * rel[:, :, j]).mean(axis=1) for i, j in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))], axis=1)
    return np.hstack((com, cov))


def compute_jacobian_9ch(G):
    """Compare electrostatic curvature Jacobian singular values: 5 main vs 9 electrodes."""
    rows = []
    h = 0.015
    for n in (2, 4, 8):
        P = particles(n)
        x0 = initial(n, center9(G, P, 260.0))
        aux0 = np.zeros(4)
        xf, st = evolve9(G, P, x0, 2500.0, 80.0, 260.0, 0.0, 0.0, 0.0, aux0, 180, 48)
        assert st == 0
        pos = xf[:, :3]
        J = []
        for ch in range(9):
            U = np.zeros(9)
            U[ch] = 1.0
            col = []
            for i in range(n):
                p = pos[i]
                # dF/dx_j = Q * dE/dx_j (symmetric 6 independent Hessian components per particle)
                Q = P[i, 1]
                for a in range(3):
                    dp = np.zeros(3)
                    dp[a] = h
                    Ep = np.array(field9(*(p + dp), U, G))
                    Em = np.array(field9(*(p - dp), U, G))
                    dE = (Ep - Em) / (2.0 * h) * 1e3  # V/m^2
                    for b in range(a, 3):
                        col.append(Q * dE[b])
            J.append(col)
        J = np.array(J).T  # (6N, 9)
        for label, mat in [("5ch", J[:, :5]), ("9ch", J)]:
            sv = np.linalg.svd(mat, compute_uv=False)
            rank = int(np.sum(sv > sv[0] * 1e-6))
            cond = float(sv[0] / sv[rank - 1]) if rank > 0 else np.inf
            pad = list(sv) + [0.0] * (9 - len(sv))
            rows.append([n, label, rank, f"{cond:.3e}", *[f"{v:.6e}" for v in pad]])
            print(f"[PNN9] Jacobian N={n} {label}: rank={rank} cond={cond:.2e} s1={sv[0]*1e9:.3f} s_last={sv[min(len(sv)-1, rank-1)]*1e9:.3f} nN/m/V", flush=True)
    with open(OUT / "pnn_jacobian_9ch.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["N", "channels", "rank", "cond", *[f"s{i}" for i in range(1, 10)]])
        w.writerows(rows)


def camera_features(coords, n, readout, noise_um, seed):
    """Add localization noise in mm before calculating covariance in mm^2."""
    measured = coords + np.random.default_rng(seed).normal(size=coords.shape) * (noise_um * 1e-3)
    return shape_features(measured, n) if readout == "shape9" else measured


def run_ablation(G, n: int = 4, budget: int = 45):
    tasks = ["moons", "spirals", "sectors", "regression"]
    # Parameter vector: [A, f, dc, qdc, bx, by, aux_skew, aux_dip, aux_oct, gx, gy]
    nominal = np.array([2500.0, 80.0, 260.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 25.0, 25.0])
    lo = np.array([1800.0, 60.0, 220.0, -80.0, -40.0, -40.0, -140.0, -100.0, -100.0, 5.0, 5.0])
    hi = np.array([3400.0, 110.0, 295.0, 80.0, 40.0, 40.0, 140.0, 100.0, 100.0, 120.0, 120.0])

    # Pre-generate candidate pools with strictly equal budget (1 nominal + 44 LHS)
    cand_field = np.vstack([nominal[:9], qmc.scale(qmc.LatinHypercube(9, seed=1201).random(budget - 1), lo[:9], hi[:9])])
    cand_gain = np.vstack([nominal[9:], qmc.scale(qmc.LatinHypercube(2, seed=1202).random(budget - 1), lo[9:], hi[9:])])
    cand_joint = np.vstack([nominal, qmc.scale(qmc.LatinHypercube(11, seed=1203).random(budget - 1), lo, hi)])

    P = particles(n)
    x_init = initial(n, center9(G, P, 260.0))

    def eval_config(par, inputs):
        A, f, dc, qdc, bx, by, ask, adip, aoct, gx, gy = par
        aux0 = np.array([ask + adip + aoct, -ask + adip - aoct, ask - adip + aoct, -ask - adip - aoct])
        x0, st = evolve9(G, P, x_init, A, f, dc, qdc, bx, by, aux0, 160, 48)
        if st != 0:
            return None
        X, ok = eval_batch9(G, P, x0, A, f, dc, qdc, bx, by, ask, adip, aoct, gx, gy, inputs, 6, 48)
        return X  # Failures are local to each example.

    def score_readout(X, labels, sel, reg, noise_um, seed, final=False):
        stop = 700 if final else 400
        if X is None or not np.isfinite(X[sel][:stop]).all():
            return np.inf, np.inf
        Xn = camera_features(X[sel][:stop], n, readout, noise_um, seed)
        y = labels[:stop]
        Y = y[:, None] if reg else np.eye(int(y[:250].max()) + 1)[y.astype(int)]

        def split(h):
            return [h[:250], h[250:400], h[400:]]

        pred, val, _ = predict(split(Xn), split(Y))
        def loss(z, target):
            if reg:
                return float(np.sqrt(np.mean((z[:, 0] - target) ** 2)) / target.std())
            return float(1.0 - (z.argmax(1) == target).mean())
        return loss(val, y[250:400]), loss(pred, y[400:]) if final else np.nan

    rows = []
    for seed in range(5):
        raw = [generate(t, m, 31000 + seed * 20 + j) for t in tasks for j, m in enumerate((250, 150, 300))]
        ALL = np.vstack([x for x, _ in raw])
        labels_all = np.concatenate([y for _, y in raw])

        # Build the 3 matched-budget pools (index 0 in every pool IS 'fixed'!)
        pool_specs = {
            "gain_only": np.hstack([np.tile(nominal[:9], (budget, 1)), cand_gain]),
            "field_only": np.hstack([cand_field, np.tile(nominal[9:], (budget, 1))]),
            "tuned": cand_joint,
        }
        print(f"[PNN9] N={n} seed={seed}: evaluating 3 pools x {budget} configs...", flush=True)
        cache_states = {}
        for mode, pool in pool_specs.items():
            with ThreadPoolExecutor(6) as ex:
                res = list(ex.map(lambda par: eval_config(par, ALL), pool))
            cache_states[mode] = res
            ok_cnt = sum(r is not None for r in res)
            print(f"  {mode:>10}: {ok_cnt}/{budget} stable", flush=True)

        # Score across readouts and camera noise levels
        for i, t in enumerate(tasks):
            sel = slice(i * 700, (i + 1) * 700)
            y = labels_all[sel]
            xx = ALL[sel]
            reg = t == "regression"
            for readout in ("shape9", "coords"):
                for noise_um in (0.0, 0.5, 1.0, 2.0):
                    X_fix = cache_states["gain_only"][0]
                    va_f, te_f = score_readout(X_fix, y, sel, reg, noise_um, 7000 + seed, True)
                    rows.append([n, t, seed, readout, noise_um, "fixed", 0, va_f, te_f])

                    # Matched-budget modes (select strictly on validation!)
                    for mode in ("gain_only", "field_only", "tuned"):
                        best_va, best_te, best_idx = np.inf, np.inf, -1
                        for idx, Xraw in enumerate(cache_states[mode]):
                            va, te = score_readout(Xraw, y, sel, reg, noise_um, 7000 + seed)
                            if va < best_va:
                                best_va, best_te, best_idx = va, te, idx
                        if best_idx >= 0:
                            _, best_te = score_readout(cache_states[mode][best_idx], y, sel, reg, noise_um, 7000 + seed, True)
                        rows.append([n, t, seed, readout, noise_um, mode, best_idx, best_va, best_te])

            # Digital baselines (once per task/seed)
            poly = np.c_[xx, xx ** 2, xx.prod(1), np.ones(len(xx))]
            for bname, bz in (("digital_linear", xx), ("digital_poly", poly)):
                Y = y[:, None] if reg else np.eye(int(y[:250].max()) + 1)[y.astype(int)]
                pred, val, _ = predict([bz[:250], bz[250:400], bz[400:]], [Y[:250], Y[250:400], Y[400:]])
                if reg:
                    te = float(np.sqrt(np.mean((pred[:, 0] - y[400:]) ** 2)) / y[400:].std())
                else:
                    te = float(1.0 - (pred.argmax(1) == y[400:]).mean())
                rows.append([n, t, seed, "digital", 0.0, bname, -1, np.nan, te])

    with open(OUT / "pnn_extended.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["N", "task", "seed", "readout", "noise_um", "model", "selected_idx", "val_error", "test_error"])
        w.writerows(rows)
    print("[PNN9] Saved data/v02/pnn_extended.csv", flush=True)

    # Print crisp summary at noise = 0.0 and 0.5 um
    print("\n=== PNN9 SUMMARY (mean test error across 5 seeds; LOWER is better) ===")
    for readout in ("shape9", "coords"):
        for noise_um in (0.0, 0.5):
            print(f"--- readout={readout}, sigma={noise_um} um ---")
            for t in tasks:
                parts = []
                for m in ("fixed", "gain_only", "field_only", "tuned"):
                    vals = [r[8] for r in rows if r[1] == t and r[3] == readout and r[4] == noise_um and r[5] == m and np.isfinite(r[8])]
                    parts.append(f"{m}={np.mean(vals):.3f}" if vals else f"{m}=nan")
                print(f"  {t:>10}: " + "  ".join(parts))


def make_figure():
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

    # (a) Control Jacobian singular values: 5ch vs 9ch
    with open(OUT / "pnn_jacobian_9ch.csv", encoding="utf-8") as f:
        jrows = list(csv.DictReader(f))
    for n, col in ((4, "#1e5a83"), (8, "#b6411e")):
        r5 = next(r for r in jrows if int(r["N"]) == n and r["channels"] == "5ch")
        r9 = next(r for r in jrows if int(r["N"]) == n and r["channels"] == "9ch")
        s5 = [1e9 * float(r5[f"s{i}"]) for i in range(1, 6)]
        s9 = [1e9 * float(r9[f"s{i}"]) for i in range(1, 10)]
        a.semilogy(range(1, 6), s5, "o--", color=col, alpha=0.65, label=f"N={n}, 5ch")
        a.semilogy(range(1, 10), s9, "s-", color=col, label=f"N={n}, 9ch")
    a.set(xlabel="Mode index", ylabel="σ (nN/m/V)", title="Hessian control rank", xticks=range(1, 10))
    a.legend(fontsize=6.5, frameon=False, ncol=1)

    # (b) Matched-budget ablation on shape9 at sigma = 0.5 um
    with open(OUT / "pnn_extended.csv", encoding="utf-8") as f:
        prows = list(csv.DictReader(f))
    tasks = ["moons", "spirals", "sectors", "regression"]
    tlab = ["moons", "spirals", "sectors", "reg."]
    x = np.arange(len(tasks))
    w = 0.2
    colors = {"fixed": "#94a3b8", "gain_only": "#1e5a83", "field_only": "#16816a", "tuned": "#b6411e"}
    labels = {"fixed": "fixed", "gain_only": "gain only", "field_only": "field only", "tuned": "joint"}
    for i, m in enumerate(("fixed", "gain_only", "field_only", "tuned")):
        vals = [
            np.mean([float(r["test_error"]) for r in prows if r["task"] == t and r["readout"] == "shape9" and float(r["noise_um"]) == 0.5 and r["model"] == m])
            for t in tasks
        ]
        b.bar(x + (i - 1.5) * w, vals, width=w * 0.92, color=colors[m], label=labels[m])
    b.set_xticks(x, tlab, fontsize=7.5)
    b.set(ylabel="Test error (↓)", title="9-ch shape9, σ = 0.5 µm")
    b.legend(fontsize=6.3, frameon=False, ncol=2)

    # (c) Noise sweep on regression (shape9)
    sigmas = [0.0, 0.5, 1.0, 2.0]
    for m in ("fixed", "gain_only", "field_only", "tuned"):
        vals = [
            np.mean([float(r["test_error"]) for r in prows if r["task"] == "regression" and r["readout"] == "shape9" and float(r["noise_um"]) == s and r["model"] == m])
            for s in sigmas
        ]
        c.plot(sigmas, vals, "o-", color=colors[m], label=labels[m])
    c.set(xlabel="Camera noise σ (µm)", ylabel="Regression NRMSE (↓)", title="Noise robustness (reg.)")
    c.legend(fontsize=6.5, frameon=False)

    for ext in ("png", "svg", "pdf"):
        plt.savefig(FIG / f"15_pnn_extended.{ext}", dpi=220, bbox_inches="tight")
    plt.close()
    print("[PNN9] Saved figures/v02/15_pnn_extended.{png,svg,pdf}", flush=True)


if __name__ == "__main__":
    C, o, h = build_field9()
    G9 = (C, o, h)
    compute_jacobian_9ch(G9)
    run_ablation(G9, n=4, budget=45)
    make_figure()
