"""Core engine for V0.4 Physical Reservoir Computing study.

Reuses the audited 5-electrode vertical quadrupole solver in src/v02/motion.py
without modifying any historical code or archive. Provides:
  - Strictly causal continuous RF drives across 6 encodings + finite bandwidth filter
  - Full RF dynamics, pair Oseen hydrodynamic drag, and local response controls
  - Linear & nonlinear readout decomposition + leak-free PCA & Ridge regression
  - Surrogate-thresholded Information Processing Capacity (Legendre degrees 1-3)
  - Full 9-task temporal benchmark suite (incl. AR(2), waveform, Mackey-Glass)
"""
from __future__ import annotations

import json
import sys
from math import cos, pi, sqrt
from pathlib import Path

import numpy as np
from numba import njit

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src/v02") not in sys.path:
    sys.path.insert(0, str(ROOT / "src/v02"))

from field import field, load  # noqa: E402
from motion import K, center, drive, e, evolve, initial, particles  # noqa: E402

CFG_PATH = ROOT / "configs/v04/prc.json"
CFG = json.loads(CFG_PATH.read_text(encoding="utf-8"))
OUT_DIR = ROOT / "data/v04"
FIG_DIR = ROOT / "figures/v04"
G_NOM = load()

ETA_AIR = float(CFG["eta_air_Pas"])
RHO_AIR = float(CFG["rho_air_kgm3"])
MFP_AIR = float(CFG["mfp_m"])
KB = 1.380649e-23


def make_particles(n: int = 1, d=40.0, ne=80000.0, rho=2200.0, eta_scale: float = 1.0):
    """Build particle array (N, 4) = [m, Q, d_m, gamma0_s-1] with optional drag scale."""
    return particles(n, d=d, ne=ne, rho=rho, eta=ETA_AIR * eta_scale)


def default_mask(m_slots: int, seed: int = 77) -> np.ndarray:
    """Fixed deterministic mask for time-multiplexed virtual nodes in [-1, 1]."""
    rng = np.random.default_rng(seed)
    return rng.choice([-1.0, 1.0], size=m_slots) * np.linspace(0.7, 1.0, m_slots)


def apply_causal_lpf(S_cycles: np.ndarray, f_ref: float, steps: int, tau_ms: float) -> np.ndarray:
    """Exact analytic 1st-order causal LPF on channels (A, f, dc, dx) at sub-step resolution."""
    k = int(steps)
    T_sub = np.repeat(S_cycles, k, axis=0)
    if tau_ms <= 0.0:
        return T_sub
    dt_ms = 1000.0 / (f_ref * k)
    decay_mid = np.exp(-0.5 * dt_ms / tau_ms)
    decay_full = np.exp(-dt_ms / tau_ms)
    for col in (0, 1, 2, 3):
        vals = S_cycles[:, col]
        prev = float(vals[0])
        out = np.empty(len(S_cycles) * k, dtype=float)
        for idx in range(len(S_cycles)):
            target = float(vals[idx])
            base = prev
            # Analytic midpoint values for each microstep in this cycle
            for s in range(k):
                out[idx * k + s] = target + (base - target) * (decay_full ** s) * decay_mid
            prev = target + (base - target) * (decay_full ** k)
        T_sub[:, col] = out
    return T_sub


def build_drive(
    u: np.ndarray,
    A: float = 2500.0,
    f: float = 80.0,
    dc: float = 260.0,
    encoding: str = "combined",
    gain: float = 1.0,
    sym_cycles: int = 1,
    prep: int = 120,
    tau_ms: float = 0.0,
    steps: int = 64,
    v_slots: int = 4,
    mask: np.ndarray | None = None,
    check_bounds: bool = True,
) -> tuple[np.ndarray, float, int]:
    """Construct causal schedule S (M, 7), effective ref Hz, and evolve steps per row."""
    dA = CFG["nominal"]["dA"] * gain
    dU = CFG["nominal"]["dU"] * gain
    df = CFG["nominal"]["df"] * gain
    dDip = CFG["nominal"]["dDip"] * gain

    if steps < 1 or sym_cycles < 1 or prep < 0 or tau_ms < 0 or not np.isfinite(u).all():
        raise ValueError("invalid drive")
    if encoding == 'time_code' and (v_slots < 1 or steps % v_slots or
                                    (mask is not None and len(mask) != v_slots)):
        raise ValueError("slot count must match mask and divide steps")
    n_u = len(u)
    n_tot = prep + n_u * sym_cycles
    S = drive(n_tot, A, f, dc)

    if encoding == "time_code":
        if mask is None:
            mask = default_mask(v_slots)
        m = len(mask)
        # Represent each symbol as sym_cycles cycles split into m sub-slots via microstep schedule
        total_slots = prep * m + n_u * sym_cycles * m
        S_slot = drive(total_slots, A, f, dc)
        u_rep = np.repeat(u, sym_cycles * m)
        m_rep = np.tile(mask, n_u * sym_cycles)
        S_slot[prep * m :, 0] += dA * u_rep * m_rep
        S_slot[prep * m :, 2] += dU * u_rep * m_rep
        if check_bounds:
            _check_bounds(S_slot)
        if tau_ms > 0.0:
            sub = max(1, steps // m)
            S_sub = apply_causal_lpf(S_slot, f * m, sub, tau_ms)
            return S_sub, float(f * m * sub), 1
        return S_slot, float(f * m), max(1, steps // m)

    u_cyc = np.repeat(u, sym_cycles)
    if encoding == "am":
        S[prep:, 0] += dA * u_cyc
    elif encoding == "cap":
        S[prep:, 2] += dU * u_cyc
    elif encoding == "combined":
        S[prep:, 0] += dA * u_cyc
        S[prep:, 2] += dU * u_cyc
    elif encoding == "fm":
        S[prep:, 1] += df * u_cyc
    elif encoding == "dip_cap":
        S[prep:, 2] += dU * u_cyc
        S[prep:, 3] += dDip * u_cyc
    else:
        raise ValueError(f"Unknown encoding: {encoding}")

    if check_bounds:
        _check_bounds(S)
    if tau_ms > 0.0:
        S_sub = apply_causal_lpf(S, f, steps, tau_ms)
        return S_sub, float(f * steps), 1
    return S, float(f), int(steps)


def _check_bounds(S: np.ndarray) -> None:
    if S[:, 0].min() < 500.0 or S[:, 0].max() > 4000.0:
        raise ValueError(f"RF peak out of [500, 4000] V: [{S[:,0].min():.1f}, {S[:,0].max():.1f}]")
    if S[:, 2].min() < 100.0 or S[:, 2].max() > 300.0:
        raise ValueError(f"DC cap out of [100, 300] V: [{S[:,2].min():.1f}, {S[:,2].max():.1f}]")
    if S[:, 1].min() < 40.0 or S[:, 1].max() > 150.0:
        raise ValueError(f"RF freq out of [40, 150] Hz: [{S[:,1].min():.1f}, {S[:,1].max():.1f}]")


@njit(cache=True, nogil=True)
def evolve_oseen(G, P, X, S, ref, steps=64, drag=1, flow=0.0, coupling=1.0, temp=0.0, seed=0, phase=0.0, samples=1, viscosity=1.82e-5):
    """Full RF integrator with first-order pair Oseen hydrodynamic backflow correction."""
    n = len(P)
    x = X.copy()
    a = np.zeros((n, 3))
    u = np.zeros(5)
    right = np.zeros(5)
    v_back = np.zeros((n, 3))
    y = np.zeros((len(S) * samples, n, 6))
    dt = 1.0 / (ref * steps)
    lo = 100.0
    peak = 0.0
    radius = 0.0
    bottom = 10.0
    status = 0
    if temp > 0.0:
        np.random.seed(seed)
    for it in range(len(S) * steps + 1):
        idx = max(0, (it - 1) // steps)
        boundary = 0 < it < len(S) * steps and it % steps == 0
        if boundary:
            A, f, dc, dx, dy, ph, ez_r = S[idx + 1]
            rf = A * cos(phase)
            neg = -A * cos(phase + ph)
            right[0] = rf + dx
            right[1] = neg + dy
            right[2] = rf - dx
            right[3] = neg - dy
            right[4] = dc
        else:
            ez_r = 0.0
        A, f, dc, dx, dy, ph, ez = S[idx]
        rf = A * cos(phase)
        neg = -A * cos(phase + ph)
        u[0] = rf + dx
        u[1] = neg + dy
        u[2] = rf - dx
        u[3] = neg - dy
        u[4] = dc
        for i in range(n):
            xx, yy, zz = x[i, 0], x[i, 1], x[i, 2]
            radius = max(radius, sqrt(xx * xx + yy * yy))
            bottom = min(bottom, zz)
            if not (0.4 <= zz <= 6.1 and xx * xx + yy * yy <= 2.5 ** 2):
                status = 1
                break
            E = field(xx, yy, zz, u, G)
            for b in range(3):
                a[i, b] = 1e6 * (P[i, 1] / P[i, 0]) * (E[b] + (ez if b == 2 else 0.0))
            a[i, 2] -= 9810.0
            for b in range(3):
                v_back[i, b] = flow if b == 0 else 0.0
        if status:
            break
        for i in range(n):
            for j in range(i):
                rx = x[i, 0] - x[j, 0]
                ry = x[i, 1] - x[j, 1]
                rz = x[i, 2] - x[j, 2]
                r2 = rx * rx + ry * ry + rz * rz
                rm = sqrt(r2)
                lo = min(lo, rm)
                if r2 <= (500.0 * (P[i, 2] + P[j, 2])) ** 2:
                    status = 2
                    break
                fac = 1e9 * coupling * K * P[i, 1] * P[j, 1] / (r2 * rm)
                a[i, 0] += fac * rx / P[i, 0]
                a[i, 1] += fac * ry / P[i, 0]
                a[i, 2] += fac * rz / P[i, 0]
                a[j, 0] -= fac * rx / P[j, 0]
                a[j, 1] -= fac * ry / P[j, 0]
                a[j, 2] -= fac * rz / P[j, 0]
                # Oseen pair backflow velocity (units: rm in mm, d in m -> d_mm = 1e3*d)
                nx, ny, nz = rx / rm, ry / rm, rz / rm
                # j -> i
                cj = 3.0 * (1000.0 * P[j, 2]) / (8.0 * rm)
                dj = x[j, 3] * nx + x[j, 4] * ny + x[j, 5] * nz
                v_back[i, 0] += cj * (x[j, 3] + dj * nx)
                v_back[i, 1] += cj * (x[j, 4] + dj * ny)
                v_back[i, 2] += cj * (x[j, 5] + dj * nz)
                # i -> j
                ci = 3.0 * (1000.0 * P[i, 2]) / (8.0 * rm)
                di = x[i, 3] * nx + x[i, 4] * ny + x[i, 5] * nz
                v_back[j, 0] += ci * (x[i, 3] + di * nx)
                v_back[j, 1] += ci * (x[i, 4] + di * ny)
                v_back[j, 2] += ci * (x[i, 5] + di * nz)
            if status:
                break
        if status:
            break
        for i in range(n):
            delta = np.zeros(3)
            if boundary:
                Enew = field(x[i, 0], x[i, 1], x[i, 2], right, G)
                Eold = field(x[i, 0], x[i, 1], x[i, 2], u, G)
                for b in range(3):
                    delta[b] = 1e6 * (P[i, 1] / P[i, 0]) * (Enew[b] - Eold[b] + (ez_r - ez if b == 2 else 0.0))
            r = 0.0
            for b in range(3):
                r += (x[i, b + 3] - v_back[i, b]) ** 2
            speed = sqrt(r) * 0.001
            peak = max(peak, speed)
            Re = 1.2 * speed * P[i, 2] / viscosity
            gamma = P[i, 3]
            if drag == 0:
                gamma *= 1.0 + 1.257 * 132e-9 / P[i, 2]
            elif drag == 1:
                gamma *= 1.0 + 0.15 * (Re ** 0.687)
            for b in range(3):
                acc = a[i, b] + gamma * v_back[i, b]
                v = x[i, 3 + b]
                if it > 0:
                    v = (v + dt * acc * 0.5) / (1.0 + dt * gamma * 0.5)
                if temp > 0.0 and it > 0:
                    v += sqrt(2.0 * P[i, 3] * KB * temp * dt / P[i, 0]) * 1e3 * np.random.randn()
                if it > 0 and it % (steps // samples) == 0:
                    t = it // (steps // samples) - 1
                    y[t, i, b] = x[i, b]
                    y[t, i, b + 3] = v
                v += dt * 0.5 * (acc + delta[b] - gamma * v)
                x[i, b] += dt * v
                x[i, 3 + b] = v
        if it < len(S) * steps:
            phase += 2.0 * pi * S[it // steps, 1] * dt
    if status:
        y[(max(0, it - 1)) // (steps // samples) :] = np.nan
    return y, np.array([status, it / steps, lo, peak, radius, bottom, phase])


def compute_eq_jacobians(G, P, r_eq: np.ndarray, eps: float = 1e-4):
    """Central FD Jacobians (3N, 3N) at equilibrium positions r_eq for DC, RF, and Coulomb."""
    n = len(P)
    dim = 3 * n
    J_dc = np.zeros((dim, dim))
    J_rf = np.zeros((dim, dim))
    J_coul = np.zeros((dim, dim))
    u_dc = np.array([0.0, 0.0, 0.0, 0.0, 1.0])
    u_rf = np.array([1.0, -1.0, 1.0, -1.0, 0.0])

    def coul_acc(r_flat):
        r = r_flat.reshape(n, 3)
        acc = np.zeros((n, 3))
        for i in range(n):
            for j in range(i):
                dv = r[i] - r[j]
                d2 = float(dv @ dv)
                d3 = d2 * sqrt(d2)
                F = 1e9 * K * P[i, 1] * P[j, 1] * dv / d3
                acc[i] += F / P[i, 0]
                acc[j] -= F / P[j, 0]
        return acc.reshape(-1)

    r0 = r_eq.reshape(-1)
    for i in range(n):
        qm = 1e6 * (P[i, 1] / P[i, 0])
        for b in range(3):
            p_plus = r_eq[i].copy()
            p_minus = r_eq[i].copy()
            p_plus[b] += eps
            p_minus[b] -= eps
            e_dc = (np.array(field(p_plus[0], p_plus[1], p_plus[2], u_dc, G))
                    - np.array(field(p_minus[0], p_minus[1], p_minus[2], u_dc, G))) / (2.0 * eps)
            e_rf = (np.array(field(p_plus[0], p_plus[1], p_plus[2], u_rf, G))
                    - np.array(field(p_minus[0], p_minus[1], p_minus[2], u_rf, G))) / (2.0 * eps)
            J_dc[3 * i : 3 * i + 3, 3 * i + b] = qm * e_dc
            J_rf[3 * i : 3 * i + 3, 3 * i + b] = qm * e_rf

    for k in range(dim):
        rp = r0.copy()
        rm = r0.copy()
        rp[k] += eps
        rm[k] -= eps
        J_coul[:, k] = (coul_acc(rp) - coul_acc(rm)) / (2.0 * eps)

    # Also precompute unit electric-field accelerations at r_eq for each input channel
    F_dc0 = np.zeros(dim)
    F_rf0 = np.zeros(dim)
    F_dip0 = np.zeros(dim)
    u_dip = np.array([1.0, 0.0, -1.0, 0.0, 0.0])
    for i in range(n):
        qm = 1e6 * (P[i, 1] / P[i, 0])
        xx, yy, zz = r_eq[i]
        F_dc0[3 * i : 3 * i + 3] = qm * np.array(field(xx, yy, zz, u_dc, G))
        F_rf0[3 * i : 3 * i + 3] = qm * np.array(field(xx, yy, zz, u_rf, G))
        F_dip0[3 * i : 3 * i + 3] = qm * np.array(field(xx, yy, zz, u_dip, G))
    return J_coul, J_dc, J_rf, F_dc0, F_rf0, F_dip0


@njit(cache=True, nogil=True)
def evolve_linearized(r_eq_flat, J_coul, J_dc, J_rf, F_dc0, F_rf0, F_dip0, gamma_vec, m_vec,
                      S, A0, dc0, ref, steps=64, temp=0.0, seed=0, samples=1):
    """Legacy frozen-coefficient approximation (unused in audited controls) around the interacting crystal operating point."""
    dim = len(r_eq_flat)
    n = dim // 3
    dr = np.zeros(dim)
    dv = np.zeros(dim)
    y = np.zeros((len(S) * samples, n, 6))
    dt = 1.0 / (ref * steps)
    phase = 0.0
    if temp > 0.0:
        np.random.seed(seed)
    J_base = J_coul + dc0 * J_dc
    acc = np.zeros(dim)
    for it in range(len(S) * steps + 1):
        idx = max(0, (it - 1) // steps)
        A, f, dc, dx, dy, ph, ez = S[idx]
        rf_t = A * cos(phase)
        drf_t = (A - A0) * cos(phase)
        ddc = dc - dc0
        for i in range(dim):
            s = drf_t * F_rf0[i] + ddc * F_dc0[i] + dx * F_dip0[i]
            for j in range(dim):
                s += (J_base[i, j] + rf_t * J_rf[i, j]) * dr[j]
            acc[i] = s
        for i in range(n):
            g = gamma_vec[i]
            for b in range(3):
                k = 3 * i + b
                v = dv[k]
                if it > 0:
                    v = (v + dt * acc[k] * 0.5) / (1.0 + dt * g * 0.5)
                if temp > 0.0 and it > 0:
                    v += sqrt(2.0 * g * KB * temp * dt / m_vec[i]) * 1e3 * np.random.randn()
                if it > 0 and it % (steps // samples) == 0:
                    t = it // (steps // samples) - 1
                    y[t, i, b] = r_eq_flat[k] + dr[k]
                    y[t, i, b + 3] = v
                v += dt * 0.5 * (acc[k] - g * v)
                dr[k] += dt * v
                dv[k] = v
        if it < len(S) * steps:
            phase += 2.0 * pi * S[it // steps, 1] * dt
    return y, np.array([0.0, len(S), 1.0, 0.0, 0.0, 1.7, phase])


def run_single_split(
    P,
    u: np.ndarray,
    A: float = 2500.0,
    f: float = 80.0,
    dc: float = 260.0,
    encoding: str = "combined",
    gain: float = 1.0,
    sym_cycles: int = 1,
    prep: int = 120,
    wash: int = 120,
    steps: int = 64,
    samples: int = 1,
    temp: float = 296.0,
    sigma_um: float = 0.5,
    drag: int = 1,
    flow: float = 0.0,
    coupling: float = 1.0,
    tau_ms: float = 0.0,
    v_slots: int = 4,
    seed_init: int = 13,
    seed_therm: int = 101,
    seed_cam: int = 201,
    oseen: bool = False,
    start: np.ndarray | None = None,
    G=None,
    viscosity=ETA_AIR,
    check_bounds: bool = True,
):
    """Run one uninterrupted causal stream and return (y_sym, y_sub, status)."""
    if viscosity <= 0: raise ValueError("viscosity must be positive")
    if samples < 1 or steps % samples or not 0 <= wash < len(u):
        raise ValueError("invalid samples or wash")
    if G is None:
        G = G_NOM
    n = len(P)
    if start is None:
        start = initial(n, center(G, P, dc), seed_init)
    S, ref, h = build_drive(
        u, A=A, f=f, dc=dc, encoding=encoding, gain=gain, sym_cycles=sym_cycles,
        prep=prep, tau_ms=tau_ms, steps=steps, v_slots=v_slots, check_bounds=check_bounds,
    )
    if tau_ms > 0.0:
        eff_samples = 1
        y_all, st = (evolve_oseen if oseen else evolve)(
            G, P, start, S, ref, h, drag, flow, coupling, temp, seed_therm, 0.0, eff_samples, viscosity
        )
        if st[0] != 0:
            return None, None, st
        if encoding == "time_code":
            sub = max(1, steps // v_slots)
            y_slots = y_all[sub - 1 :: sub]
            # Keep post-prep+wash symbols reshaped to (n_eval, v_slots, n, 6)
            y_post = y_slots[prep * v_slots :]
            y_sym_all = y_post.reshape(len(u), sym_cycles * v_slots, n, 6)
            y_sym = y_sym_all[wash:, -1]
            y_sub = y_sym_all[wash:, -v_slots:]
        else:
            stride = steps // samples
            y_samp = y_all[stride - 1 :: stride]
            y_post = y_samp[prep * samples :].reshape(len(u), sym_cycles * samples, n, 6)
            y_sym = y_post[wash:, -1]
            y_sub = y_post[wash:, -samples:]
    else:
        eff_samples = 1 if encoding == "time_code" else samples
        y_all, st = (evolve_oseen if oseen else evolve)(
            G, P, start, S, ref, h, drag, flow, coupling, temp, seed_therm, 0.0, eff_samples, viscosity
        )
        if st[0] != 0:
            return None, None, st
        if encoding == "time_code":
            y_post = y_all[prep * v_slots :]
            y_sym_all = y_post.reshape(len(u), sym_cycles * v_slots, n, 6)
            y_sym = y_sym_all[wash:, -1]
            y_sub = y_sym_all[wash:, -v_slots:]
        else:
            y_post = y_all[prep * samples :].reshape(len(u), sym_cycles * samples, n, 6)
            y_sym = y_post[wash:, -1]
            y_sub = y_post[wash:, -samples:]

    if sigma_um > 0.0:
        rng = np.random.default_rng(seed_cam)
        y_sub = y_sub.copy()
        y_sub[:, :, :, :3] += rng.normal(size=y_sub[:, :, :, :3].shape) * (sigma_um * 1e-3)
        y_sym = y_sub[:, -1].copy()
    return y_sym, y_sub, st


def extract_readouts(y_sym: np.ndarray, y_sub: np.ndarray | None = None, virtual: bool = False) -> dict[str, np.ndarray]:
    """Extract linear and nonlinear feature sets cleanly without mixing labels."""
    T, n, _ = y_sym.shape
    x = y_sym[:, :, :3]
    v = y_sym[:, :, 3:]
    com = x.mean(axis=1)
    internal = (x - com[:, None, :]).reshape(T, -1)
    # Central second moments (nonlinear!)
    r = x - com[:, None, :]
    m_diag = (r * r).mean(axis=1)  # 3
    m_cross = np.stack([(r[:, :, 0] * r[:, :, 1]).mean(1),
                        (r[:, :, 0] * r[:, :, 2]).mean(1),
                        (r[:, :, 1] * r[:, :, 2]).mean(1)], axis=1)  # 3
    out = {
        "com": com,
        "coords": x.reshape(T, -1),
        "internal": internal,
        "velocity": v.reshape(T, -1),
        "coords_vel": np.c_[x.reshape(T, -1), v.reshape(T, -1)],
        "moments": np.c_[com, m_diag],
        "shape9": np.c_[com, m_diag, m_cross],
    }
    if n >= 2:
        dists = []
        for i in range(n):
            for j in range(i):
                dists.append(np.linalg.norm(x[:, i] - x[:, j], axis=1))
        out["dists"] = np.column_stack(dists)
    if y_sub is not None and y_sub.shape[1] >= 2:
        k = y_sub.shape[1]
        if virtual:
            out[f"virtual{k}"] = y_sub[:, :, :, :3].reshape(T, -1)
        else:
            out[f"multi{k}"] = y_sub[:, :, :, :3].reshape(T, -1)
    return out


def fit_transform_pca(X_splits: list[np.ndarray], k: int) -> list[np.ndarray]:
    """Leak-free PCA fitted ONLY on training split X_splits[0]."""
    mu = X_splits[0].mean(axis=0)
    xc = X_splits[0] - mu
    if xc.shape[1] <= k:
        return [x - mu for x in X_splits]
    _, vecs = np.linalg.eigh(xc.T @ xc)
    W = vecs[:, -k:]
    return [(x - mu) @ W for x in X_splits]


def participation_ratio(X: np.ndarray) -> float:
    xc = X - X.mean(axis=0)
    if xc.shape[1] == 0:
        return 0.0
    ev = np.linalg.eigvalsh((xc.T @ xc) / max(1, len(xc)))
    ev = np.maximum(ev, 0.0)
    s2 = float(ev @ ev)
    return float((ev.sum() ** 2) / s2) if s2 > 1e-50 else 0.0


def fit_ridge(X_splits: list[np.ndarray], Y_splits: list[np.ndarray], ridge_grid=None):
    """Causal Ridge regression: stats & alpha selected strictly on train/val, never test."""
    if ridge_grid is None:
        ridge_grid = CFG["ridge_grid"]
    X0, X1, X2 = X_splits
    Y0, Y1 = Y_splits[0], Y_splits[1]
    mu_x = X0.mean(axis=0)
    sd_x = np.maximum(X0.std(axis=0), 1e-8)
    Z0, Z1, Z2 = (X0 - mu_x) / sd_x, (X1 - mu_x) / sd_x, (X2 - mu_x) / sd_x
    mu_y = Y0.mean(axis=0)
    Y0c = Y0 - mu_y
    if Z0.shape[1] == 0:
        pred_t = np.broadcast_to(mu_y, (len(Z2), Y0.shape[1])).copy()
        pred_v = np.broadcast_to(mu_y, (len(Z1), Y0.shape[1])).copy()
        return pred_t, pred_v, np.zeros(Y0.shape[1], dtype=float)
    G = Z0.T @ Z0
    RHS = Z0.T @ Y0c
    I = np.eye(G.shape[0])
    W_all = np.stack([np.linalg.solve(G + a * I, RHS) for a in ridge_grid])  # (R, D, M)
    val_all = np.einsum("nd,rdm->rnm", Z1, W_all) + mu_y
    val_mse = np.mean((val_all - Y1[None, :, :]) ** 2, axis=1)  # (R, M)
    best_r = np.argmin(val_mse, axis=0)
    idx_m = np.arange(Y0.shape[1])
    W_best = W_all[best_r, :, idx_m].T  # (D, M)
    pred_test = Z2 @ W_best + mu_y
    pred_val = val_all[best_r, :, idx_m].T
    alphas = np.array([ridge_grid[r] for r in best_r], dtype=float)
    return pred_test, pred_val, alphas


def _legendre_basis(u_full: np.ndarray, wash: int, max_lag: int = 12):
    """Build orthogonal (not unit-normalized) Legendre polynomial targets on u in [-1, 1]."""
    if wash < max_lag: raise ValueError("wash shorter than lag")
    lags = np.column_stack([np.roll(u_full, k) for k in range(max_lag + 1)])
    p1 = lags  # 0..max_lag
    p2 = 0.5 * (3.0 * lags * lags - 1.0)
    p3 = 0.5 * (5.0 * (lags ** 3) - 3.0 * lags)

    cols = [p1[:, 0]]  # lag 0
    # deg1: lags 1..max_lag (12 cols)
    n_d1 = max_lag
    for k in range(1, max_lag + 1):
        cols.append(p1[:, k])
    # deg2_diag: lags 1..10 (10 cols)
    n_d2d = min(10, max_lag)
    for k in range(1, n_d2d + 1):
        cols.append(p2[:, k])
    # deg2_cross: pairs 1 <= j < i <= 8 (28 cols)
    m_c = min(8, max_lag)
    cross = []
    for i in range(1, m_c + 1):
        for j in range(1, i):
            cross.append(p1[:, i] * p1[:, j])
    n_d2c = len(cross)
    cols.extend(cross)
    # deg3: P3(k=1..6), P2(i)*P1(j) (1<=i,j<=4, i!=j), P1(i)P1(j)P1(l) (1<=i<j<l<=5)
    d3 = [p3[:, k] for k in range(1, min(6, max_lag) + 1)]
    for i in range(1, min(4, max_lag) + 1):
        for j in range(1, min(4, max_lag) + 1):
            if i != j:
                d3.append(p2[:, i] * p1[:, j])
    for i in range(1, min(5, max_lag) + 1):
        for j in range(i + 1, min(5, max_lag) + 1):
            for l in range(j + 1, min(5, max_lag) + 1):
                d3.append(p1[:, i] * p1[:, j] * p1[:, l])
    n_d3 = len(d3)
    cols.extend(d3)
    Y = np.column_stack(cols)[wash:]
    slices = dict(
        lag0=slice(0, 1),
        deg1=slice(1, 1 + n_d1),
        deg2_diag=slice(1 + n_d1, 1 + n_d1 + n_d2d),
        deg2_cross=slice(1 + n_d1 + n_d2d, 1 + n_d1 + n_d2d + n_d2c),
        deg3=slice(1 + n_d1 + n_d2d + n_d2c, 1 + n_d1 + n_d2d + n_d2c + n_d3),
    )
    return Y, slices


def _target_codes(m):
    # (lag, degree) factors in exactly the order of _legendre_basis
    codes = [(k,1,0,0,0) for k in range(m+1)]
    codes += [(k,2,0,0,0) for k in range(1,min(m,10)+1)]
    codes += [(i,1,j,1,0) for i in range(1,min(m,8)+1) for j in range(1,i)]
    codes += [(k,3,0,0,0) for k in range(1,min(m,6)+1)]
    codes += [(i,2,j,1,0) for i in range(1,min(m,4)+1) for j in range(1,min(m,4)+1) if i!=j]
    codes += [(i,1,j,1,k) for i in range(1,min(m,5)+1)
              for j in range(i+1,min(m,5)+1) for k in range(j+1,min(m,5)+1)]
    return np.array(codes, dtype=np.int64)


def _max_null(perms, wash, m, preds):
    return _permutation_kernel(perms, wash, _target_codes(m), preds)


@njit(cache=True, nogil=True, fastmath=True)
def _permutation_kernel(perms, wash, codes, preds):
    out = np.zeros(len(perms))
    n = preds.shape[1]
    for r in range(len(perms)):
        x = perms[r]
        b = np.vstack((np.ones_like(x),x,(3*x*x-1)/2,(5*x*x*x-3*x)/2))
        for col in range(len(codes)):
            i,a,j,c,k = codes[col]
            third = int(k>0)
            total = sq = err = 0.
            for t in range(n):
                u = wash+t
                v = b[a,u-i]*b[c,u-j]*b[third,u-k]
                total += v
                sq += v*v
                err += (preds[col,t]-v)**2
            out[r] = max(out[r], 1-err/max(sq-total*total/n,1.e-12*n))
    return out


def compute_ipc(
    X_splits: list[np.ndarray],
    u_splits: list[np.ndarray],
    wash: int = 120,
    max_lag: int = 12,
    n_surr: int = 199,
    q: float = 0.95,
    seed: int = 999,
) -> dict:
    """Compute raw and surrogate-thresholded IPC decomposition + lag profile + PR."""
    Y_splits = []
    slices = None
    for u in u_splits:
        Y, slices = _legendre_basis(u, wash, max_lag=max_lag)
        Y_splits.append(Y)
    pred_t, _, _ = fit_ridge(X_splits, Y_splits)
    yt = Y_splits[2]
    r2 = 1.0 - np.mean((pred_t - yt) ** 2, axis=0) / np.maximum(np.var(yt, axis=0), 1e-12)
    r2_raw = np.clip(r2, 0.0, 1.0)

    # Surrogate finite-sample null using shifted/permuted independent streams
    rng = np.random.default_rng(seed)
    # Conditional global-null screen. Reconstruct all targets from each
    # permuted iid test stream, keeping the TRAIN/VALID-selected weights fixed.
    if not 0 < q < 1 or n_surr < 1:
        raise ValueError("invalid permutation settings")
    order = int(np.ceil(q * (n_surr + 1)))
    if order > n_surr:
        raise ValueError("more permutations needed for the requested quantile")
    else:
        permutations = np.stack([rng.permutation(u_splits[2]) for _ in range(n_surr)])
        null = _max_null(permutations, wash, max_lag, np.ascontiguousarray(pred_t.T))
        eps_null = float(np.sort(null)[order-1])
    pr = participation_ratio(X_splits[0])
    dambre_floor = float(2.0 * max(1.0, pr) / len(yt))
    eps_eff = max(eps_null, 0.0)

    r2_corr = np.where(r2_raw > eps_eff, r2_raw, 0.0)
    return dict(
        lag0_raw=float(r2_raw[slices["lag0"]].sum()),
        lag0_corr=float(r2_corr[slices["lag0"]].sum()),
        MC_lin_raw=float(r2_raw[slices["deg1"]].sum()),
        MC_lin_corr=float(r2_corr[slices["deg1"]].sum()),
        MC_quad_raw=float(r2_raw[slices["deg2_diag"]].sum()),
        MC_quad_corr=float(r2_corr[slices["deg2_diag"]].sum()),
        MC_cross_raw=float(r2_raw[slices["deg2_cross"]].sum()),
        MC_cross_corr=float(r2_corr[slices["deg2_cross"]].sum()),
        IPC_deg3_raw=float(r2_raw[slices["deg3"]].sum()),
        IPC_deg3_corr=float(r2_corr[slices["deg3"]].sum()),
        IPC_nl_corr=float(r2_corr[slices["deg2_diag"]].sum() + r2_corr[slices["deg2_cross"]].sum() + r2_corr[slices["deg3"]].sum()),
        IPC_tot_raw=float(r2_raw[1:].sum()),
        IPC_tot_corr=float(r2_corr[1:].sum()),
        PR=pr,
        eps_null=eps_null,
        dambre_floor=dambre_floor,
        r2_lags_raw=r2_raw[: max_lag + 1],
        r2_lags_corr=r2_corr[: max_lag + 1],
    )


def narma_series(u: np.ndarray, order: int) -> np.ndarray:
    x = (u + 1.0) * 0.25
    y = np.zeros(len(x), dtype=float)
    for j in range(order, len(x)):
        if order == 2:
            y[j] = 0.4 * y[j - 1] + 0.4 * y[j - 1] * y[j - 2] + 0.6 * (x[j] ** 3) + 0.1
        else:
            y[j] = 0.3 * y[j - 1] + 0.05 * y[j - 1] * y[j - order : j].sum() + 1.5 * x[j - order + 1] * x[j] + 0.1
    return y


def ar2_stream(length: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Generate stable AR(2) signal driven by uniform noise, rescaled to [-1, 1]."""
    rng = np.random.default_rng(seed)
    eps = rng.uniform(-1.0, 1.0, length + 200)
    x = np.zeros(length + 200, dtype=float)
    for t in range(2, len(x)):
        x[t] = 0.6 * x[t - 1] - 0.3 * x[t - 2] + 0.5 * eps[t]
    x = x[200:]
    u = np.clip(x / (1.5), -1.0, 1.0)
    return u[:-1], u[1:]


def mackey_glass_stream(length: int, seed: int, tau: int = 17, dt: float = 0.5) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Integrate chaotic Mackey-Glass (beta=0.2, gamma=0.1, n=10, tau=17) and sample at step 1."""
    rng = np.random.default_rng(seed)
    sub = int(round(1.0 / dt))
    delay = int(round(tau / dt))
    burn = 1000
    total = (burn + length + 10) * sub
    x = np.full(total + delay, 1.2, dtype=float)
    x[:delay] = 1.2 + rng.normal(0.0, 0.05, delay)
    for i in range(delay, len(x) - 1):
        xd = x[i - delay]
        dx = 0.2 * xd / (1.0 + xd ** 10) - 0.1 * x[i]
        x[i + 1] = x[i] + dt * dx
    s = x[delay + burn * sub :: sub]
    s = s[: length + 6]
    mu, sc = 0.85, 0.85
    sn = np.clip((s - mu) / sc, -1.0, 1.0)
    return sn[:length], sn[1 : length + 1], sn[5 : length + 5]


def waveform_stream(n_bursts: int, burst_len: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Chronological 8-symbol sine (0), square (1), and triangle (2) bursts with random phase."""
    rng = np.random.default_rng(seed)
    classes = rng.integers(0, 3, size=n_bursts)
    u = np.zeros(n_bursts * burst_len, dtype=float)
    y = np.zeros(n_bursts * burst_len, dtype=int)
    for b, c in enumerate(classes):
        ph = rng.integers(0, burst_len)
        t = (np.arange(burst_len) + ph) / burst_len
        if c == 0:
            w = np.sin(2.0 * np.pi * t)
        elif c == 1:
            w = np.sign(np.sin(2.0 * np.pi * (t + 0.01)))
        else:
            w = 2.0 * np.abs(2.0 * (t - np.floor(t + 0.5))) - 1.0
        u[b * burst_len : (b + 1) * burst_len] = np.clip(0.85 * w + rng.uniform(-0.08, 0.08, burst_len), -1.0, 1.0)
        y[b * burst_len : (b + 1) * burst_len] = c
    return u, y


def make_uniform_splits(seed: int, sizes=None, wash: int | None = None) -> list[np.ndarray]:
    if sizes is None:
        sizes = (CFG["train"], CFG["valid"], CFG["test"])
    if wash is None:
        wash = CFG["wash"]
    return [np.random.default_rng(200000 + seed * 10 + j).uniform(-1.0, 1.0, n + wash) for j, n in enumerate(sizes)]


def make_iid_targets(u_full: np.ndarray, wash: int) -> dict[str, tuple[np.ndarray, str]]:
    """Build causal benchmark targets from an i.i.d. uniform stream u in [-1, 1]."""
    if wash < 10: raise ValueError("wash shorter than lag")
    lags = np.column_stack([np.roll(u_full, k) for k in range(1, 11)])
    out = {
        "recon_1": (lags[wash:, 0:1], "reg"),
        "recon_2": (lags[wash:, 1:2], "reg"),
        "recon_3": (lags[wash:, 2:3], "reg"),
        "recon_5": (lags[wash:, 4:5], "reg"),
        "dxor_12": (((lags[wash:, 0] > 0.0) ^ (lags[wash:, 1] > 0.0)).astype(float)[:, None], "bin"),
        "dxor_23": (((lags[wash:, 1] > 0.0) ^ (lags[wash:, 2] > 0.0)).astype(float)[:, None], "bin"),
        "parity2": (((lags[wash:, :2] > 0.0).sum(axis=1) % 2).astype(float)[:, None], "bin"),
        "parity3": (((lags[wash:, :3] > 0.0).sum(axis=1) % 2).astype(float)[:, None], "bin"),
    }
    for ord_n in (2, 5, 10):
        out[f"narma{ord_n}"] = (narma_series(u_full, ord_n)[wash:, None], "reg")
    return out


def eval_metric(pred: np.ndarray, target: np.ndarray, kind: str) -> float:
    if kind == "reg":
        sd = float(np.std(target))
        if sd < 1e-12:
            return np.nan
        return float(np.sqrt(np.mean((pred - target) ** 2)) / sd)
    if kind == "r2":
        v = float(np.var(target))
        return float(max(0.0, 1.0 - np.mean((pred - target) ** 2) / v)) if v > 1e-12 else 0.0
    if kind == "bin":
        yb = target[:, 0].astype(int)
        pb = (pred[:, 0] > 0.5).astype(int)
        # Balanced accuracy
        acc0 = float((pb[yb == 0] == 0).mean()) if (yb == 0).any() else 0.0
        acc1 = float((pb[yb == 1] == 1).mean()) if (yb == 1).any() else 0.0
        return 0.5 * (acc0 + acc1)
    if kind == "mc3":
        yc = target.argmax(axis=1)
        pc = pred.argmax(axis=1)
        return float(np.mean([float((pc[yc == c] == c).mean()) for c in range(3) if (yc == c).any()]))
    raise ValueError(kind)


def digital_control_features(u_splits: list[np.ndarray], name: str, dim: int, wash: int, seed: int) -> list[np.ndarray]:
    """Generate causal digital baseline features matched to dim."""
    if name == "direct_linear":
        return [u[wash:, None] for u in u_splits]
    if name == "delay_line":
        if dim > wash + 1: raise ValueError("wash shorter than delay line")
        return [np.column_stack([np.roll(u, k) for k in range(dim)])[wash:] for u in u_splits]
    if name == "random_pred":
        rng = np.random.default_rng(seed + 511)
        return [rng.normal(size=(len(u) - wash, dim)) for u in u_splits]
    if name.startswith("esn"):
        # Parse optional spectral radius e.g. esn_0.85
        rho = float(name.split("_")[1]) if "_" in name else 0.85
        rng = np.random.default_rng(seed + 713)
        W = rng.normal(size=(dim, dim))
        ev = np.max(np.abs(np.linalg.eigvals(W)))
        W *= rho / max(ev, 1e-9)
        Win = rng.uniform(-1.0, 1.0, size=dim) * 0.8
        b = rng.uniform(-0.1, 0.1, size=dim)
        outs = []
        for u in u_splits:
            x = np.zeros((len(u), dim), dtype=float)
            s = np.zeros(dim, dtype=float)
            for t in range(len(u)):
                s = np.tanh(W @ s + Win * u[t] + b)
                x[t] = s
            outs.append(x[wash:])
        return outs
    raise ValueError(f"Unknown digital control: {name}")
