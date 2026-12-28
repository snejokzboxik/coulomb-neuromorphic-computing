"""Independent high-order curved 3D FEM validation (NGSolve/OpenCASCADE) for V0.2.

Builds the exact five-electrode vertical quadrupole trap from configs/v02.json,
solves Laplace's equation for all five unit-voltage basis potentials with either
an asymptotic Robin outer boundary (open-domain approximation) or a grounded
cylindrical housing (shell/shell30), and cross-checks against the published BEM
collocation solver on axial fields, 100 interior test points, azimuthal
harmonics, and downstream dynamics (equilibrium height, N=8 2T phase bit, and
N=8 causal reservoir capacity).

Temporary FEM spline grids are written to runs/fem_check/ (gitignored).
Compact numerical comparison tables are saved in data/v02/fem_*.csv.
"""
from __future__ import annotations

import csv
import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.ndimage import spline_filter

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src/v02"), str(ROOT / "experiments/v02")]

import ngsolve as ng
from netgen.occ import Cylinder, Glue, OCCGeometry, Pnt, Sphere, Z

from field import bem as bem_solve
from field import direct, load, potential
from field import field as spline_field
from responses import center, drive, evolve, initial, particles, pi, response, features
from memory import aligned, predict, score, targets

OUT = ROOT / "data/v02"
TMP = ROOT / "runs/fem_check"
ELEC_NAMES = ("rod0", "rod1", "rod2", "rod3", "cap")
DIRICHLET_OPEN = "|".join(ELEC_NAMES)
DIRICHLET_SHELL = "|".join(ELEC_NAMES + ("outer",))
Z_AXIAL = np.array([0.4, 0.8, 1.2, 2.0, 3.0, 4.0])
AXIAL_PTS = np.array([[0.01, 0.0, z] for z in Z_AXIAL])
RF_VEC = np.array([1.0, -1.0, 1.0, -1.0, 0.0])


def build_trap_geometry(inner_h: float, outer_r: float = 80.0, box: float = 0.0, rod_h_max: float = 0.85, cap_h_max: float = 0.60, core_r: float = 2.85, core_z0: float = 0.2, core_z1: float = 6.5):
    cfg = json.loads((ROOT / "configs/v02.json").read_text(encoding="utf-8"))
    g = cfg["geometry_mm"]
    a = g["axis_to_rod"]
    rr = g["rod_radius"]
    rb = g["rod_bottom"]
    rl = g["rod_length"]
    cr = g["cap_radius"]
    cb = g["cap_bottom"]
    ct = g["cap_top"]

    rods = []
    for i, (cx, cy) in enumerate(((a, 0.0), (0.0, a), (-a, 0.0), (0.0, -a))):
        rod = Cylinder(Pnt(cx, cy, rb), Z, r=rr, h=rl)
        rod.faces.name = f"rod{i}"
        rod.faces.maxh = rod_h_max
        rods.append(rod)

    cap = Cylinder(Pnt(0.0, 0.0, cb), Z, r=cr, h=ct - cb)
    cap.faces.name = "cap"
    cap.faces.maxh = cap_h_max

    # Inner high-resolution sampling cylinder cleanly separated from all conductors.
    core = Cylinder(Pnt(0.0, 0.0, core_z0), Z, r=core_r, h=core_z1 - core_z0)
    core.maxh = inner_h

    if box > 0:
        outer = Cylinder(Pnt(0.0, 0.0, -box), Z, r=box, h=2.0 * box)
        outer.faces.name = "outer"
    else:
        outer = Sphere(Pnt(0.0, 0.0, 2.0), outer_r)
        outer.faces.name = "outer"

    cut = rods[0] + rods[1] + rods[2] + rods[3] + cap
    outer_air = outer - core - cut
    air = Glue([core, outer_air])
    return OCCGeometry(air)


def solve_basis(order: int, inner_h: float, outer_r: float = 80.0, box: float = 0.0, outer_h: float = 16.0, rod_h: float = 0.85, cap_h: float = 0.60):
    t0 = time.perf_counter()
    geo = build_trap_geometry(inner_h=inner_h, outer_r=outer_r, box=box, rod_h_max=rod_h, cap_h_max=cap_h)
    with ng.TaskManager():
        mesh = ng.Mesh(geo.GenerateMesh(maxh=outer_h if box == 0 else min(outer_h, box * 0.25), grading=0.45))
        mesh.Curve(order)
        dir_names = DIRICHLET_SHELL if box > 0 else DIRICHLET_OPEN
        fes = ng.H1(mesh, order=order, dirichlet=dir_names)
        u, v = fes.TnT()
        bf = ng.BilinearForm(fes, symmetric=True, condense=True)
        bf += ng.grad(u) * ng.grad(v) * ng.dx
        if box == 0:
            bf += (1.0 / outer_r) * u * v * ng.ds("outer")
        pre = ng.Preconditioner(bf, "bddc")
        bf.Assemble()
        inv = ng.solvers.CGSolver(bf.mat, pre.mat, maxiter=800, tol=1e-12, printrates=False)

        gfus = []
        steps = []
        r = bf.mat.CreateVector()
        w = bf.mat.CreateVector()
        for name in ELEC_NAMES:
            gfu = ng.GridFunction(fes)
            gfu.Set(1.0, definedon=mesh.Boundaries(name))
            r.data = -bf.mat * gfu.vec
            r.data += bf.harmonic_extension_trans * r
            w.data = inv * r
            gfu.vec.data += w
            gfu.vec.data += bf.harmonic_extension * w
            gfu.vec.data += bf.inner_solve * r
            gfus.append(gfu)
            steps.append(inv.GetSteps())

        grads = [ng.grad(g) for g in gfus]
    dt = time.perf_counter() - t0
    return mesh, gfus, grads, {
        "order": order,
        "inner_h": inner_h,
        "outer_r": box if box > 0 else outer_r,
        "nelements": mesh.ne,
        "ndofs": fes.ndof,
        "solve_s": dt,
        "max_cg_steps": max(steps),
    }


def eval_basis_E(mesh, grads, pts: np.ndarray) -> np.ndarray:
    """Return E_k(x) with shape (M, 3, 5) in V/mm per unit volt on electrode k."""
    E = np.empty((len(pts), 3, 5), dtype=float)
    with ng.TaskManager():
        for i, (x, y, z) in enumerate(pts):
            mip = mesh(float(x), float(y), float(z))
            for k in range(5):
                gx, gy, gz = grads[k](mip)
                E[i, 0, k] = -gx
                E[i, 1, k] = -gy
                E[i, 2, k] = -gz
    return E


def eval_basis_V(mesh, gfus, pts: np.ndarray) -> np.ndarray:
    """Return phi_k(x) with shape (M, 5)."""
    V = np.empty((len(pts), 5), dtype=float)
    with ng.TaskManager():
        for i, (x, y, z) in enumerate(pts):
            mip = mesh(float(x), float(y), float(z))
            for k in range(5):
                V[i, k] = gfus[k](mip)
    return V


def eval_axial_Ez_cap(V_fn, z_arr: np.ndarray, dz: float = 0.05) -> np.ndarray:
    """Symmetric central difference of continuous potential for Ez_cap on axis."""
    pts = np.vstack([
        np.column_stack((np.zeros_like(z_arr), np.zeros_like(z_arr), z_arr + dz)),
        np.column_stack((np.zeros_like(z_arr), np.zeros_like(z_arr), z_arr - dz)),
    ])
    V = V_fn(pts)[:, 4]
    n = len(z_arr)
    return -(V[:n] - V[n:]) / (2.0 * dz)


def eval_axial_RF_curv(V_fn, z_arr: np.ndarray, d: float = 0.20) -> np.ndarray:
    """Symmetric 4-point potential stencil cancelling constant/dipole asymmetry."""
    z = z_arr
    o = np.zeros_like(z)
    p = np.full_like(z, d)
    pts = np.vstack([
        np.column_stack((p, o, z)),
        np.column_stack((-p, o, z)),
        np.column_stack((o, p, z)),
        np.column_stack((o, -p, z)),
    ])
    V = V_fn(pts) @ RF_VEC
    n = len(z)
    return (V[:n] + V[n:2*n] - V[2*n:3*n] - V[3*n:]) / (2.0 * d * d)


def build_spline_grid(mesh, gfus, step: float = 0.1):
    xy = np.arange(-round(2.9 / step), round(2.9 / step) + 1) * step
    z = np.arange(0.025, 6.51, step)
    X, Y, Zg = np.meshgrid(xy, xy, z, indexing="ij")
    pts = np.column_stack((X.ravel(), Y.ravel(), Zg.ravel()))
    V = eval_basis_V(mesh, gfus, pts).reshape(*X.shape, 5)
    C = np.stack([spline_filter(V[..., k]) for k in range(5)], axis=-1)
    return C, float(xy[0]), float(step)


def eval_2t_and_slip(G, A: float = 2343.75, hz: float = 55.0, steps: int = 128, k_slip: int = 60):
    """Prepare N=8 orbit on grid G, check 2T closure, and test phase-slip switching (matching slip.py)."""
    P = particles(8)
    x0 = initial(8, center(G, P, 260.0))
    # Settle for 400 cycles (matching phase.py / slip.py steady())
    y, s = evolve(G, P, x0, drive(400, A, hz), hz, steps)
    if s[0]:
        return dict(status=int(s[0]), rms_T=np.nan, rms_2T=np.nan, proj_hold=np.nan, proj_slip=np.nan, signal_norm=np.nan)
    q = y[-40:, :, :3]
    rms_T = float(np.sqrt(np.mean((q[1:] - q[:-1]) ** 2)))
    rms_2T = float(np.sqrt(np.mean((q[2:] - q[:-2]) ** 2)))

    base = features(y[-2:])["shape"]
    v = base[0] - base[1]
    sig_norm = float(np.linalg.norm(v))

    def run_switch(extra: int):
        S = drive(k_slip + 200, A, hz)
        mult = 1.0 + extra / k_slip
        S[:k_slip, 1] *= mult
        S[:k_slip, 0] *= mult ** 1.7
        z, ss = evolve(G, P, y[-2], S, hz, steps, samples=2)
        if ss[0]:
            return None, int(ss[0])
        w = features(z[1::2])["shape"]
        d = (w[-20::2] - w[-19::2]).mean(axis=0) * (-1.0)
        return d, 0

    d_hold, st0 = run_switch(0)
    d_slip, st1 = run_switch(1)
    if st0 or st1 or d_hold is None or d_slip is None:
        return dict(status=max(st0, st1), rms_T=rms_T, rms_2T=rms_2T, proj_hold=np.nan, proj_slip=np.nan, signal_norm=sig_norm)
    vv = float(np.dot(v, v))
    proj_hold = float(np.dot(d_hold, v) / vv) if vv > 0 else np.nan
    proj_slip = float(np.dot(d_slip, v) / vv) if vv > 0 else np.nan
    return dict(status=0, rms_T=rms_T, rms_2T=rms_2T, proj_hold=proj_hold, proj_slip=proj_slip, signal_norm=sig_norm)


def eval_rc_n8(G, seeds=range(5)):
    P = particles(8)
    rows = []
    for seed in seeds:
        seq = aligned(seed)
        lab = [targets(u) for u in seq]
        Z = []
        for u in seq:
            y, s = response(G, P, np.r_[np.zeros(100), u], mode="both", steps=48, A=2500.0, dc=260.0)
            if s[0]:
                raise RuntimeError(f"RC seed {seed} exited with status {s[0]}")
            Z.append(y[200:, :, :3].reshape(len(u) - 100, -1))
        rows.append(score(predict(Z, lab)[0], lab[-1])[:7])
    arr = np.array(rows, float)
    return arr.mean(axis=0), arr.std(axis=0, ddof=1)


def main():
    TMP.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)

    # 1. Convergence sweep (open Robin BC + grounded cylindrical housings)
    specs = [
        ("open_p2_h090_R80", 2, 0.90, 80.0, 0.0, 18.0, 0.95, 0.70),
        ("open_p3_h090_R80", 3, 0.90, 80.0, 0.0, 18.0, 0.95, 0.70),
        ("open_p3_h065_R40", 3, 0.65, 40.0, 0.0, 10.0, 0.70, 0.50),
        ("open_p3_h065_R80", 3, 0.65, 80.0, 0.0, 18.0, 0.70, 0.50),
        ("open_p3_h065_R120", 3, 0.65, 120.0, 0.0, 26.0, 0.70, 0.50),
        ("open_p4_h080_R120", 4, 0.80, 120.0, 0.0, 26.0, 0.80, 0.55),
        ("shell15_p3_h070", 3, 0.70, 0.0, 15.0, 4.0, 0.75, 0.50),
        ("shell30_p3_h075", 3, 0.75, 0.0, 30.0, 8.0, 0.80, 0.55),
    ]
    conv_rows = []
    cached = {}
    for name, order, inner_h, outer_r, box, outer_h, rod_h, cap_h in specs:
        print(f"[FEM] Solving {name} (p={order}, inner_h={inner_h}, R={outer_r or box}, box={box})...", flush=True)
        mesh, gfus, grads, meta = solve_basis(order, inner_h, outer_r=outer_r, box=box, outer_h=outer_h, rod_h=rod_h, cap_h=cap_h)
        vfn = lambda pts, m=mesh, g=gfus: eval_basis_V(m, g, pts)
        Ez = eval_axial_Ez_cap(vfn, Z_AXIAL)
        K = eval_axial_RF_curv(vfn, Z_AXIAL)
        print(f"  ne={meta['nelements']} ndof={meta['ndofs']} t={meta['solve_s']:.1f}s cg={meta['max_cg_steps']} Ez(1.2)={Ez[2]:.5f} K(1.2)={K[2]:.5f}", flush=True)
        for z, ez, k in zip(Z_AXIAL, Ez, K):
            conv_rows.append([name, order, inner_h, meta["outer_r"], meta["nelements"], meta["ndofs"], f"{meta['solve_s']:.2f}", z, ez, k])
        if name in ("open_p4_h080_R120", "shell15_p3_h070", "shell30_p3_h075"):
            cached[name] = (mesh, gfus, grads, meta)

    with open(OUT / "fem_convergence.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["case", "order", "inner_h_mm", "R_out_mm", "nelements", "ndofs", "solve_s", "z_mm", "Ez_cap_per_mm", "RF_curvature_mm-2"])
        w.writerows(conv_rows)

    # 2. Direct FEM vs BEM comparison
    print("[FEM] Comparing best open FEM (open_p4_h080_R120) and housings against BEM...", flush=True)
    bem_nom = np.load(OUT / "nominal.npz")
    p_nom, q_nom = bem_nom["p"], bem_nom["q"]
    p_fine, q_fine = bem_solve(n=14)
    p_sh15, q_sh15 = bem_solve(n=8, box=15)
    p_sh30, q_sh30 = bem_solve(n=8, box=30)

    vs_rows = []
    # Axial comparison using identical symmetric potential stencils on both FEM and BEM
    for fem_name, bem_label, pb, qb in [
        ("open_p4_h080_R120", "bem_nominal", p_nom, q_nom),
        ("open_p4_h080_R120", "bem_fine", p_fine, q_fine),
        ("shell15_p3_h070", "bem_shell15", p_sh15, q_sh15),
        ("shell30_p3_h075", "bem_shell30", p_sh30, q_sh30),
    ]:
        mesh, gfus, grads, _ = cached[fem_name]
        vfn_f = lambda pts, m=mesh, g=gfus: eval_basis_V(m, g, pts)
        vfn_b = lambda pts, p=pb, q=qb: potential(pts, p, q)
        Ezf = eval_axial_Ez_cap(vfn_f, Z_AXIAL)
        Ezb = eval_axial_Ez_cap(vfn_b, Z_AXIAL)
        Kf = eval_axial_RF_curv(vfn_f, Z_AXIAL)
        Kb = eval_axial_RF_curv(vfn_b, Z_AXIAL)
        for z, ezf, ezb, kf, kb in zip(Z_AXIAL, Ezf, Ezb, Kf, Kb):
            vs_rows.append(["axial", fem_name, bem_label, "Ez_cap", z, ezf, ezb, abs(ezf - ezb), 100.0 * abs(ezf - ezb) / max(abs(ezf), 1e-12)])
            vs_rows.append(["axial", fem_name, bem_label, "RF_curv", z, kf, kb, abs(kf - kb), 100.0 * abs(kf - kb) / max(abs(kf), 1e-12)])

    # 100 interior test points (same seed 14 as check_field.py)
    rng = np.random.default_rng(14)
    X100 = rng.uniform([-0.9, -0.9, 0.5], [0.9, 0.9, 3.5], (100, 3))
    mesh_best, gfus_best, grads_best, _ = cached["open_p4_h080_R120"]
    Ef100 = eval_basis_E(mesh_best, grads_best, X100)
    for bem_label, pb, qb in [("bem_nominal", p_nom, q_nom), ("bem_fine", p_fine, q_fine)]:
        Eb100 = direct(X100, pb, qb)
        for ch_name, U in [("RF", RF_VEC), ("cap", np.eye(5)[4]), ("dipole", np.array([1.0, 0.0, -1.0, 0.0, 0.0]))]:
            ef = Ef100 @ U
            eb = Eb100 @ U
            dabs = np.linalg.norm(ef - eb, axis=1)
            fnorm = np.linalg.norm(ef, axis=1)
            drel = 100.0 * dabs / np.maximum(fnorm, 1e-12)
            vs_rows.append(["interior100_mean", "open_p4_h080_R120", bem_label, ch_name, "", float(fnorm.mean()), float(np.linalg.norm(eb, axis=1).mean()), float(dabs.mean()), float(drel.mean())])
            vs_rows.append(["interior100_max", "open_p4_h080_R120", bem_label, ch_name, "", float(fnorm.max()), float(np.linalg.norm(eb, axis=1).max()), float(dabs.max()), float(drel.max())])

    with open(OUT / "fem_vs_bem.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["kind", "fem_case", "bem_case", "channel", "z_mm", "fem_val", "bem_val", "abs_diff", "rel_diff_pct"])
        w.writerows(vs_rows)

    # 3. Azimuthal harmonics
    print("[FEM] Computing azimuthal harmonics...", flush=True)
    phi = np.arange(256) * 2.0 * pi / 256.0
    harm_rows = []
    for z in (0.6, 1.74, 3.0):
        for r in (0.25, 0.75, 1.5, 2.25):
            pts = np.stack([r * np.cos(phi), r * np.sin(phi), np.full_like(phi, z)], axis=1)
            Vf = eval_basis_V(mesh_best, gfus_best, pts) @ RF_VEC
            Vb = potential(pts, p_nom, q_nom) @ RF_VEC
            cf = np.abs(np.fft.rfft(Vf)) / 128.0
            cb = np.abs(np.fft.rfft(Vb)) / 128.0
            hyp = (r / 3.1) ** 2
            harm_rows.append([
                z, r,
                cf[2], cb[2], 100.0 * abs(cf[2] - cb[2]) / cf[2],
                cf[6] / cf[2], cb[6] / cb[2],
                cf[10] / cf[2],
                cf[2] / hyp, cb[2] / hyp,
            ])
    with open(OUT / "fem_harmonics.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["z_mm", "r_mm", "c2_fem", "c2_bem", "c2_rel_diff_pct", "c6_over_c2_fem", "c6_over_c2_bem", "c10_over_c2_fem", "c2_over_hyp_fem", "c2_over_hyp_bem"])
        w.writerows(harm_rows)

    if "--skip-dynamics" in sys.argv and (OUT / "fem_dynamics.csv").exists():
        print("[FEM] Skipping dynamics (fem_dynamics.csv already exists). Done!", flush=True)
        return

    # 4. Downstream dynamics on FEM spline grid (stored temporarily in runs/fem_check/)
    print("[FEM] Sampling spline grid for downstream dynamics check...", flush=True)
    C_fem, o_fem, h_fem = build_spline_grid(mesh_best, gfus_best, step=0.1)
    np.savez(TMP / "fem_open_p4.npz", C=C_fem, o=o_fem, h=h_fem)
    G_fem = (C_fem, o_fem, h_fem)
    G_bem = load("nominal")

    # Sanity check spline vs direct FEM on X100
    ef_spl = np.array([spline_field(*x, RF_VEC, G_fem) for x in X100])
    spl_err = np.linalg.norm(ef_spl - (Ef100 @ RF_VEC), axis=1)
    print(f"  FEM spline vs exact FEM (100 pts, RF): mean={spl_err.mean():.3e} max={spl_err.max():.3e} V/mm", flush=True)

    P1 = particles(1)
    z0_bem = float(center(G_bem, P1, 260.0))
    z0_fem = float(center(G_fem, P1, 260.0))
    dyn_rows = [
        ["equilibrium_z0", "mm", "DC=260V, N=1", z0_bem, z0_fem, abs(z0_fem - z0_bem), 100.0 * abs(z0_fem - z0_bem) / z0_bem],
        ["fem_spline_err_rf_mean", "V/mm", "100 pts", 0.0, float(spl_err.mean()), float(spl_err.mean()), np.nan],
        ["fem_spline_err_rf_max", "V/mm", "100 pts", 0.0, float(spl_err.max()), float(spl_err.max()), np.nan],
    ]

    print("[FEM] Running N=8 2T phase-slip check in BEM vs FEM...", flush=True)
    t_bem = eval_2t_and_slip(G_bem, A=2343.75)
    t_fem = eval_2t_and_slip(G_fem, A=2343.75)
    print("  2T @ 2343.75V BEM:", t_bem, flush=True)
    print("  2T @ 2343.75V FEM:", t_fem, flush=True)
    for k in ("rms_T", "rms_2T", "signal_norm", "proj_hold", "proj_slip"):
        bv, fv = t_bem[k], t_fem[k]
        dyn_rows.append([f"2T_{k}", "mm_or_norm", "N=8, 55Hz, 2343.75V", bv, fv, abs(fv - bv), np.nan if abs(bv) < 1e-12 else 100.0 * abs(fv - bv) / abs(bv)])

    # Check if 2T band shifted by a few volts
    if not (np.isfinite(t_fem["proj_slip"]) and t_fem["proj_slip"] < -0.8):
        print("  Sweeping A for FEM 2T branch...", flush=True)
        for A_try in (2325.0, 2337.5, 2350.0, 2362.5, 2375.0, 2387.5, 2400.0):
            tf = eval_2t_and_slip(G_fem, A=A_try)
            print(f"    A={A_try}: {tf}", flush=True)
            if np.isfinite(tf["proj_slip"]) and tf["proj_slip"] < -0.8:
                for k in ("rms_T", "rms_2T", "signal_norm", "proj_hold", "proj_slip"):
                    dyn_rows.append([f"2T_retuned_{k}", "mm_or_norm", f"N=8, 55Hz, FEM@{A_try}V", t_bem[k], tf[k], abs(tf[k] - t_bem[k]), np.nan])
                break

    print("[FEM] Running N=8 causal reservoir (5 seeds) in BEM vs FEM...", flush=True)
    rc_bem_m, rc_bem_s = eval_rc_n8(G_bem)
    rc_fem_m, rc_fem_s = eval_rc_n8(G_fem)
    names_rc = ("MC10", "IPC2", "XOR", "parity", "N2", "N5", "N10")
    for i, nm in enumerate(names_rc):
        print(f"  RC {nm}: BEM={rc_bem_m[i]:.4f}±{rc_bem_s[i]:.4f}  FEM={rc_fem_m[i]:.4f}±{rc_fem_s[i]:.4f}", flush=True)
        dyn_rows.append([f"rc_{nm}", "score", "N=8, 2500V, 80Hz, 5 seeds", rc_bem_m[i], rc_fem_m[i], abs(rc_fem_m[i] - rc_bem_m[i]), 100.0 * abs(rc_fem_m[i] - rc_bem_m[i]) / max(abs(rc_bem_m[i]), 1e-12)])

    with open(OUT / "fem_dynamics.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["metric", "unit", "condition", "bem", "fem", "abs_diff", "rel_diff_pct"])
        w.writerows(dyn_rows)

    print("[FEM] Done! Saved fem_convergence.csv, fem_vs_bem.csv, fem_harmonics.csv, fem_dynamics.csv.", flush=True)


if __name__ == "__main__":
    main()
