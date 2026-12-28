"""Locally edge-refined high-order curved 3D FEM validation (NGSolve/OpenCASCADE).

Adds tight circular-edge refinement (35 um on the end-cap top rim at z = 0, r = 1.4 mm;
50 um on rod end rims) and a dense active-region cylinder (r = 2.0 mm, z in [0.3, 4.2] mm)
to verify whether corner/edge field singularities shift interior fields or axial curvature
relative to open_p4_h080_R120 and BEM fine (5864 panels).
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src/v02"), str(ROOT / "experiments/v02")]

import ngsolve as ng
from netgen.occ import Cylinder, Glue, OCCGeometry, Pnt, Sphere, Z

from fem_validate import (
    DIRICHLET_OPEN,
    ELEC_NAMES,
    RF_VEC,
    Z_AXIAL,
    eval_axial_Ez_cap,
    eval_axial_RF_curv,
    eval_basis_E,
    eval_basis_V,
)
from field import bem as bem_solve
from field import direct, potential

OUT = ROOT / "data/v02"


def build_edge_refined_geo(
    cap_edge_h: float = 0.04,
    rod_edge_h: float = 0.06,
    inner_h: float = 0.35,
    outer_r: float = 120.0,
):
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
        rod.faces.maxh = 0.70
        for edge in rod.edges:
            if edge.center.z < rb + 0.05 or edge.center.z > rb + rl - 0.05:
                edge.maxh = rod_edge_h
        rods.append(rod)

    cap = Cylinder(Pnt(0.0, 0.0, cb), Z, r=cr, h=ct - cb)
    cap.faces.name = "cap"
    cap.faces.maxh = 0.40
    for edge in cap.edges:
        if edge.center.z > ct - 0.05:
            edge.maxh = cap_edge_h
        elif edge.center.z < cb + 0.05:
            edge.maxh = cap_edge_h * 2.0

    # Dense inner cylinder covering the entire particle trajectory region.
    core = Cylinder(Pnt(0.0, 0.0, 0.25), Z, r=2.0, h=4.0)
    core.maxh = inner_h

    outer = Sphere(Pnt(0.0, 0.0, 2.0), outer_r)
    outer.faces.name = "outer"

    cut = rods[0] + rods[1] + rods[2] + rods[3] + cap
    outer_air = outer - core - cut
    return OCCGeometry(Glue([core, outer_air]))


def solve_edge(order: int, cap_edge_h: float, rod_edge_h: float, inner_h: float, outer_r: float = 120.0, max_ndof: int = 1_650_000):
    t0 = time.perf_counter()
    geo = build_edge_refined_geo(cap_edge_h=cap_edge_h, rod_edge_h=rod_edge_h, inner_h=inner_h, outer_r=outer_r)
    with ng.TaskManager():
        mesh = ng.Mesh(geo.GenerateMesh(maxh=26.0, grading=0.50))
        mesh.Curve(order)
        fes = ng.H1(mesh, order=order, dirichlet=DIRICHLET_OPEN)
        if fes.ndof > max_ndof:
            return None, None, None, {
                "order": order, "nelements": mesh.ne, "ndofs": fes.ndof,
                "cap_edge_h": cap_edge_h, "rod_edge_h": rod_edge_h, "inner_h": inner_h,
                "skipped": True,
            }
        u, v = fes.TnT()
        bf = ng.BilinearForm(fes, symmetric=True, condense=True)
        bf += ng.grad(u) * ng.grad(v) * ng.dx + (1.0 / outer_r) * u * v * ng.ds("outer")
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
    return mesh, gfus, grads, {
        "order": order, "nelements": mesh.ne, "ndofs": fes.ndof,
        "solve_s": time.perf_counter() - t0, "max_cg_steps": max(steps),
        "cap_edge_h": cap_edge_h, "rod_edge_h": rod_edge_h, "inner_h": inner_h,
        "skipped": False,
    }


def main():
    # Compute BEM fine for direct comparison
    p_fine, q_fine = bem_solve(n=14)
    # Previous open_p4_h080_R120 axial values from fem_convergence.csv
    with open(OUT / "fem_convergence.csv", encoding="utf-8") as f:
        prev = {(r["case"], float(r["z_mm"])): r for r in csv.DictReader(f)}

    rng = np.random.default_rng(14)
    X100 = rng.uniform([-0.9, -0.9, 0.5], [0.9, 0.9, 3.5], (100, 3))
    Eb100 = direct(X100, p_fine, q_fine)
    Ezb_ax = eval_axial_Ez_cap(lambda pts: potential(pts, p_fine, q_fine), Z_AXIAL)
    Kb_ax = eval_axial_RF_curv(lambda pts: potential(pts, p_fine, q_fine), Z_AXIAL)

    rows = []
    # Run tight edge refinement at p = 3 first (fits comfortably in 15.4 GB RAM)
    configs = [
        ("edge_p3_35um_inner035", 3, 0.035, 0.055, 0.35),
        ("edge_p3_25um_inner030", 3, 0.025, 0.045, 0.30),
        ("edge_p4_60um_inner055", 4, 0.060, 0.085, 0.55),
    ]
    for label, order, ceh, reh, ih in configs:
        print(f"[EDGE] {label} (p={order}, cap_edge={ceh*1000:.0f}um, rod_edge={reh*1000:.0f}um, inner={ih*1000:.0f}um)...", flush=True)
        mesh, gfus, grads, meta = solve_edge(order, ceh, reh, ih)
        if meta["skipped"]:
            print(f"  SKIPPED: ne={meta['nelements']} ndof={meta['ndofs']} > safety limit", flush=True)
            continue
        print(f"  ne={meta['nelements']} ndof={meta['ndofs']} t={meta['solve_s']:.1f}s cg={meta['max_cg_steps']}", flush=True)
        vfn = lambda pts, m=mesh, g=gfus: eval_basis_V(m, g, pts)
        Ez = eval_axial_Ez_cap(vfn, Z_AXIAL)
        K = eval_axial_RF_curv(vfn, Z_AXIAL)
        for z, ez, k, ezb, kb in zip(Z_AXIAL, Ez, K, Ezb_ax, Kb_ax):
            p_ez = float(prev[("open_p4_h080_R120", float(z))]["Ez_cap_per_mm"])
            p_k = float(prev[("open_p4_h080_R120", float(z))]["RF_curvature_mm-2"])
            rows.append([
                label, order, int(ceh * 1000), int(reh * 1000), int(ih * 1000),
                meta["nelements"], meta["ndofs"], f"{meta['solve_s']:.1f}",
                "axial_Ez_cap", z, ez, p_ez, ezb,
                100.0 * abs(ez - p_ez) / abs(ez),
                100.0 * abs(ez - ezb) / abs(ez),
            ])
            rows.append([
                label, order, int(ceh * 1000), int(reh * 1000), int(ih * 1000),
                meta["nelements"], meta["ndofs"], f"{meta['solve_s']:.1f}",
                "axial_RF_curv", z, k, p_k, kb,
                100.0 * abs(k - p_k) / abs(k),
                100.0 * abs(k - kb) / abs(k),
            ])
        Ef100 = eval_basis_E(mesh, grads, X100)
        for ch_name, U in [("cap", np.eye(5)[4]), ("dipole", np.array([1.0, 0.0, -1.0, 0.0, 0.0])), ("RF", RF_VEC)]:
            ef = Ef100 @ U
            eb = Eb100 @ U
            rel = 100.0 * np.linalg.norm(ef - eb, axis=1) / np.maximum(np.linalg.norm(ef, axis=1), 1e-12)
            rows.append([
                label, order, int(ceh * 1000), int(reh * 1000), int(ih * 1000),
                meta["nelements"], meta["ndofs"], f"{meta['solve_s']:.1f}",
                f"int100_{ch_name}", "", float(rel.mean()), float(rel.max()), np.nan, np.nan, float(rel.mean()),
            ])
            print(f"  100pts {ch_name:>6}: mean_vs_BEM_fine={rel.mean():.3f}% max={rel.max():.3f}%", flush=True)
        print(f"  z=0.4mm Ez={Ez[0]:.5f} (prev_p4={float(prev[('open_p4_h080_R120', 0.4)]['Ez_cap_per_mm']):.5f}, bem_fine={Ezb_ax[0]:.5f})", flush=True)
        print(f"  z=1.2mm Ez={Ez[2]:.5f} K={K[2]:.5f} (prev_p4 K={float(prev[('open_p4_h080_R120', 1.2)]['RF_curvature_mm-2']):.5f}, bem_fine K={Kb_ax[2]:.5f})", flush=True)

    with open(OUT / "fem_edge_refined.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "case", "order", "cap_edge_um", "rod_edge_um", "inner_um",
            "nelements", "ndofs", "solve_s", "metric", "z_mm",
            "edge_val_or_mean_pct", "prev_p4_or_max_pct", "bem_fine_val",
            "diff_vs_prev_p4_pct", "diff_vs_bem_fine_pct",
        ])
        w.writerows(rows)
    print("[EDGE] Saved data/v02/fem_edge_refined.csv", flush=True)


if __name__ == "__main__":
    main()
