"""Generate Physical Review style validation figure 14: NGSolve 3D FEM vs BEM."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/v02"
FIG = ROOT / "figures/v02"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "axes.prop_cycle": plt.cycler(color=["#1e5a83", "#b6411e", "#16816a", "#755a89", "#8d7430"]),
})


def rd(name):
    with open(OUT / f"{name}.csv", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.6, 2.75), layout="constrained")
    for j, ax in enumerate((a, b, c)):
        ax.text(-0.10, 1.05, chr(97 + j), weight="bold", transform=ax.transAxes)

    # Panel (a): Convergence at z = 1.2 mm (BEM panels vs FEM p-refinement)
    bem_rows = [r for r in rd("bem") if float(r["z_mm"]) == 1.2 and r["case"] in ("low", "medium", "nominal", "fine")]
    bem_ez = [float(r["Ez_cap_per_mm"]) for r in bem_rows]
    bem_k = [float(r["RF_curvature_mm-2"]) for r in bem_rows]

    fem_cases = [
        ("open_p2_h090_R80", "p2"),
        ("open_p3_h090_R80", "p3"),
        ("open_p3_h065_R80", "p3*"),
        ("open_p4_h080_R120", "p4"),
    ]
    fconv = {(r["case"], float(r["z_mm"])): r for r in rd("fem_convergence")}
    fem_ez = [float(fconv[(k, 1.2)]["Ez_cap_per_mm"]) for k, _ in fem_cases]
    fem_k = [float(fconv[(k, 1.2)]["RF_curvature_mm-2"]) for k, _ in fem_cases]

    x_b = np.arange(len(bem_rows))
    x_f = np.arange(len(fem_cases))
    a.plot(x_b, bem_ez, "o-", color="#1e5a83", label="BEM $E_z$ (cap)")
    a.plot(x_f, fem_ez, "s--", color="#b6411e", label="FEM $E_z$ (cap)")
    a.plot(x_b, bem_k, "^-", color="#16816a", label="BEM $K_{\\mathrm{RF}}$")
    a.plot(x_f, fem_k, "d--", color="#755a89", label="FEM $K_{\\mathrm{RF}}$")
    a.set_xticks(range(4), ["low/p2", "med/p3", "nom/p3*", "fine/p4"], fontsize=7.5)
    a.set(xlabel="Discretization (BEM / FEM)", ylabel="Value at z = 1.2 mm", title="Field convergence", ylim=(0.08, 0.34))
    a.legend(fontsize=6.5, ncol=2, loc="center right", frameon=False)

    # Panel (b): Interior 100-point relative field difference vs bem_fine & edge-refined FEM
    vs = rd("fem_vs_bem")
    er = rd("fem_edge_refined")
    chans = ["cap", "dipole", "RF"]
    labels = ["Cap", "Dipole", "RF"]
    x = np.arange(len(chans))
    w = 0.25
    for i, (lab, col, vals) in enumerate([
        ("p=4 vs fine (mean)", "#1e5a83", [float(next(r["rel_diff_pct"] for r in vs if r["kind"] == "interior100_mean" and r["bem_case"] == "bem_fine" and r["channel"] == ch)) for ch in chans]),
        ("edge 25 µm (mean)", "#16816a", [float(next(r["edge_val_or_mean_pct"] for r in er if r["case"] == "edge_p3_25um_inner030" and r["metric"] == f"int100_{ch}")) for ch in chans]),
        ("edge 25 µm (max)", "#b6411e", [float(next(r["prev_p4_or_max_pct"] for r in er if r["case"] == "edge_p3_25um_inner030" and r["metric"] == f"int100_{ch}")) for ch in chans]),
    ]):
        b.bar(x + (i - 1) * w, vals, width=w * 0.92, label=lab, color=col)
    b.set_xticks(x, labels)
    b.set(ylabel="|ΔE| / |E| (%)", title="Interior pts vs BEM fine", ylim=(0, 1.15))
    b.legend(fontsize=6.3, frameon=False)

    # Panel (c): Downstream physics comparison (BEM vs FEM)
    dyn = {r["metric"]: r for r in rd("fem_dynamics")}
    metrics = ["rc_MC10", "rc_IPC2", "rc_XOR", "rc_N10"]
    mlab = ["MC₁₀", "IPC₂", "XOR", "NARMA10"]
    bem_v = [float(dyn[m]["bem"]) for m in metrics]
    fem_v = [float(dyn[m]["fem"]) for m in metrics]
    xm = np.arange(len(metrics))
    c.bar(xm - 0.19, bem_v, width=0.36, color="#1e5a83", label="BEM nominal")
    c.bar(xm + 0.19, fem_v, width=0.36, color="#b6411e", label="FEM p=4")
    c.set_xticks(xm, mlab, fontsize=7.5)
    c.set(ylabel="Score (N = 8, 5 seeds)", title="Downstream physics", ylim=(0, 6.8))
    c.legend(fontsize=6.8, frameon=False, loc="upper right")
    z0_b = float(dyn["equilibrium_z0"]["bem"])
    z0_f = float(dyn["equilibrium_z0"]["fem"])
    slip_f = float(dyn["2T_proj_slip"]["fem"])
    c.text(
        0.97, 0.72,
        f"$z_0$: {z0_b:.3f} / {z0_f:.3f} mm\n2T slip: {slip_f:.3f}",
        transform=c.transAxes, ha="right", va="top", fontsize=6.7,
        bbox=dict(boxstyle="round,pad=0.25", fc="#f7f9fb", ec="#cbd5e1"),
    )

    for ext in ("png", "svg", "pdf"):
        plt.savefig(FIG / f"14_fem_validation.{ext}", dpi=220, bbox_inches="tight")
    plt.close()
    print("Saved figures/v02/14_fem_validation.{png,svg,pdf}")


if __name__ == "__main__":
    main()
