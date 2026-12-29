"""Generate all 8 Physical Review-style V0.4 multi-panel figures purely from data/v04/*.csv."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/v04"
FIG = ROOT / "figures/v04"

# Colorblind-safe Physical Review palette
C_BLUE = "#0072B2"
C_VERM = "#D55E00"
C_TEAL = "#009E73"
C_ORNG = "#E69F00"
C_PURP = "#CC79A7"
C_SKY = "#56B4E9"
C_GRAY = "#64748b"
C_DARK = "#1e293b"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.0,
    "axes.titlesize": 8.8,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "legend.fontsize": 6.3,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
})


def _read(name: str) -> list[dict]:
    with (DATA / f"{name}.csv").open(newline="", encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


def _save(name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        plt.savefig(FIG / f"{name}.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight")
    plt.close()


def _tag(ax, idx: int, x: float = -0.14, y: float = 1.06) -> None:
    ax.text(x, y, f"({chr(97 + idx)})", fontweight="bold", fontsize=8.5, transform=ax.transAxes)


def fig01_literature() -> None:
    rows = _read("literature_platforms")
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.6, 3.0), layout="constrained")
    _tag(a, 0)
    _tag(b, 1)

    colors = {"Hardware": C_BLUE, "Experiment": C_TEAL, "Simulation": C_VERM}
    for r in rows:
        is_this = "this" in r["platform"]
        mk = "*" if is_this else "o"
        sz = 120 if is_this else 48
        col = C_DARK if is_this else colors.get(r["media"], C_GRAY)
        a.scatter(float(r["timescale_s"]), float(r["nodes_eff"]), s=sz, marker=mk, color=col, edgecolor="white", linewidth=0.5, zorder=4 if is_this else 3)
        short = r["platform"].replace(" (this)", "")
        dx, dy, ha = 1.15, 1.06, "left"
        if "MEMS delay" in short:
            dy, ha = 0.72, "center"
        elif "Photonic" in short:
            dx, dy = 1.25, 0.75
        elif "Image-driven" in short:
            dx, dy, ha = 0.80, 1.20, "right"
        elif "Hybrid RF" in short:
            dx, dy, ha = 0.82, 0.68, "right"
        elif "RF Coulomb" in short:
            dx, dy, ha = 1.32, 0.88, "left"
        elif "Duffing" in short:
            dx, dy, ha = 0.82, 1.28, "right"
        elif "Trapped-ion" in short:
            dx, dy, ha = 1.20, 1.18, "left"
        a.text(float(r["timescale_s"]) * dx, float(r["nodes_eff"]) * dy, short, fontsize=5.5, ha=ha, color=C_DARK if is_this else "#334155")

    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xlim(3e-7, 12.0)
    a.set_ylim(7, 1100)
    a.set(xlabel="Characteristic timescale (s)", ylabel="Effective nodes / readouts", title="Physical RC platform landscape")
    for lbl, col in [("Experiment / HW", C_TEAL), ("Simulation", C_VERM), ("V0.4 study", C_DARK)]:
        a.scatter([], [], color=col, marker="*" if "V0.4" in lbl else "o", s=50 if "V0.4" in lbl else 32, label=lbl)
    a.legend(frameon=False, loc="upper right", fontsize=5.9)

    # Panel b: Domain coverage count
    years = np.array([int(r["year"]) for r in rows])
    y_bins = [2011, 2016, 2020, 2024, 2027]
    labels = ["2011–15", "2016–19", "2020–23", "2024–26"]
    hw_c = [sum(1 for r in rows if y0 <= int(r["year"]) < y1 and r["media"] in ("Hardware", "Experiment")) for y0, y1 in zip(y_bins[:-1], y_bins[1:])]
    sim_c = [sum(1 for r in rows if y0 <= int(r["year"]) < y1 and r["media"] == "Simulation") for y0, y1 in zip(y_bins[:-1], y_bins[1:])]
    x = np.arange(len(labels))
    b.bar(x, hw_c, width=0.58, color=C_TEAL, label="Experiment / HW")
    b.bar(x, sim_c, width=0.58, bottom=hw_c, color=C_VERM, label="Simulation")
    b.set_xticks(x, labels)
    b.set_ylim(0, max(h + s for h, s in zip(hw_c, sim_c)) + 1.5)
    b.set(xlabel="Publication period", ylabel="Key curated primary sources", title="Chronology of cited baselines")
    b.legend(frameon=False, loc="upper left")
    _save("01_literature_map")


def fig02_audit() -> None:
    conv = _read("integrator_conv")
    dop = _read("dop853_verify")
    chk = _read("audit_checks")
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(8.2, 2.75), layout="constrained")
    for j, ax in enumerate((a, b, c)):
        _tag(ax, j)

    # Panel a: Integrator convergence RMS error vs step count
    for n, col, mk in [(1, C_GRAY, "o"), (2, C_BLUE, "s"), (4, C_TEAL, "^"), (8, C_VERM, "D")]:
        sub = [r for r in conv if int(r["N"]) == n and int(r["steps"]) < 256]
        hs = [int(r["steps"]) for r in sub]
        er = [max(float(r["rms_pos_err_um"]), 1e-6) for r in sub]
        a.loglog(hs, er, marker=mk, color=col, lw=1.4, ms=4.2, label=f"$N={n}$")
    h_ref = np.array([32.0, 128.0])
    a.loglog(h_ref, 0.35 * (h_ref / 32.0) ** (-2), "--", color=C_DARK, lw=0.9, label=r"$O(h^{-2})$")
    a.set(xlabel="Steps per RF cycle", ylabel=r"RMS position error ($\mu$m)", title="Time-step convergence")
    a.legend(frameon=False, loc="lower left", ncol=2, fontsize=5.8)

    # Panel b: DOP853 cross-check
    ns = [1, 2, 4, 8]
    x = np.arange(len(ns))
    rms40 = [float(next(r for r in dop if int(r["N"]) == n and int(r["cycles"]) == 40)["rms_pos_diff_um"]) for n in ns]
    max40 = [float(next(r for r in dop if int(r["N"]) == n and int(r["cycles"]) == 40)["max_pos_diff_um"]) for n in ns]
    b.bar(x - 0.18, rms40, width=0.34, color=C_BLUE, label="RMS diff")
    b.bar(x + 0.18, max40, width=0.34, color=C_VERM, label="Max diff")
    b.set_xticks(x, [f"$N={n}$" for n in ns])
    b.set_ylim(0, max(max40) * 1.28)
    b.set(ylabel=r"Diff. vs DOP853 ($\mu$m)", title="Independent ODE cross-check")
    b.legend(frameon=False, loc="upper left")

    # Panel c: Finite-sample IPC inflation on pure random noise features
    dims = [3, 6, 12, 24]
    raw_v, corr_v = [], []
    for d in dims:
        row = next(r for r in chk if r["check"] == f"ipc_null_inflation_D{d}")
        raw_v.append(float(row["value"]))
        corr_v.append(float(row["expected"]))
    xd = np.arange(len(dims))
    c.bar(xd - 0.18, raw_v, width=0.34, color=C_ORNG, label="Raw clip(0)")
    c.bar(xd + 0.18, corr_v, width=0.34, color=C_TEAL, label="Surrogate corr.")
    c.set_xticks(xd, [f"$D={d}$" for d in dims])
    c.set_ylim(0, max(raw_v) * 1.28 + 0.05)
    c.set(ylabel="IPC on random noise", title="Finite-sample bias control")
    c.legend(frameon=False, loc="upper left")
    _save("02_audit_validation")


def fig03_memory() -> None:
    mem = _read("memory_readouts")
    lags = _read("memory_lags")
    virt = _read("memory_virtual")
    fade = _read("memory_fading")
    fig, axes = plt.subplots(2, 2, figsize=(7.9, 5.4), layout="constrained")
    a, b, c, d = axes.flat
    for j, ax in enumerate((a, b, c, d)):
        _tag(ax, j)

    # Panel a: IPC decomposition by readout (N=8, combined, 296 K, 0.5 um)
    rlist = ["com", "coords_k6", "coords", "internal", "moments", "shape9", "velocity", "multi4"]
    rlabs = ["COM", "PCA-6", "coords", "internal", "mom-6", "shape-9", "vel.", "multi-4"]
    x = np.arange(len(rlist))
    def _mean(rn, key):
        vs = [float(r[key]) for r in mem if int(r["N"]) == 8 and r["encoding"] == "combined" and float(r["temp_K"]) == 296.0 and r["readout"] == rn and r["status"] == "0"]
        return float(np.mean(vs)) if vs else 0.0
    m1 = np.array([_mean(rn, "MC_lin_corr") for rn in rlist])
    m2 = np.array([_mean(rn, "MC_quad_corr") for rn in rlist])
    mc = np.array([_mean(rn, "MC_cross_corr") for rn in rlist])
    m3 = np.array([_mean(rn, "IPC_deg3_corr") for rn in rlist])
    a.bar(x, m1, width=0.62, color=C_BLUE, label="Linear (deg 1)")
    a.bar(x, m2, width=0.62, bottom=m1, color=C_TEAL, label="Quad (deg 2)")
    a.bar(x, mc, width=0.62, bottom=m1 + m2, color=C_ORNG, label="Cross (deg 2)")
    a.bar(x, m3, width=0.62, bottom=m1 + m2 + mc, color=C_VERM, label="Cubic (deg 3)")
    a.set_xticks(x, rlabs, rotation=24, ha="right", fontsize=6.6)
    a.set(ylabel="Truncated IPC (corr.)", title="$N=8$ readout decomposition (296 K)")
    a.legend(frameon=False, loc="upper left", ncol=2, fontsize=5.8)

    # Panel b: Lag decay curves R^2(k) across N=1,2,4,8 (coords, combined)
    for n, col, mk in [(1, C_GRAY, "o"), (2, C_BLUE, "s"), (4, C_TEAL, "^"), (8, C_VERM, "D")]:
        ks = np.arange(0, 13)
        ys = [np.mean([float(r["r2_corr"]) for r in lags if int(r["N"]) == n and r["readout"] == "coords" and int(r["lag"]) == k]) for k in ks]
        b.plot(ks, ys, marker=mk, color=col, lw=1.4, ms=3.8, label=f"$N={n}$ ($3N={3*n}$)")
    b.set(xlabel="Delay $k$ (RF cycles)", ylabel=r"Test $R^2(k)$", title="Memory decay across $N$ (coords)", ylim=(-0.03, 1.08))
    b.legend(frameon=False, loc="upper right", fontsize=6.0)

    # Panel c: Virtual nodes vs spatial nodes
    cats = ["N=1\ncoords\n(D=3)", "N=1\nvirt-4\n(D=12)", "N=1\nvirt-8\n(D=24)", "N=4\ncoords\n(D=12)", "N=8\ncoords\n(D=24)"]
    vals_lin = [
        np.mean([float(r["MC_lin_corr"]) for r in virt if int(r["N"]) == 1 and int(r["v_slots"]) == 4 and r["readout"] == "coords" and r["status"] == "0"]),
        np.mean([float(r["MC_lin_corr"]) for r in virt if int(r["N"]) == 1 and int(r["v_slots"]) == 4 and r["readout"] == "virtual4" and r["status"] == "0"]),
        np.mean([float(r["MC_lin_corr"]) for r in virt if int(r["N"]) == 1 and int(r["v_slots"]) == 8 and r["readout"] == "virtual8" and r["status"] == "0"]),
        np.mean([float(r["MC_lin_corr"]) for r in mem if int(r["N"]) == 4 and r["encoding"] == "combined" and float(r["temp_K"]) == 296.0 and r["readout"] == "coords" and r["status"] == "0"]),
        np.mean([float(r["MC_lin_corr"]) for r in mem if int(r["N"]) == 8 and r["encoding"] == "combined" and float(r["temp_K"]) == 296.0 and r["readout"] == "coords" and r["status"] == "0"]),
    ]
    vals_nl = [
        np.mean([float(r["IPC_nl_corr"]) for r in virt if int(r["N"]) == 1 and int(r["v_slots"]) == 4 and r["readout"] == "coords" and r["status"] == "0"]),
        np.mean([float(r["IPC_nl_corr"]) for r in virt if int(r["N"]) == 1 and int(r["v_slots"]) == 4 and r["readout"] == "virtual4" and r["status"] == "0"]),
        np.mean([float(r["IPC_nl_corr"]) for r in virt if int(r["N"]) == 1 and int(r["v_slots"]) == 8 and r["readout"] == "virtual8" and r["status"] == "0"]),
        np.mean([float(r["IPC_nl_corr"]) for r in mem if int(r["N"]) == 4 and r["encoding"] == "combined" and float(r["temp_K"]) == 296.0 and r["readout"] == "coords" and r["status"] == "0"]),
        np.mean([float(r["IPC_nl_corr"]) for r in mem if int(r["N"]) == 8 and r["encoding"] == "combined" and float(r["temp_K"]) == 296.0 and r["readout"] == "coords" and r["status"] == "0"]),
    ]
    xc = np.arange(len(cats))
    c.bar(xc - 0.18, vals_lin, width=0.34, color=C_BLUE, label="Linear MC")
    c.bar(xc + 0.18, vals_nl, width=0.34, color=C_VERM, label="Nonlinear IPC")
    c.set_xticks(xc, cats, fontsize=6.1)
    c.set(ylabel="Truncated capacity", title="Virtual vs spatial nodes (matched $D$)")
    c.legend(frameon=False, loc="upper left")

    # Panel d: Fading memory / ESP convergence
    for n, col in [(1, C_GRAY), (2, C_BLUE), (4, C_TEAL), (8, C_VERM)]:
        ts = sorted(set(int(r["cycle"]) for r in fade if int(r["N"]) == n and int(r["status"]) == 0 and int(r["cycle"]) > 0))
        med = [np.median([max(float(r["dist_pos_um"]), 1e-10) for r in fade if int(r["N"]) == n and int(r["cycle"]) == t and int(r["status"]) == 0]) for t in ts]
        d.semilogy(ts, med, color=col, lw=1.5, label=f"$N={n}$")
    d.set(xlabel="RF cycles under common input", ylabel=r"$\|\mathbf{x}_1 - \mathbf{x}_2\|_2$ ($\mu$m)", title="Fading memory / ESP check")
    d.set_ylim(1e-8, 3e3)
    d.legend(frameon=False, loc="lower right", ncol=2, fontsize=6.0)
    _save("03_memory_ipc")


def fig04_benchmarks() -> None:
    ctrl = _read("controls_matched")
    bm = _read("benchmarks_main")
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(8.3, 3.05), layout="constrained")
    for j, ax in enumerate((a, b, c)):
        _tag(ax, j)

    # Panel a: Matched D=6 controls on MC_lin and IPC_nl
    models = [
        ("direct_linear", "Direct lin.", 0),
        ("delay_line", "Delay line", 0),
        ("esn_0.85", "ESN (ρ=.85)", 0),
        ("single_particle", "1-sphere", 1),
        ("uncoupled_free", "Uncoupled", 8),
        ("uncoupled_pinned", "Pinned uncp.", 8),
        ("linearized_eq", "Linear. eq.", 8),
        ("coulomb_full_lin", "Coulomb PCA6", 8),
        ("coulomb_full_moments", "Coulomb mom6", 8),
    ]
    y = np.arange(len(models))[::-1]
    mc_v, nl_v = [], []
    for mk, _, nr in models:
        sub_mc = [float(r["value"]) for r in ctrl if r["model"] == mk and r["dim_group"] == "D=6" and int(r["N_ref"]) == nr and r["task"] == "MC_lin_corr"]
        sub_nl = [float(r["value"]) for r in ctrl if r["model"] == mk and r["dim_group"] == "D=6" and int(r["N_ref"]) == nr and r["task"] == "IPC_nl_corr"]
        mc_v.append(float(np.mean(sub_mc)) if sub_mc else 0.0)
        nl_v.append(float(np.mean(sub_nl)) if sub_nl else 0.0)
    a.barh(y + 0.17, mc_v, height=0.33, color=C_BLUE, label="Linear MC")
    a.barh(y - 0.17, nl_v, height=0.33, color=C_VERM, label="Nonlinear IPC")
    a.set_yticks(y, [lbl for _, lbl, _ in models], fontsize=6.4)
    a.set(xlabel="Capacity (corr.)", title="Matched $D=6$ controls ($N=8$)")
    a.legend(frameon=False, loc="lower right", fontsize=5.8)

    # Panel b: NARMA2 / NARMA5 / NARMA10 / AR(2) / MG-1 / MG-5 across N=1..8 (coords, combined)
    tasks_r = [("narma2", "NARMA2"), ("narma5", "NARMA5"), ("narma10", "NARMA10"), ("ar2_1step", "AR(2)"), ("mg_1step", "MG-1"), ("mg_5step", "MG-5")]
    xr = np.arange(len(tasks_r))
    w = 0.2
    for i, (n, col) in enumerate([(1, C_GRAY), (2, C_BLUE), (4, C_TEAL), (8, C_VERM)]):
        vals = [np.mean([float(r["value"]) for r in bm if int(r["N"]) == n and r["encoding"] == "combined" and r["readout"] == "coords" and r["task"] == tk and r["status"] == "0"]) for tk, _ in tasks_r]
        b.bar(xr + (i - 1.5) * w, vals, width=w * 0.92, color=col, label=f"$N={n}$")
    b.set_xticks(xr, [lb for _, lb in tasks_r], rotation=22, ha="right", fontsize=6.5)
    b.set(ylabel="Test NRMSE (↓)", title="Regression & forecasting (coords)")
    b.set_ylim(0, 1.18)
    b.legend(frameon=False, loc="upper left", ncol=2, fontsize=5.8)

    # Panel c: Classification tasks (balanced accuracy) N=8 linear vs nonlinear vs ESN
    tasks_c = [("dxor_12", "DXOR(1,2)"), ("dxor_23", "DXOR(2,3)"), ("parity3", "Parity-3"), ("waveform_3cls", "Wave-3")]
    xc = np.arange(len(tasks_c))
    series = [
        ("coords (lin)", C_BLUE, [np.mean([float(r["value"]) for r in bm if int(r["N"]) == 8 and r["encoding"] == "combined" and r["readout"] == "coords" and r["task"] == tk and r["status"] == "0"]) for tk, _ in tasks_c]),
        ("moments (nl)", C_TEAL, [np.mean([float(r["value"]) for r in bm if int(r["N"]) == 8 and r["encoding"] == "combined" and r["readout"] == "moments" and r["task"] == tk and r["status"] == "0"]) for tk, _ in tasks_c]),
        ("ESN (D=6)", C_ORNG, [np.mean([float(r["value"]) for r in ctrl if r["model"] == "esn_0.85" and r["dim_group"] == "D=6" and r["task"] == tk]) for tk, _ in tasks_c]),
    ]
    for i, (lb, col, vs) in enumerate(series):
        c.bar(xc + (i - 1) * 0.25, vs, width=0.23, color=col, label=lb)
    c.axhline(0.5, ls=":", color=C_GRAY, lw=0.8)
    c.set_xticks(xc, [lb for _, lb in tasks_c], fontsize=6.5)
    c.set_ylim(0.25, 0.92)
    c.set(ylabel="Balanced accuracy (↑)", title="Temporal classification ($N=8$)")
    c.legend(frameon=False, loc="upper right", fontsize=5.8)
    _save("04_benchmarks_controls")


def fig05_parameters() -> None:
    mp = _read("param_map_Af")
    sw = _read("param_1d_sweeps")
    en = _read("param_encodings")
    fig, axes = plt.subplots(2, 2, figsize=(7.9, 5.5), layout="constrained")
    a, b, c, d = axes.flat
    for j, ax in enumerate((a, b, c, d)):
        _tag(ax, j)

    # Panel a: 2D (A, f) heatmap of MC_lin_corr for N=8
    As = sorted(set(float(r["A_V"]) for r in mp))
    fs = sorted(set(float(r["f_Hz"]) for r in mp))
    mat = np.full((len(fs), len(As)), np.nan)
    for i, f in enumerate(fs):
        for j, A in enumerate(As):
            vs = [float(r["MC_lin_corr"]) for r in mp if int(r["N"]) == 8 and float(r["A_V"]) == A and float(r["f_Hz"]) == f and int(r["status"]) == 0]
            if vs:
                mat[i, j] = np.mean(vs)
    im = a.imshow(mat, origin="lower", aspect="auto", cmap="viridis", vmin=0.0, vmax=max(5.5, np.nanmax(mat)))
    a.set_xticks(np.arange(len(As)), [f"{int(x)}" for x in As], fontsize=6.5)
    a.set_yticks(np.arange(len(fs)), [f"{int(x)}" for x in fs], fontsize=6.5)
    for i in range(len(fs)):
        for j in range(len(As)):
            val = mat[i, j]
            txt = "—" if np.isnan(val) else f"{val:.1f}"
            a.text(j, i, txt, ha="center", va="center", fontsize=5.8, color="white" if (not np.isnan(val) and val < 3.0) else "black")
    plt.colorbar(im, ax=a, shrink=0.88, label="MC_lin (corr.)")
    a.set(xlabel="RF peak amplitude $A$ (V)", ylabel="RF frequency $f$ (Hz)", title="$N=8$ linear memory map")

    # Panel b: Dissipation sensitivity (eta_scale) - memory vs nonlinearity trade-off
    etas = sorted(set(float(r["value"]) for r in sw if r["param"] == "eta_scale"))
    mc_e, nl_e = [], []
    for ev in etas:
        sub = [r for r in sw if r["param"] == "eta_scale" and float(r["value"]) == ev and int(r["N"]) == 8 and int(r["status"]) == 0]
        mc_e.append(np.mean([float(r["MC_lin_corr"]) for r in sub]) if sub else np.nan)
        nl_e.append(np.mean([float(r["IPC_nl_corr"]) for r in sub]) if sub else np.nan)
    b.plot(etas, mc_e, "o-", color=C_BLUE, lw=1.5, label="Linear MC")
    b.plot(etas, nl_e, "s-", color=C_VERM, lw=1.5, label="Nonlinear IPC")
    b.axvline(1.0, ls="--", color=C_GRAY, lw=0.9, label="1 atm air")
    b.set(xlabel=r"Drag scale $\eta/\eta_{\mathrm{air}}$ (theory)", ylabel="Truncated capacity", title="Role of dissipation ($N=8$)")
    b.legend(frameon=False, loc="best", fontsize=6.0)

    # Panel c: Encoding comparison (N=8)
    encs = ["am", "cap", "combined", "fm", "dip_cap", "time_code"]
    elabs = ["AM", "Cap", "AM+Cap", "FM", "Dip+Cap", "Time"]
    xe = np.arange(len(encs))
    em1 = [np.mean([float(r["MC_lin_corr"]) for r in en if int(r["N"]) == 8 and r["encoding"] == ec and int(r["status"]) == 0]) for ec in encs]
    emnl = [np.mean([float(r["IPC_nl_corr"]) for r in en if int(r["N"]) == 8 and r["encoding"] == ec and int(r["status"]) == 0]) for ec in encs]
    c.bar(xe - 0.18, em1, width=0.34, color=C_BLUE, label="Linear MC")
    c.bar(xe + 0.18, emnl, width=0.34, color=C_VERM, label="Nonlinear IPC")
    c.set_xticks(xe, elabs, fontsize=6.7)
    c.set_ylim(0, 6.2)
    c.set(ylabel="Truncated capacity", title="Input encoding comparison ($N=8$)")
    c.legend(frameon=False, loc="upper left", fontsize=6.0)

    # Panel d: Input gain & symbol length effects (N=8)
    gains = sorted(set(float(r["value"]) for r in sw if r["param"] == "gain"))
    g_mc = [np.mean([float(r["MC_lin_corr"]) for r in sw if r["param"] == "gain" and float(r["value"]) == gv and int(r["N"]) == 8 and int(r["status"]) == 0]) for gv in gains]
    g_nl = [np.mean([float(r["IPC_nl_corr"]) for r in sw if r["param"] == "gain" and float(r["value"]) == gv and int(r["N"]) == 8 and int(r["status"]) == 0]) for gv in gains]
    d.plot(gains, g_mc, "o-", color=C_BLUE, lw=1.5, label="Linear MC")
    d.plot(gains, g_nl, "s-", color=C_VERM, lw=1.5, label="Nonlinear IPC")
    d.set(xlabel="Input modulation gain", ylabel="Truncated capacity", title="Memory–nonlinearity vs gain ($N=8$)")
    d.legend(frameon=False, loc="best", fontsize=6.0)
    _save("05_parameter_maps")


def fig06_dynamics() -> None:
    ly = _read("dynamics_lyapunov")
    bif = _read("dynamics_bifurcation")
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(8.2, 2.85), layout="constrained")
    for j, ax in enumerate((a, b, c)):
        _tag(ax, j)

    # Panel a: Conditional & unforced FTLE vs A for N=8 at f=55 Hz and 80 Hz
    for f, ls, col in [(55.0, "-", C_VERM), (80.0, "-", C_BLUE)]:
        sub = [r for r in ly if int(r["N"]) == 8 and float(r["f_Hz"]) == f and np.isfinite(float(r["lam_cond_cyc"]))]
        As = [float(r["A_V"]) for r in sub]
        lc = [float(r["lam_cond_cyc"]) for r in sub]
        a.plot(As, lc, marker="o", ls=ls, color=col, lw=1.4, ms=3.5, label=rf"$\lambda_{{\mathrm{{cond}}}}$ ({int(f)} Hz)")
    a.axhline(0.0, ls="--", color=C_DARK, lw=0.9)
    a.set(xlabel="RF peak amplitude $A$ (V)", ylabel=r"Conditional FTLE (cycle$^{-1}$)", title="Conditional FTLE ($N=8$)")
    a.legend(frameon=False, loc="upper left", fontsize=6.0)

    # Panel b: Stroboscopic bifurcation at f=55 Hz, N=8
    bsub = [r for r in bif if int(r["N"]) == 8 and float(r["f_Hz"]) == 55.0]
    b.scatter([float(r["A_V"]) for r in bsub], [float(r["x0_um"]) for r in bsub], s=4.0, alpha=0.55, color=C_DARK, linewidths=0)
    b.set(xlabel="RF peak amplitude $A$ (V)", ylabel=r"Stroboscopic $x_0$ ($\mu$m)", title="Bifurcation slice ($N=8$, 55 Hz)")

    # Panel c: Total IPC & MC vs conditional FTLE (testing edge-of-chaos hypothesis)
    valid = [r for r in ly if int(r["N"]) == 8 and np.isfinite(float(r["lam_cond_cyc"])) and np.isfinite(float(r["IPC_tot_corr"]))]
    for f, col, mk in [(55.0, C_VERM, "o"), (80.0, C_BLUE, "s")]:
        sv = [r for r in valid if float(r["f_Hz"]) == f]
        c.scatter([float(r["lam_cond_cyc"]) for r in sv], [float(r["IPC_tot_corr"]) for r in sv], c=col, marker=mk, s=34, label=f"{int(f)} Hz IPC_tot", alpha=0.88)
        c.scatter([float(r["lam_cond_cyc"]) for r in sv], [float(r["MC_lin_corr"]) for r in sv], facecolor="none", edgecolor=col, marker=mk, s=30, label=f"{int(f)} Hz MC_lin")
    c.axvline(0.0, ls="--", color=C_DARK, lw=0.9)
    c.set(xlabel=r"Conditional FTLE (cycle$^{-1}$)", ylabel="Truncated capacity", title="Performance vs stability margin")
    c.legend(frameon=False, loc="upper left", fontsize=5.6)
    _save("06_dynamics_lyapunov")


def fig07_robustness() -> None:
    rob = _read("robustness_sweep")
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(8.2, 2.85), layout="constrained")
    for j, ax in enumerate((a, b, c)):
        _tag(ax, j)

    def _agg(pert, lvs, rn, col_key):
        out = []
        for lv in lvs:
            vs = [float(r[col_key]) for r in rob if int(r["N"]) == 8 and r["perturbation"] == pert and abs(float(r["level"]) - lv) < 1e-9 and r["readout"] == rn and int(r["status"]) == 0]
            out.append(float(np.mean(vs)) if vs else np.nan)
        return out

    # Panel a: Polydispersity frozen vs recalibrated (N=8, coords)
    lvs_d = [0.01, 0.02, 0.05, 0.10]
    xd = np.array([1, 2, 5, 10])
    a.plot(xd, _agg("diam", lvs_d, "coords", "MC_frozen"), "o--", color=C_GRAY, lw=1.3, label="Frozen")
    a.plot(xd, _agg("diam", lvs_d, "coords", "MC_recal300"), "^-", color=C_ORNG, lw=1.4, label="Recal (300)")
    a.plot(xd, _agg("diam", lvs_d, "coords", "MC_recal900"), "s-", color=C_BLUE, lw=1.5, label="Recal (900)")
    a.set(xlabel=r"Diameter spread $\sigma_d$ (%)", ylabel="Linear MC (coords)", title="Polydispersity ($N=8$)")
    a.legend(frameon=False, loc="center left", fontsize=5.9)

    # Panel b: Camera noise frozen vs recalibrated
    lvs_c = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]
    b.semilogx(lvs_c, _agg("camera", lvs_c, "coords", "MC_frozen"), "o--", color=C_GRAY, lw=1.3, label="coords frozen")
    b.semilogx(lvs_c, _agg("camera", lvs_c, "coords", "MC_recal900"), "s-", color=C_BLUE, lw=1.5, label="coords recal")
    b.semilogx(lvs_c, _agg("camera", lvs_c, "shape9", "MC_recal900"), "^-", color=C_TEAL, lw=1.5, label="shape9 recal")
    b.set(xlabel=r"Camera noise $\sigma_{\mathrm{cam}}$ ($\mu$m)", ylabel="Linear MC", title="Localization noise ($N=8$)")
    b.legend(frameon=False, loc="lower left", fontsize=5.8)

    # Panel c: Reload, Oseen, Flow, Jitter summary (coords frozen vs recal900)
    items = [
        ("Nominal", "nominal", 0.0),
        ("Oseen", "oseen", 0.0),
        ("Reload", "reload_new", 0.0),
        ("Flow 2 mm/s", "flow_mms", 2.0),
        ("V jit 1%", "voltage_jitter", 0.01),
        ("f jit 0.5%", "freq_jitter", 0.005),
    ]
    xc = np.arange(len(items))
    fr_v = [_agg(p, [lv], "coords", "MC_frozen")[0] for _, p, lv in items]
    rc_v = [_agg(p, [lv], "coords", "MC_recal900")[0] for _, p, lv in items]
    c.bar(xc - 0.18, fr_v, width=0.34, color=C_GRAY, label="Frozen")
    c.bar(xc + 0.18, rc_v, width=0.34, color=C_VERM, label="Recal (900)")
    c.set_xticks(xc, [lb for lb, _, _ in items], rotation=28, ha="right", fontsize=6.0)
    c.set(ylabel="Linear MC (coords)", title="Perturbations & recovery ($N=8$)")
    c.legend(frameon=False, loc="upper right", fontsize=5.9)
    _save("07_robustness")


def fig08_experimental() -> None:
    bw = _read("param_bandwidth")
    fps = _read("robustness_fps")
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(8.2, 2.8), layout="constrained")
    for j, ax in enumerate((a, b, c)):
        _tag(ax, j)

    # Panel a: Finite-bandwidth LPF tolerance
    taus = sorted(set(float(r["tau_ms"]) for r in bw))
    for enc, col, mk, lb in [("combined", C_BLUE, "o", "AM+Cap"), ("am", C_TEAL, "s", "AM"), ("cap", C_ORNG, "^", "Cap"), ("fm", C_VERM, "D", "FM")]:
        vs = [np.mean([float(r["MC_lin_corr"]) for r in bw if int(r["N"]) == 8 and r["encoding"] == enc and float(r["tau_ms"]) == tv and int(r["status"]) == 0]) for tv in taus]
        a.plot(taus, vs, marker=mk, color=col, lw=1.4, ms=3.8, label=lb)
    a.set(xlabel=r"Low-pass filter $\tau_{\mathrm{LPF}}$ (ms)", ylabel="Linear MC (corr.)", title="Driver bandwidth ($N=8$)", ylim=(1.85, 3.88))
    a.legend(frameon=False, loc="lower left", ncol=2, fontsize=5.8)

    # Panel b: Camera frame-rate decimation
    fvals = sorted(set(float(r["param"]) for r in fps if r["kind"] == "fps_decimation"), reverse=True)
    fm_mc = [np.mean([float(r["MC_lin_corr"]) for r in fps if r["kind"] == "fps_decimation" and float(r["param"]) == fv]) for fv in fvals]
    fm_n10 = [np.mean([float(r["narma10"]) for r in fps if r["kind"] == "fps_decimation" and float(r["param"]) == fv]) for fv in fvals]
    b.plot(fvals, fm_mc, "o-", color=C_BLUE, lw=1.5, label="Linear MC")
    b2 = b.twinx()
    b2.spines["top"].set_visible(False)
    b2.plot(fvals, fm_n10, "s--", color=C_VERM, lw=1.4, label="NARMA10 ↓")
    b2.set_ylabel("NARMA10 NRMSE", color=C_VERM, fontsize=7.6)
    b.set(xlabel="Camera sampling rate (fps)", ylabel="Linear MC", title="Sampling-rate requirement")
    b.invert_xaxis()

    # Panel c: Phase jitter tolerance
    pjs = sorted(set(float(r["param"]) for r in fps if r["kind"] == "phase_jitter_rad"))
    pj_mc = [np.mean([float(r["MC_lin_corr"]) for r in fps if r["kind"] == "phase_jitter_rad" and float(r["param"]) == pv]) for pv in pjs]
    pj_nl = [np.mean([float(r["IPC_nl_corr"]) for r in fps if r["kind"] == "phase_jitter_rad" and float(r["param"]) == pv]) for pv in pjs]
    c.plot(pjs, pj_mc, "o-", color=C_BLUE, lw=1.5, label="Linear MC")
    c.plot(pjs, pj_nl, "s-", color=C_TEAL, lw=1.5, label="Nonlinear IPC")
    c.set(xlabel="Trigger phase jitter (rad)", ylabel="Truncated capacity", title="Strobe timing sensitivity")
    c.legend(frameon=False, loc="best", fontsize=5.9)
    _save("08_experimental_protocol")


def main() -> None:
    for fn, name in [
        (fig01_literature, "01_literature_map"),
        (fig02_audit, "02_audit_validation"),
        (fig03_memory, "03_memory_ipc"),
        (fig04_benchmarks, "04_benchmarks_controls"),
        (fig05_parameters, "05_parameter_maps"),
        (fig06_dynamics, "06_dynamics_lyapunov"),
        (fig07_robustness, "07_robustness"),
        (fig08_experimental, "08_experimental_protocol"),
    ]:
        if (DATA / f"{'literature_platforms' if name=='01_literature_map' else 'integrator_conv' if name=='02_audit_validation' else 'memory_readouts' if name=='03_memory_ipc' else 'controls_matched' if name=='04_benchmarks_controls' else 'param_map_Af' if name=='05_parameter_maps' else 'dynamics_lyapunov' if name=='06_dynamics_lyapunov' else 'robustness_sweep' if name=='07_robustness' else 'param_bandwidth'}.csv").exists():
            fn()
            print(f"[figures04] Saved {name}.{{png,svg}}", flush=True)


if __name__ == "__main__":
    main()
