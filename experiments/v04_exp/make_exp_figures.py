"""Generate Physical Review-style experimental schematics and waveforms for V0.4 PRC.

Exports PDF, SVG (editable vector text), and 300-dpi PNG to figures/v04_exp/, plus
exact simulated coordinates, sampled V0.4 waveforms, and figure manifest to data/v04_exp/.

Usage:
    python experiments/v04_exp/make_exp_figures.py              # reuse CSVs if present
    python experiments/v04_exp/make_exp_figures.py --recompute  # rerun simulations first

All electrical hardware schematics represent a PROPOSED CONCEPTUAL DESIGN — not built,
not construction-ready, and requiring qualified high-voltage laboratory approval.
"""
from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import Arc, Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA_EXP = ROOT / "data/v04_exp"
FIG_EXP = ROOT / "figures/v04_exp"

# Restrained Physical Review colorblind-safe palette
C_BLUE = "#005A9C"     # RF 0 deg / primary electrical / E1,E3
C_VERM = "#C83E00"     # RF 180 deg / E2,E4 / HV alert
C_TEAL = "#007F5F"     # Optical path / camera / trigger
C_AMBER = "#B86B00"    # DC end-cap E5 / auxiliary modulation
C_INK = "#111827"      # Text / axes / ground
C_SLATE = "#475569"    # Secondary lines / annotations
C_LIGHT = "#F1F5F9"    # Subtle neutral box fill (flat, no gradient)
C_WARN = "#FFF5F0"     # Subtle pale HV boundary tint (flat)
C_OPT = "#F0FAF7"      # Subtle pale optical box tint (flat)
C_DIG = "#F0F5FA"      # Subtle pale digital box tint (flat)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 7.6,
    "axes.titlesize": 8.6,
    "axes.labelsize": 7.8,
    "xtick.labelsize": 6.9,
    "ytick.labelsize": 6.9,
    "legend.fontsize": 6.3,
    "axes.linewidth": 0.75,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "mathtext.fontset": "dejavusans",
})


def _save(name: str) -> None:
    FIG_EXP.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "svg", "png"):
        plt.savefig(
            FIG_EXP / f"{name}.{ext}",
            dpi=300 if ext == "png" else None,
            bbox_inches="tight",
            facecolor="white",
            pad_inches=0.06,
        )
    plt.close()


def _tag(ax, lbl: str, x: float = 0.0, y: float = 1.03, fs: float = 9.0) -> None:
    ax.text(x, y, f"({lbl})", fontweight="bold", fontsize=fs, color=C_INK, transform=ax.transAxes, va="bottom", ha="left")


# ---------------------------------------------------------------------------
# Exact provenance data (real V0.4 simulations via src/v02 & prc04_core)
# ---------------------------------------------------------------------------

def compute_and_save_data() -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Run exact V0.4 nominal equilibrium and 6-mode waveforms + time-coding response."""
    sys.path.insert(0, str(ROOT / "experiments/v04"))
    import prc04_core as pc

    DATA_EXP.mkdir(parents=True, exist_ok=True)

    # 1. Exact N=8 equilibrium positions (nominal: A=2500 V, f=80 Hz, dc=260 V, 240 cycles)
    P8 = pc.make_particles(8)
    z_init = pc.center(pc.G_NOM, P8, 260.0)
    x0 = pc.initial(8, z_init, 13)
    y_eq, st_eq = pc.evolve(pc.G_NOM, P8, x0, pc.drive(240, 2500.0, 80.0, 260.0), 80.0, 64, 1, 0.0, 1.0, 0.0, 0, 0.0, 1)
    assert st_eq[0] == 0, f"Equilibrium failed: {st_eq}"
    r_eq = y_eq[-1, :, :3]  # mm
    with (DATA_EXP / "trap_eq8_coords.csv").open("w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp)
        w.writerow(["particle_id", "x_mm", "y_mm", "z_mm", "d_um", "ne_assumed", "rho_kgm3"])
        for i in range(8):
            w.writerow([i, f"{r_eq[i,0]:.6f}", f"{r_eq[i,1]:.6f}", f"{r_eq[i,2]:.6f}", "40.0", "80000", "2200"])

    # 2. Exact V0.4 waveforms for 6 symbols (f0=80 Hz, T=12.5 ms, sub-step=64/cycle -> 384 steps)
    u_seq = np.array([0.85, -0.60, 0.35, -0.90, 0.50, -0.25], dtype=float)
    f0, A0, dc0 = 80.0, 2500.0, 260.0
    dA, dU, df, dDip = 125.0, 8.0, 2.0, 5.0
    T_cyc = 1.0 / f0
    sub = 64
    n_sym = len(u_seq)
    n_tot = n_sym * sub
    t_s = (np.arange(n_tot) + 0.5) * (T_cyc / sub)
    t_ms = t_s * 1e3
    sym_idx = np.arange(n_tot) // sub
    u_step = u_seq[sym_idx]

    # Exact prc04_core schedules for continuous FM phase and filtered DC
    # AM
    A_am = A0 + dA * u_step
    ph0 = 2.0 * np.pi * f0 * t_s
    U1_am = A_am * np.cos(ph0)
    # DC (ideal + tau=2.0 ms LPF using prc04_core.apply_causal_lpf)
    U5_dc_ideal = dc0 + dU * u_step
    S_dc = pc.drive(n_sym, A0, f0, dc0)
    S_dc[:, 2] = dc0 + dU * u_seq
    U5_dc_lpf = pc.apply_causal_lpf(S_dc, f0, sub, 2.0)[:, 2]
    # AM + DC
    U1_amdc = U1_am.copy()
    U5_amdc = U5_dc_ideal.copy()
    # FM (continuous phase = integral of 2*pi*f(t) dt)
    f_fm = f0 + df * u_step
    dt = T_cyc / sub
    ph_fm = np.cumsum(2.0 * np.pi * f_fm * dt) - 0.5 * 2.0 * np.pi * f_fm * dt
    U1_fm = A0 * np.cos(ph_fm)
    # Dipole + DC
    dip_u = dDip * u_step
    U1_dip = A0 * np.cos(ph0) + dip_u
    U3_dip = A0 * np.cos(ph0) - dip_u
    U13_diff = U1_dip - U3_dip
    U5_dip = U5_dc_ideal.copy()

    # Time Coding (M=4 virtual slots per symbol, mask from prc04_core.default_mask(4))
    mask = pc.default_mask(4)
    slot_idx = (np.arange(n_tot) // (sub // 4)) % 4
    m_step = mask[slot_idx]
    A_tc = A0 + dA * u_step * m_step
    U5_tc_ideal = dc0 + dU * u_step * m_step
    S_tc_slot = pc.drive(n_sym * 4, A0, f0, dc0)
    u_rep = np.repeat(u_seq, 4)
    m_rep = np.tile(mask, n_sym)
    S_tc_slot[:, 0] += dA * u_rep * m_rep
    S_tc_slot[:, 2] += dU * u_rep * m_rep
    S_tc_lpf = pc.apply_causal_lpf(S_tc_slot, f0 * 4.0, sub // 4, 0.5)
    U5_tc_lpf = S_tc_lpf[:, 2]
    U1_tc = A_tc * np.cos(ph0)

    # Actual simulated N=8 crystal response under Time Coding (120 prep cycles + 6 symbols)
    prep = 120
    S_tc_full, ref_tc, h_tc = pc.build_drive(u_seq, A=A0, f=f0, dc=dc0, encoding="time_code", prep=prep, steps=sub, v_slots=4)
    y_tc_all, st_tc = pc.evolve(pc.G_NOM, P8, x0, S_tc_full, ref_tc, h_tc, 1, 0.0, 1.0, 0.0, 0, 0.0, 1)
    assert st_tc[0] == 0, f"Time-code sim failed: {st_tc}"
    # Post-prep slot-end states: 6*4 = 24 slots
    y_tc_slots = y_tc_all[prep * 4 :, :, :3]  # (24, 8, 3)
    z_com_eq = float(r_eq[:, 2].mean())
    dz_com_slots = (y_tc_slots[:, :, 2].mean(axis=1) - z_com_eq) * 1e3  # um
    r_eq_rad = float(np.sqrt(np.mean(r_eq[:, 0] ** 2 + r_eq[:, 1] ** 2)))
    dr_rad_slots = (np.sqrt(np.mean(y_tc_slots[:, :, 0] ** 2 + y_tc_slots[:, :, 1] ** 2, axis=1)) - r_eq_rad) * 1e3  # um
    # Upsample slot markers linearly just for CSV column alignment (exact values at slot ends)
    slot_t_ms = (np.arange(n_sym * 4) + 1.0) * (1000.0 / (f0 * 4.0))
    dz_com_um = np.interp(t_ms, slot_t_ms, dz_com_slots, left=0.0)
    dr_rad_um = np.interp(t_ms, slot_t_ms, dr_rad_slots, left=0.0)

    data = dict(
        t_ms=t_ms, u_step=u_step, mask=m_step,
        A_am=A_am, U1_am=U1_am,
        U5_dc_ideal=U5_dc_ideal, U5_dc_lpf=U5_dc_lpf,
        U1_amdc=U1_amdc, U5_amdc=U5_amdc,
        f_fm=f_fm, U1_fm=U1_fm, ph_fm=ph_fm,
        U13_diff=U13_diff, U5_dip=U5_dip,
        A_tc=A_tc, U1_tc=U1_tc, U5_tc_ideal=U5_tc_ideal, U5_tc_lpf=U5_tc_lpf,
        dz_com_um=dz_com_um, dr_rad_um=dr_rad_um,
        slot_t_ms=slot_t_ms, dz_com_slots=dz_com_slots, dr_rad_slots=dr_rad_slots,
    )
    cols = [
        "t_ms", "u_step", "mask", "A_am", "U1_am", "U5_dc_ideal", "U5_dc_lpf",
        "f_fm", "U1_fm", "ph_fm", "U13_diff", "A_tc", "U1_tc", "U5_tc_ideal", "U5_tc_lpf",
        "dz_com_um", "dr_rad_um",
    ]
    with (DATA_EXP / "waveforms_v04_sample.csv").open("w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp)
        w.writerow(cols)
        for i in range(n_tot):
            w.writerow([f"{data[c][i]:.6f}" for c in cols])

    # Exact slot-end table for crystal response points
    with (DATA_EXP / "timecode_slots.csv").open("w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp)
        w.writerow(["slot_idx", "t_ms", "dz_com_um", "dr_rad_um"])
        for i in range(len(slot_t_ms)):
            w.writerow([i, f"{slot_t_ms[i]:.6f}", f"{dz_com_slots[i]:.6f}", f"{dr_rad_slots[i]:.6f}"])

    # Manifest
    with (DATA_EXP / "figure_manifest.csv").open("w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp)
        w.writerow(["filename", "title", "purpose", "source_data", "provenance", "regeneration"])
        w.writerow(["fig01_apparatus.{pdf,svg,png}", "Proposed five-electrode trap apparatus", "Side/top orthographic geometry and conceptual instrumentation flow", "docs/V02_FIELD.md; data/v04_exp/trap_eq8_coords.csv", "Geometry from Rybin et al. PRA 2025 + assumed length; crystal coords simulated; wiring proposed", "python experiments/v04_exp/make_exp_figures.py"])
        w.writerow(["fig02_six_control_circuits.{pdf,svg,png}", "Proposed electrical schematics of six control modes", "Functional IEEE/IEC schematics for AM, DC, AM+DC, FM, Dipole+DC, Time Coding", "configs/v04/prc.json; experiments/v04/prc04_core.py", "Proposed conceptual design (not construction-ready)", "python experiments/v04_exp/make_exp_figures.py"])
        w.writerow(["fig03_waveforms.{pdf,svg,png}", "Quantitative V0.4 control waveforms and Time Coding zoom", "Exact equations, continuous FM phase, LPF smoothing, virtual-node crystal response", "data/v04_exp/waveforms_v04_sample.csv; data/v04_exp/timecode_slots.csv", "Computed from V0.4 formulas; crystal trace simulated via src/v02/motion.py", "python experiments/v04_exp/make_exp_figures.py"])
        w.writerow(["fig04_universal_architecture.{pdf,svg,png}", "Proposed universal 4-channel programmable architecture", "Software switching across all 6 modes without trap modification + mode matrix", "configs/v04/prc.json; experiments/v04/prc04_core.py", "Proposed conceptual design (not built)", "python experiments/v04_exp/make_exp_figures.py"])
    return r_eq, data


def load_cached_data() -> tuple[np.ndarray, dict[str, np.ndarray]]:
    with (DATA_EXP / "trap_eq8_coords.csv").open(newline="", encoding="utf-8") as fp:
        rows = list(csv.DictReader(fp))
    r_eq = np.array([[float(r["x_mm"]), float(r["y_mm"]), float(r["z_mm"])] for r in rows])
    with (DATA_EXP / "waveforms_v04_sample.csv").open(newline="", encoding="utf-8") as fp:
        wrows = list(csv.DictReader(fp))
    data = {k: np.array([float(r[k]) for r in wrows]) for k in wrows[0]}
    with (DATA_EXP / "timecode_slots.csv").open(newline="", encoding="utf-8") as fp:
        srows = list(csv.DictReader(fp))
    data["slot_t_ms"] = np.array([float(r["t_ms"]) for r in srows])
    data["dz_com_slots"] = np.array([float(r["dz_com_um"]) for r in srows])
    data["dr_rad_slots"] = np.array([float(r["dr_rad_um"]) for r in srows])
    if "ph_fm" not in data:
        dt = (data["t_ms"][1] - data["t_ms"][0]) * 1e-3
        data["ph_fm"] = np.cumsum(2.0 * np.pi * data["f_fm"] * dt) - 0.5 * 2.0 * np.pi * data["f_fm"] * dt
    return r_eq, data


# ---------------------------------------------------------------------------
# Reusable IEEE/IEC schematic drawing primitives
# ---------------------------------------------------------------------------

def _wire(ax, pts, color=C_INK, lw=1.05, ls="-", zorder=2):
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=color, lw=lw, ls=ls, solid_capstyle="round", solid_joinstyle="round", zorder=zorder)


def _jump_h(ax, x, y, r=0.14, color=C_INK, lw=1.05, zorder=3):
    """Semicircular wire jump bridge over a vertical crossing (non-connecting)."""
    arc = Arc((x, y), 2 * r, 2 * r, angle=0, theta1=0, theta2=180, color=color, lw=lw, zorder=zorder)
    ax.add_patch(arc)


def _junc(ax, x, y, color=C_INK, r=0.055, zorder=5):
    ax.add_patch(Circle((x, y), r, facecolor=color, edgecolor="none", zorder=zorder))


def _gnd(ax, x, y, scale=1.0, color=C_INK):
    _wire(ax, [(x, y), (x, y - 0.16 * scale)], color=color, lw=0.95)
    for k, w in enumerate((0.20, 0.13, 0.06)):
        yy = y - (0.16 + k * 0.075) * scale
        _wire(ax, [(x - w * scale, yy), (x + w * scale, yy)], color=color, lw=0.95)


def _amp(ax, cx, cy, label, w=0.62, h=0.46, color=C_BLUE, sub="", lw=1.15):
    """Standard IEEE/IEC triangular amplifier symbol facing right."""
    pts = [(cx - w / 2, cy - h / 2), (cx - w / 2, cy + h / 2), (cx + w / 2, cy)]
    ax.add_patch(Polygon(pts, closed=True, facecolor="white", edgecolor=color, lw=lw, zorder=4))
    ax.text(cx - 0.09, cy, label, fontsize=5.3, fontweight="bold", color=color, ha="center", va="center", zorder=5)
    if sub:
        ax.text(cx, cy - h / 2 - 0.14, sub, fontsize=4.6, color=C_SLATE, ha="center", va="top", zorder=5)


def _sum_node(ax, cx, cy, r=0.19, color=C_INK, signs=("+", "+")):
    ax.add_patch(Circle((cx, cy), r, facecolor="white", edgecolor=color, lw=1.05, zorder=4))
    ax.text(cx, cy, r"$\Sigma$", fontsize=7.0, color=color, ha="center", va="center", zorder=5)
    # Left sign, bottom/top sign
    ax.text(cx - r - 0.09, cy + 0.08, signs[0], fontsize=5.6, color=color, ha="center", va="center")
    if len(signs) > 1 and signs[1]:
        ax.text(cx + 0.11, cy - r - 0.08, signs[1], fontsize=5.6, color=color, ha="center", va="center")


def _mul_node(ax, cx, cy, r=0.19, color=C_INK):
    ax.add_patch(Circle((cx, cy), r, facecolor="white", edgecolor=color, lw=1.05, zorder=4))
    ax.text(cx, cy, r"$\times$", fontsize=7.4, color=color, ha="center", va="center", zorder=5)


def _src_ac(ax, cx, cy, label, r=0.23, color=C_BLUE, pos="top"):
    ax.add_patch(Circle((cx, cy), r, facecolor="white", edgecolor=color, lw=1.05, zorder=4))
    th = np.linspace(0, 2 * np.pi, 40)
    ax.plot(cx + 0.12 * (th / np.pi - 1.0), cy + 0.075 * np.sin(th), color=color, lw=0.95, zorder=5)
    if pos == "bottom":
        ax.text(cx, cy - r - 0.11, label, fontsize=4.8, color=color, ha="center", va="top", fontweight="bold")
    else:
        ax.text(cx, cy + r + 0.10, label, fontsize=4.8, color=color, ha="center", va="bottom", fontweight="bold")


def _src_box(ax, cx, cy, w, h, label, color=C_INK, fill="white", fs=5.2, lw=0.95):
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                                facecolor=fill, edgecolor=color, lw=lw, zorder=4))
    ax.text(cx, cy, label, fontsize=fs, color=color, ha="center", va="center", zorder=5)


def _elec_pin(ax, x, y, label, phase="", color=C_BLUE):
    """Trap electrode terminal circle with label."""
    ax.add_patch(Circle((x, y), 0.085, facecolor="white", edgecolor=color, lw=1.25, zorder=5))
    ax.text(x + 0.16, y, label, fontsize=5.3, fontweight="bold", color=color, ha="left", va="center", zorder=5)
    if phase:
        ax.text(x + 0.16, y - 0.17, phase, fontsize=4.5, color=C_SLATE, ha="left", va="center", zorder=5)


# ---------------------------------------------------------------------------
# Figure 1: General experimental apparatus (orthographic side, top, and flow)
# ---------------------------------------------------------------------------

def fig01_apparatus(r_eq: np.ndarray) -> None:
    fig = plt.figure(figsize=(8.6, 4.95))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.18, 0.72], width_ratios=[1.12, 1.0], hspace=0.33, wspace=0.22)

    # --- Panel (a): Orthographic side view (x-z plane, to scale in mm) ---
    ax_a = fig.add_subplot(gs[0, 0])
    _tag(ax_a, "a", x=-0.12, y=1.04)
    ax_a.set_aspect("equal")

    # Proposed optical enclosure outline (dashed gray, NOT specified in Rybin 2025)
    ax_a.add_patch(Rectangle((-5.1, -3.9), 10.2, 17.8, fill=False, edgecolor=C_SLATE, lw=0.8, ls=":", zorder=0))
    ax_a.text(0.0, 14.35, "Proposed air enclosure (draft-shielded, 1 atm)", fontsize=5.3, color=C_SLATE, ha="center")

    # Rear rods E2/E4 projection at x=0 (dashed outline behind axis)
    ax_a.add_patch(Rectangle((-0.35, -3.0), 0.7, 16.0, facecolor="#F8FAFC", edgecolor="#94A3B8", lw=0.75, ls="--", zorder=1))
    ax_a.text(0.0, 13.15, "E2, E4 (rear, 180°)", fontsize=4.8, color=C_SLATE, ha="center", va="bottom")

    # Side rods E3 (-x) and E1 (+x): center ±3.45 mm, diameter 0.70 mm, z in [-3, +13] mm
    for x_c, lbl, col in [(-3.45, "E3 (−x)", C_BLUE), (3.45, "E1 (+x)", C_BLUE)]:
        ax_a.add_patch(Rectangle((x_c - 0.35, -3.0), 0.70, 16.0, facecolor="#DCEAF5", edgecolor=col, lw=1.15, zorder=2))
        ax_a.text(x_c, -3.28, lbl, fontsize=5.3, fontweight="bold", color=col, ha="center", va="top")

    # Lower end-cap E5: diameter 2.8 mm, z in [-3, 0] mm
    ax_a.add_patch(Rectangle((-1.4, -3.0), 2.8, 3.0, facecolor="#FBEAD6", edgecolor=C_AMBER, lw=1.2, zorder=2))
    ax_a.text(0.0, -1.55, "E5\nDC cap\nØ2.8 mm", fontsize=4.8, fontweight="bold", color=C_AMBER, ha="center", va="center", zorder=3)

    # Optical illumination & side imaging axis (proposed, dash-dot teal)
    ax_a.plot([-5.5, 5.75], [r_eq[:, 2].mean(), r_eq[:, 2].mean()], color=C_TEAL, lw=0.95, ls="-.", zorder=2)
    ax_a.add_patch(FancyArrowPatch((-6.2, 1.74), (-4.4, 1.74), arrowstyle="-|>", mutation_scale=8, color=C_TEAL, lw=1.0))
    ax_a.text(-6.15, 1.15, "Illum.\n(prop.)", fontsize=4.6, color=C_TEAL, ha="right", va="top")
    # Objective lens symbol on +x side
    ax_a.add_patch(patches.Ellipse((6.25, 1.74), 0.45, 2.5, facecolor=C_OPT, edgecolor=C_TEAL, lw=1.0, zorder=3))
    ax_a.text(6.65, 2.85, "Lens +\nCMOS", fontsize=4.6, color=C_TEAL, ha="left", va="bottom")

    # Real simulated N=8 crystal at z0 ~ 1.74 mm
    ax_a.scatter(r_eq[:, 0], r_eq[:, 2], s=14, color=C_VERM, edgecolor="white", lw=0.35, zorder=5)

    # Dimensions: clearance r0 = 3.1 mm, rod length 16 mm (assumed), gravity g
    ax_a.annotate("", xy=(3.10, 9.6), xytext=(0.0, 9.6), arrowprops=dict(arrowstyle="<->", color=C_INK, lw=0.75))
    ax_a.text(1.55, 10.0, r"$r_0 = 3.1$ mm", fontsize=5.1, color=C_INK, ha="center", va="bottom")

    ax_a.annotate("", xy=(4.45, 13.0), xytext=(4.45, -3.0), arrowprops=dict(arrowstyle="<->", color=C_INK, lw=0.75))
    ax_a.text(4.65, 7.6, "16 mm\n(assumed)", fontsize=4.9, color=C_SLATE, ha="left", va="center")

    ax_a.annotate("", xy=(-4.45, 5.2), xytext=(-4.45, 7.7), arrowprops=dict(arrowstyle="->", color=C_INK, lw=1.05))
    ax_a.text(-4.65, 6.45, r"$\mathbf{g}$", fontsize=7.0, fontweight="bold", color=C_INK, ha="right", va="center")

    ax_a.annotate("", xy=(1.4, 0.28), xytext=(-1.4, 0.28), arrowprops=dict(arrowstyle="<->", color=C_AMBER, lw=0.65))
    ax_a.annotate(r"$z_0 \approx 1.74$ mm", xy=(0.25, 1.74), xytext=(0.65, 3.85),
                  fontsize=4.9, color=C_VERM, ha="left",
                  arrowprops=dict(arrowstyle="->", color=C_VERM, lw=0.65))

    # Magnified inset placed cleanly OUTSIDE the trap rods in left white space
    ins = ax_a.inset_axes([0.04, 0.56, 0.28, 0.30])
    ins.scatter(r_eq[:, 0] * 1e3, (r_eq[:, 2] - r_eq[:, 2].mean()) * 1e3, s=22, color=C_VERM, edgecolor=C_INK, lw=0.4)
    ins.set_xlim(-230, 230)
    ins.set_ylim(-230, 230)
    ins.set_xticks([-150, 0, 150])
    ins.set_yticks([-150, 0, 150])
    ins.tick_params(labelsize=4.3, length=1.8, pad=1.2)
    ins.set_title(r"8 $\mathrm{SiO_2}$, $\Delta z$ ($\mu$m)", fontsize=4.5, pad=2)
    ins.set_facecolor("white")
    for sp in ins.spines.values():
        sp.set_edgecolor(C_VERM)
        sp.set_linewidth(0.75)

    # Coordinate axes triad (bottom left inside xlim)
    ax_a.annotate("", xy=(-5.5, -2.9), xytext=(-4.4, -2.9), arrowprops=dict(arrowstyle="<-", color=C_INK, lw=0.7))
    ax_a.annotate("", xy=(-5.5, -1.6), xytext=(-5.5, -2.9), arrowprops=dict(arrowstyle="->", color=C_INK, lw=0.7))
    ax_a.text(-4.32, -2.9, "$x$", fontsize=5.2, va="center")
    ax_a.text(-5.5, -1.42, "$z$", fontsize=5.2, ha="center")

    ax_a.set_xlim(-12.6, 9.2)
    ax_a.set_ylim(-4.6, 15.6)
    ax_a.set_xlabel("$x$ (mm)")
    ax_a.set_ylabel("$z$ (mm)")
    ax_a.set_title("Side view ($x$–$z$ plane, to scale)", pad=6)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)

    # --- Panel (b): Top cross-section (x-y plane at z = 1.74 mm, to scale) ---
    ax_b = fig.add_subplot(gs[0, 1])
    _tag(ax_b, "b", x=-0.16, y=1.04)
    ax_b.set_aspect("equal")

    # Clearance circle r0 = 3.1 mm
    ax_b.add_patch(Circle((0, 0), 3.1, fill=False, edgecolor=C_SLATE, lw=0.8, ls=":", zorder=1))
    ax_b.text(2.45, -2.42, r"$r_0=3.1$ mm", fontsize=5.1, color=C_SLATE, ha="left", va="top")

    # E5 lower end-cap projection (dashed)
    ax_b.add_patch(Circle((0, 0), 1.4, facecolor="#FEF8F0", edgecolor=C_AMBER, lw=0.9, ls="--", zorder=1))
    ax_b.text(0.0, -1.78, "E5 (z≤0, DC)", fontsize=4.8, color=C_AMBER, ha="center", va="top")

    # Four cylindrical RF rods (R = 0.35 mm, centers at ±3.45 mm)
    rods = [
        (3.45, 0.0, "E1\n0°", C_BLUE, "#DCEAF5", 0.52, 0.0, "left"),
        (0.0, 3.45, "E2 (180°)", C_VERM, "#FBE4DC", 0.0, 0.55, "center"),
        (-3.45, 0.0, "E3\n0°", C_BLUE, "#DCEAF5", -0.52, 0.0, "right"),
        (0.0, -3.45, "E4 (180°)", C_VERM, "#FBE4DC", 0.0, -0.58, "center"),
    ]
    for rx, ry, lbl, ec, fc, dx, dy, ha in rods:
        ax_b.add_patch(Circle((rx, ry), 0.35, facecolor=fc, edgecolor=ec, lw=1.2, zorder=3))
        ax_b.text(rx + dx, ry + dy, lbl, fontsize=5.4, fontweight="bold", color=ec, ha=ha, va="center")

    # Rod diameter callout (cleanly above E1)
    ax_b.annotate("", xy=(3.10, 0.85), xytext=(3.80, 0.85), arrowprops=dict(arrowstyle="<->", color=C_INK, lw=0.65))
    ax_b.text(3.45, 1.05, "Ø0.7 mm", fontsize=4.8, color=C_INK, ha="center", va="bottom")

    # Real simulated N=8 crystal in x-y (true positions)
    ax_b.scatter(r_eq[:, 0], r_eq[:, 1], s=18, color=C_VERM, edgecolor=C_INK, lw=0.35, zorder=5)
    ax_b.text(0.0, 0.56, r"$N=8$ ($\sim 0.3$ mm)", fontsize=4.45, color=C_VERM, ha="center", va="bottom")

    # Proposed orthogonal camera views (through 45° diagonal gaps between rods!)
    for ang_deg, clbl in [(45, "Cam A\n(prop.)"), (135, "Cam B\n(3D opt.)")]:
        th = math.radians(ang_deg)
        x1, y1 = 1.9 * math.cos(th), 1.9 * math.sin(th)
        x2, y2 = 4.2 * math.cos(th), 4.2 * math.sin(th)
        ax_b.plot([x1, x2], [y1, y2], color=C_TEAL, lw=0.95, ls="-.", zorder=2)
        ax_b.text(4.55 * math.cos(th), 4.55 * math.sin(th), clbl, fontsize=4.7, color=C_TEAL, ha="center", va="center")

    ax_b.set_xlim(-5.45, 5.45)
    ax_b.set_ylim(-4.85, 4.85)
    ax_b.set_xlabel("$x$ (mm)")
    ax_b.set_ylabel("$y$ (mm)")
    ax_b.set_title("Cross-section ($x$–$y$ at $z = 1.74$ mm, to scale)", pad=6)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)

    # --- Panel (c): Functional instrumentation & signal-flow overview ---
    ax_c = fig.add_subplot(gs[1, :])
    _tag(ax_c, "c", x=-0.02, y=1.03)
    ax_c.set_xlim(0, 12.6)
    ax_c.set_ylim(0, 2.75)
    ax_c.axis("off")

    # Group frames
    ax_c.add_patch(FancyBboxPatch((3.95, 0.44), 2.38, 1.98, boxstyle="round,pad=0.04,rounding_size=0.09",
                                  facecolor=C_WARN, edgecolor=C_VERM, lw=0.95, ls="--", zorder=0))
    ax_c.text(5.14, 2.28, "HV Stage (proposed, interlock)", fontsize=5.0, fontweight="bold", color=C_VERM, ha="center", va="center")

    _src_box(ax_c, 1.05, 1.48, 1.85, 1.15, "Control PC\nInput stream $u_k$\nTracking & Ridge\nreadout (offline)", color=C_INK, fill=C_DIG, fs=5.2)
    _src_box(ax_c, 3.05, 1.48, 1.35, 1.15, "AWG / DAC\n+ Master\nClock\n(low-V)", color=C_BLUE, fill=C_DIG, fs=5.1)
    _amp(ax_c, 5.14, 1.82, "HV", w=0.88, h=0.52, color=C_BLUE)
    ax_c.text(5.14, 1.38, "RF: 500–4000 V pk\n(40–150 Hz vs GND)", fontsize=4.25, color=C_SLATE, ha="center", va="center")
    _amp(ax_c, 5.14, 0.88, "DC", w=0.78, h=0.40, color=C_AMBER)
    ax_c.text(5.14, 0.56, "E5: 100–300 V DC", fontsize=4.25, color=C_SLATE, ha="center", va="center")

    # Trap box
    _src_box(ax_c, 7.65, 1.36, 1.68, 1.38, "5-Electrode\nVertical Trap\nE1–E4 (RF)\nE5 (DC cap)\n8 SiO₂, 1 atm", color=C_INK, fill="white", fs=5.2, lw=1.2)
    # Camera
    _src_box(ax_c, 10.15, 1.48, 1.55, 1.08, "CMOS Camera\n≥80 fps (1 ph.)\n320 fps (virt.-4)\n(proposed)", color=C_TEAL, fill=C_OPT, fs=5.1)
    # Optical readout box
    _src_box(ax_c, 11.88, 1.48, 1.02, 1.08, "3D Track\n& PCA /\nRidge", color=C_INK, fill=C_DIG, fs=5.0)

    # Solid electrical lines
    ax_c.annotate("", xy=(2.37, 1.48), xytext=(1.98, 1.48), arrowprops=dict(arrowstyle="-|>", color=C_INK, lw=1.0, mutation_scale=8))
    ax_c.annotate("", xy=(4.70, 1.82), xytext=(3.73, 1.82), arrowprops=dict(arrowstyle="-|>", color=C_BLUE, lw=1.0, mutation_scale=8))
    ax_c.annotate("", xy=(4.74, 0.88), xytext=(3.73, 1.24), arrowprops=dict(arrowstyle="-|>", color=C_AMBER, lw=1.0, mutation_scale=8))
    # HV thick outputs
    ax_c.annotate("", xy=(6.80, 1.82), xytext=(5.59, 1.82), arrowprops=dict(arrowstyle="-|>", color=C_BLUE, lw=1.7, mutation_scale=9))
    ax_c.text(6.22, 1.98, "HV RF", fontsize=4.8, fontweight="bold", color=C_BLUE, ha="center")
    ax_c.annotate("", xy=(6.80, 0.96), xytext=(5.54, 0.88), arrowprops=dict(arrowstyle="-|>", color=C_AMBER, lw=1.55, mutation_scale=9))
    ax_c.text(6.22, 0.72, "HV DC", fontsize=4.8, fontweight="bold", color=C_AMBER, ha="center")

    # Optical dash-dot line trap -> camera
    _wire(ax_c, [(8.50, 1.48), (9.37, 1.48)], color=C_TEAL, lw=1.25, ls="-.")
    ax_c.text(8.94, 1.63, "Optical", fontsize=4.8, color=C_TEAL, ha="center")
    ax_c.annotate("", xy=(11.36, 1.48), xytext=(10.93, 1.48), arrowprops=dict(arrowstyle="-|>", color=C_INK, lw=1.0, mutation_scale=8))

    # Sync/trigger dashed line from Master Clock -> Camera (cleanly below HV box)
    _wire(ax_c, [(3.05, 0.90), (3.05, 0.22), (10.15, 0.22), (10.15, 0.94)], color=C_TEAL, lw=1.0, ls="--")
    ax_c.annotate("", xy=(10.15, 0.94), xytext=(10.15, 0.74), arrowprops=dict(arrowstyle="-|>", color=C_TEAL, lw=1.0, mutation_scale=8))
    ax_c.text(6.6, 0.05, "Synchronized strobe trigger (80 Hz or 320 Hz; jitter ≤ 0.03 rad)", fontsize=4.9, color=C_TEAL, ha="center", va="bottom")

    # Return arrow to PC (data)
    _wire(ax_c, [(11.88, 2.02), (11.88, 2.57), (1.05, 2.57), (1.05, 2.08)], color=C_SLATE, lw=0.85, ls="-")
    ax_c.annotate("", xy=(1.05, 2.06), xytext=(1.05, 2.26), arrowprops=dict(arrowstyle="-|>", color=C_SLATE, lw=0.85, mutation_scale=7))
    ax_c.text(6.6, 2.61, "Recorded coordinates → offline Ridge regression & calibration (no real-time feedback required in PRC)", fontsize=4.8, color=C_SLATE, ha="center")

    fig.text(0.5, 0.005, "CONCEPTUAL PROPOSED DESIGN — Not built, not construction-ready. Amplitude A is single-rod peak vs GND (adjacent antiphase differential = 2A pk, 4A pk–pk). Qualified HV approval required.",
             fontsize=5.6, color=C_VERM, ha="center", va="bottom", style="italic")

    _save("fig01_apparatus")


# ---------------------------------------------------------------------------
# Figure 2: Six control-mode electrical schematics (IEEE/IEC functional)
# ---------------------------------------------------------------------------

def _draw_circuit_panel(ax, tag, title, eq, mode):
    ax.set_xlim(0, 5.8)
    ax.set_ylim(0, 3.65)
    ax.axis("off")
    # Subtle clean panel frame
    ax.add_patch(Rectangle((0.04, 0.04), 5.72, 3.57, facecolor="white", edgecolor="#CBD5E1", lw=0.75, zorder=0))
    ax.text(0.16, 3.40, f"({tag}) {title}", fontsize=7.0, fontweight="bold", color=C_INK, va="center", ha="left")
    ax.text(0.16, 0.21, eq, fontsize=5.1, color=C_SLATE, va="center", ha="left")

    # Common right-side electrode bus (E1..E5)
    ex = 4.92
    _elec_pin(ax, ex, 2.95, "E1", "0°", C_BLUE)
    _elec_pin(ax, ex, 2.38, "E3", "0°", C_BLUE)
    _elec_pin(ax, ex, 1.80, "E2", "180°", C_VERM)
    _elec_pin(ax, ex, 1.24, "E4", "180°", C_VERM)
    _elec_pin(ax, ex, 0.68, "E5", "DC", C_AMBER)

    if mode in ("am", "dc", "amdc", "tc"):
        # Standard antiphase RF pair driving E1+E3 (0 deg) and E2+E4 (180 deg)
        if mode == "am":
            _src_box(ax, 0.62, 2.66, 0.80, 0.42, r"$u_k(t)$", C_BLUE, C_DIG, 5.3)
            _src_box(ax, 1.52, 2.66, 0.66, 0.42, r"$\Delta A$", C_BLUE, "white", 5.2)
            _sum_node(ax, 2.32, 2.66, signs=("+", "+"))
            _src_box(ax, 2.32, 1.98, 0.68, 0.34, r"$A_0$", C_INK, "white", 5.0)
            _wire(ax, [(1.02, 2.66), (1.19, 2.66)], C_BLUE, 1.0)
            _wire(ax, [(1.85, 2.66), (2.13, 2.66)], C_BLUE, 1.0)
            _wire(ax, [(2.32, 2.15), (2.32, 2.47)], C_INK, 0.95)
            _mul_node(ax, 2.95, 2.66)
            _wire(ax, [(2.51, 2.66), (2.76, 2.66)], C_BLUE, 1.0)
            _src_ac(ax, 2.95, 1.65, r"$\cos\omega_0 t$", r=0.22, color=C_BLUE, pos="bottom")
            _wire(ax, [(2.95, 1.87), (2.95, 2.47)], C_BLUE, 0.95)
            # HV split to 0 deg and 180 deg
            _wire(ax, [(3.14, 2.66), (3.55, 2.66)], C_BLUE, 1.05)
            _junc(ax, 3.35, 2.66, C_BLUE)
            _wire(ax, [(3.35, 2.66), (3.35, 1.52), (3.55, 1.52)], C_VERM, 1.05)
            _amp(ax, 3.92, 2.66, "+HV", w=0.66, h=0.46, color=C_BLUE)
            _amp(ax, 3.92, 1.52, "−HV", w=0.66, h=0.46, color=C_VERM)
            # Static DC E5
            _src_box(ax, 2.32, 0.68, 0.80, 0.36, r"$U_{dc0}$", C_AMBER, "white", 5.0)
            _amp(ax, 3.92, 0.68, "DC", w=0.58, h=0.38, color=C_AMBER)
            _wire(ax, [(2.72, 0.68), (3.63, 0.68)], C_AMBER, 1.0)
        elif mode == "dc":
            _src_ac(ax, 1.25, 2.15, r"$A_0\cos\omega_0 t$", r=0.25, color=C_BLUE)
            _wire(ax, [(1.50, 2.15), (3.32, 2.15)], C_BLUE, 1.05)
            _junc(ax, 3.32, 2.15, C_BLUE)
            _wire(ax, [(3.32, 2.15), (3.32, 2.66), (3.55, 2.66)], C_BLUE, 1.05)
            _wire(ax, [(3.32, 2.15), (3.32, 1.52), (3.55, 1.52)], C_VERM, 1.05)
            _amp(ax, 3.92, 2.66, "+HV", w=0.66, h=0.46, color=C_BLUE)
            _amp(ax, 3.92, 1.52, "−HV", w=0.66, h=0.46, color=C_VERM)
            # Modulated DC cap
            _src_box(ax, 0.62, 0.68, 0.80, 0.40, r"$u_k(t)$", C_AMBER, C_DIG, 5.2)
            _src_box(ax, 1.55, 0.68, 0.68, 0.38, r"$\Delta U$", C_AMBER, "white", 5.1)
            _sum_node(ax, 2.40, 0.68, signs=("+", "+"), color=C_AMBER)
            _src_box(ax, 2.40, 1.28, 0.68, 0.33, r"$U_{dc0}$", C_AMBER, "white", 4.9)
            _wire(ax, [(1.02, 0.68), (1.21, 0.68)], C_AMBER, 1.0)
            _wire(ax, [(1.89, 0.68), (2.21, 0.68)], C_AMBER, 1.0)
            _wire(ax, [(2.40, 1.11), (2.40, 0.87)], C_AMBER, 0.95)
            _amp(ax, 3.92, 0.68, "DC", w=0.58, h=0.38, color=C_AMBER)
            _wire(ax, [(2.59, 0.68), (3.63, 0.68)], C_AMBER, 1.05)
        elif mode == "amdc":
            _src_box(ax, 0.60, 2.25, 0.74, 0.44, r"$u_k(t)$", C_INK, C_DIG, 5.2)
            _junc(ax, 1.15, 2.25, C_INK)
            # Upper AM branch
            _wire(ax, [(0.97, 2.25), (1.15, 2.25), (1.15, 2.68), (1.30, 2.68)], C_BLUE, 1.0)
            _src_box(ax, 1.62, 2.68, 0.62, 0.36, r"$\Delta A$", C_BLUE, "white", 5.0)
            _sum_node(ax, 2.34, 2.68, signs=("+", "+"), color=C_BLUE)
            _src_box(ax, 2.34, 2.13, 0.56, 0.30, r"$A_0$", C_INK, "white", 4.8)
            _wire(ax, [(1.93, 2.68), (2.15, 2.68)], C_BLUE, 0.95)
            _wire(ax, [(2.34, 2.28), (2.34, 2.49)], C_INK, 0.85)
            _mul_node(ax, 2.95, 2.68, color=C_BLUE)
            _wire(ax, [(2.53, 2.68), (2.76, 2.68)], C_BLUE, 0.95)
            _src_ac(ax, 2.95, 1.68, r"$\cos\omega_0 t$", r=0.20, color=C_BLUE, pos="bottom")
            _wire(ax, [(2.95, 1.88), (2.95, 2.49)], C_BLUE, 0.9)
            _wire(ax, [(3.14, 2.68), (3.55, 2.68)], C_BLUE, 1.05)
            _junc(ax, 3.36, 2.68, C_BLUE)
            _wire(ax, [(3.36, 2.68), (3.36, 1.52), (3.55, 1.52)], C_VERM, 1.05)
            _amp(ax, 3.92, 2.68, "+HV", w=0.66, h=0.45, color=C_BLUE)
            _amp(ax, 3.92, 1.52, "−HV", w=0.66, h=0.45, color=C_VERM)
            # Lower DC branch
            _wire(ax, [(1.15, 2.25), (1.15, 0.68), (1.30, 0.68)], C_AMBER, 1.0)
            _src_box(ax, 1.62, 0.68, 0.62, 0.36, r"$\Delta U$", C_AMBER, "white", 5.0)
            _sum_node(ax, 2.34, 0.68, signs=("+", "+"), color=C_AMBER)
            _src_box(ax, 2.34, 1.21, 0.62, 0.30, r"$U_{dc0}$", C_AMBER, "white", 4.7)
            _wire(ax, [(1.93, 0.68), (2.15, 0.68)], C_AMBER, 0.95)
            _wire(ax, [(2.34, 1.06), (2.34, 0.87)], C_AMBER, 0.85)
            _amp(ax, 3.92, 0.68, "DC", w=0.58, h=0.38, color=C_AMBER)
            _wire(ax, [(2.53, 0.68), (3.63, 0.68)], C_AMBER, 1.05)
        else:  # time_code
            _src_box(ax, 0.56, 2.65, 0.66, 0.40, r"$u_k$", C_INK, C_DIG, 5.2)
            _src_box(ax, 0.56, 1.90, 0.66, 0.38, r"$m_j$" "\n320 Hz", C_TEAL, C_OPT, 4.6)
            _mul_node(ax, 1.22, 2.32, r=0.17, color=C_INK)
            _wire(ax, [(0.89, 2.65), (1.22, 2.65), (1.22, 2.49)], C_INK, 0.95)
            _wire(ax, [(0.89, 1.90), (1.22, 1.90), (1.22, 2.15)], C_TEAL, 0.95)
            _junc(ax, 1.56, 2.32, C_INK)
            _wire(ax, [(1.39, 2.32), (1.56, 2.32)], C_INK, 0.95)
            # Upper AM
            _wire(ax, [(1.56, 2.32), (1.56, 2.68), (1.72, 2.68)], C_BLUE, 0.95)
            _src_box(ax, 1.99, 2.68, 0.52, 0.34, r"$\Delta A$", C_BLUE, "white", 4.7)
            _sum_node(ax, 2.58, 2.68, r=0.16, signs=("+", "+"), color=C_BLUE)
            _wire(ax, [(2.25, 2.68), (2.42, 2.68)], C_BLUE, 0.9)
            _mul_node(ax, 3.06, 2.68, r=0.16, color=C_BLUE)
            _wire(ax, [(2.74, 2.68), (2.90, 2.68)], C_BLUE, 0.9)
            _src_ac(ax, 3.06, 1.72, r"$\cos\omega_0 t$", r=0.18, color=C_BLUE, pos="bottom")
            _wire(ax, [(3.06, 1.90), (3.06, 2.52)], C_BLUE, 0.85)
            _wire(ax, [(3.22, 2.68), (3.55, 2.68)], C_BLUE, 1.05)
            _junc(ax, 3.38, 2.68, C_BLUE)
            _wire(ax, [(3.38, 2.68), (3.38, 1.52), (3.55, 1.52)], C_VERM, 1.05)
            _amp(ax, 3.92, 2.68, "+HV", w=0.64, h=0.44, color=C_BLUE)
            _amp(ax, 3.92, 1.52, "−HV", w=0.64, h=0.44, color=C_VERM)
            # Lower DC
            _wire(ax, [(1.56, 2.32), (1.56, 0.68), (1.72, 0.68)], C_AMBER, 0.95)
            _src_box(ax, 1.99, 0.68, 0.52, 0.34, r"$\Delta U$", C_AMBER, "white", 4.7)
            _sum_node(ax, 2.58, 0.68, r=0.16, signs=("+", "+"), color=C_AMBER)
            _wire(ax, [(2.25, 0.68), (2.42, 0.68)], C_AMBER, 0.9)
            _amp(ax, 3.92, 0.68, "DC", w=0.58, h=0.38, color=C_AMBER)
            _wire(ax, [(2.74, 0.68), (3.63, 0.68)], C_AMBER, 1.05)
            # Strobe callout
            _wire(ax, [(0.56, 1.71), (0.56, 1.08)], C_TEAL, 0.9, ls="--")
            ax.text(0.56, 0.93, "320 Hz\ncam trig.", fontsize=4.3, color=C_TEAL, ha="center", va="top")

        # Shared electrode buses for E1,E3 (0 deg) and E2,E4 (180 deg) and E5 (DC)
        _wire(ax, [(4.25, 2.66), (4.54, 2.66)], C_BLUE, 1.55)
        _junc(ax, 4.54, 2.66, C_BLUE, 0.05)
        _wire(ax, [(4.54, 2.66), (4.54, 2.95), (4.83, 2.95)], C_BLUE, 1.55)
        _wire(ax, [(4.54, 2.66), (4.54, 2.38), (4.83, 2.38)], C_BLUE, 1.55)

        _wire(ax, [(4.25, 1.52), (4.54, 1.52)], C_VERM, 1.55)
        _junc(ax, 4.54, 1.52, C_VERM, 0.05)
        _wire(ax, [(4.54, 1.52), (4.54, 1.80), (4.83, 1.80)], C_VERM, 1.55)
        _wire(ax, [(4.54, 1.52), (4.54, 1.24), (4.83, 1.24)], C_VERM, 1.55)

        _wire(ax, [(4.21, 0.68), (4.83, 0.68)], C_AMBER, 1.45)

    elif mode == "fm":
        # Continuous-phase DDS/VCO
        _src_box(ax, 0.58, 2.48, 0.72, 0.42, r"$u_k(t)$", C_BLUE, C_DIG, 5.2)
        _src_box(ax, 1.38, 2.48, 0.56, 0.36, r"$\Delta f$", C_BLUE, "white", 5.0)
        _sum_node(ax, 2.08, 2.48, r=0.17, signs=("+", "+"), color=C_BLUE)
        _src_box(ax, 2.08, 1.92, 0.56, 0.30, r"$f_0$", C_INK, "white", 4.9)
        _wire(ax, [(0.94, 2.48), (1.10, 2.48)], C_BLUE, 1.0)
        _wire(ax, [(1.66, 2.48), (1.91, 2.48)], C_BLUE, 1.0)
        _wire(ax, [(2.08, 2.07), (2.08, 2.31)], C_INK, 0.9)
        _src_box(ax, 2.86, 2.48, 0.96, 0.54, "DDS / VCO\n" r"$\phi=\!\int 2\pi f\,dt$", C_BLUE, C_DIG, 4.7)
        _wire(ax, [(2.25, 2.48), (2.38, 2.48)], C_BLUE, 1.0)
        # Split to +HV and -HV
        _wire(ax, [(3.34, 2.48), (3.56, 2.48)], C_BLUE, 1.0)
        _junc(ax, 3.44, 2.48, C_BLUE)
        _wire(ax, [(3.44, 2.48), (3.44, 1.52), (3.56, 1.52)], C_VERM, 1.0)
        _amp(ax, 3.92, 2.48, "+HV", w=0.66, h=0.44, color=C_BLUE)
        _amp(ax, 3.92, 1.52, "−HV", w=0.66, h=0.44, color=C_VERM)
        # Fixed DC E5
        _src_box(ax, 2.08, 0.68, 0.72, 0.36, r"$U_{dc0}$", C_AMBER, "white", 5.0)
        _amp(ax, 3.92, 0.68, "DC", w=0.58, h=0.38, color=C_AMBER)
        _wire(ax, [(2.44, 0.68), (3.63, 0.68)], C_AMBER, 1.0)
        # Independent fixed 80 Hz clock warning
        _src_box(ax, 0.88, 1.32, 1.15, 0.42, "Fixed 80 Hz\nclock (cam.)", C_TEAL, C_OPT, 4.6)
        _wire(ax, [(1.46, 1.32), (2.86, 1.32)], C_TEAL, 0.85, ls="--")
        ax.text(2.38, 1.15, "phase slips vs carrier", fontsize=4.2, color=C_TEAL, ha="center")
        # Buses
        _wire(ax, [(4.25, 2.48), (4.54, 2.48)], C_BLUE, 1.55)
        _junc(ax, 4.54, 2.48, C_BLUE, 0.05)
        _wire(ax, [(4.54, 2.48), (4.54, 2.95), (4.83, 2.95)], C_BLUE, 1.55)
        _wire(ax, [(4.54, 2.48), (4.54, 2.38), (4.83, 2.38)], C_BLUE, 1.55)
        _wire(ax, [(4.25, 1.52), (4.54, 1.52)], C_VERM, 1.55)
        _junc(ax, 4.54, 1.52, C_VERM, 0.05)
        _wire(ax, [(4.54, 1.52), (4.54, 1.80), (4.83, 1.80)], C_VERM, 1.55)
        _wire(ax, [(4.54, 1.52), (4.54, 1.24), (4.83, 1.24)], C_VERM, 1.55)
        _wire(ax, [(4.21, 0.68), (4.83, 0.68)], C_AMBER, 1.45)

    elif mode == "dipole":
        # CRITICAL: E1 and E3 are NOT shorted! Separate HV summers HV1 and HV3!
        _src_box(ax, 0.56, 2.08, 0.68, 0.42, r"$u_k(t)$", C_INK, C_DIG, 5.1)
        _junc(ax, 1.08, 2.08, C_INK)
        # Carrier
        _src_ac(ax, 1.65, 2.66, r"$A_0\cos\omega_0 t$", r=0.20, color=C_BLUE)
        # Dipole + / - gains (clean single branch straight into +ΔUd u)
        _wire(ax, [(0.90, 2.08), (1.08, 2.08)], C_INK, 0.95)
        _wire(ax, [(1.08, 2.08), (1.08, 2.15), (1.36, 2.15)], C_BLUE, 0.95)
        _wire(ax, [(1.08, 2.08), (1.08, 0.68), (1.38, 0.68)], C_AMBER, 0.95)
        _src_box(ax, 1.72, 2.15, 0.72, 0.30, r"$+\Delta U_d u$", C_BLUE, "white", 4.5)
        # Clean summers for E1 (+ΔUd) and E3 (-ΔUd)
        _sum_node(ax, 2.95, 2.95, r=0.16, signs=("+", "+"), color=C_BLUE)
        _sum_node(ax, 2.95, 2.38, r=0.16, signs=("+", "−"), color=C_BLUE)
        # Carrier feeds both E1 and E3 summers + E2,E4 inverter
        _wire(ax, [(1.85, 2.66), (2.46, 2.66)], C_BLUE, 0.95)
        _junc(ax, 2.46, 2.66, C_BLUE, 0.048)
        _wire(ax, [(2.46, 2.66), (2.46, 2.95), (2.79, 2.95)], C_BLUE, 0.95)
        _wire(ax, [(2.46, 2.66), (2.46, 2.38), (2.79, 2.38)], C_BLUE, 0.95)
        _wire(ax, [(2.46, 2.66), (2.46, 1.52), (3.55, 1.52)], C_VERM, 0.95)
        # Dipole signal crosses with non-connecting jump bridge over E2,E4 carrier wire
        _wire(ax, [(2.08, 2.15), (2.35, 2.15)], C_INK, 0.9)
        _jump_h(ax, 2.46, 2.15, r=0.09, color=C_INK, lw=0.95)
        _wire(ax, [(2.57, 2.15), (2.95, 2.15)], C_INK, 0.9)
        _junc(ax, 2.69, 2.15, C_INK, 0.045)
        _wire(ax, [(2.95, 2.15), (2.95, 2.22)], C_INK, 0.9)
        _wire(ax, [(2.69, 2.15), (2.69, 2.74), (2.95, 2.74), (2.95, 2.79)], C_INK, 0.85)

        # INDEPENDENT amplifiers HV1 -> E1, HV3 -> E3
        _amp(ax, 3.92, 2.95, "HV1", w=0.66, h=0.40, color=C_BLUE)
        _amp(ax, 3.92, 2.38, "HV3", w=0.66, h=0.40, color=C_BLUE)
        _amp(ax, 3.92, 1.52, "−HV", w=0.66, h=0.42, color=C_VERM)
        _wire(ax, [(3.11, 2.95), (3.59, 2.95)], C_BLUE, 1.0)
        _wire(ax, [(3.11, 2.38), (3.59, 2.38)], C_BLUE, 1.0)
        _wire(ax, [(4.25, 2.95), (4.83, 2.95)], C_BLUE, 1.55)
        _wire(ax, [(4.25, 2.38), (4.83, 2.38)], C_BLUE, 1.55)
        # Note E1 != E3
        ax.text(4.53, 2.665, r"$\neq$", fontsize=6.8, fontweight="bold", color=C_VERM, ha="center", va="center")
        # E2,E4 shared
        _wire(ax, [(4.25, 1.52), (4.54, 1.52)], C_VERM, 1.55)
        _junc(ax, 4.54, 1.52, C_VERM, 0.05)
        _wire(ax, [(4.54, 1.52), (4.54, 1.80), (4.83, 1.80)], C_VERM, 1.55)
        _wire(ax, [(4.54, 1.52), (4.54, 1.24), (4.83, 1.24)], C_VERM, 1.55)
        # Modulated DC E5
        _src_box(ax, 1.72, 0.68, 0.68, 0.34, r"$\Delta U$", C_AMBER, "white", 4.9)
        _sum_node(ax, 2.52, 0.68, r=0.16, signs=("+", "+"), color=C_AMBER)
        _wire(ax, [(2.06, 0.68), (2.36, 0.68)], C_AMBER, 0.95)
        _amp(ax, 3.92, 0.68, "DC", w=0.58, h=0.38, color=C_AMBER)
        _wire(ax, [(2.68, 0.68), (3.63, 0.68)], C_AMBER, 1.0)
        _wire(ax, [(4.21, 0.68), (4.83, 0.68)], C_AMBER, 1.45)

    # Common reference GND marker in lower-left corner
    _gnd(ax, 0.32, 0.62, 0.62, color=C_SLATE)


def fig02_six_control_circuits() -> None:
    fig, axes = plt.subplots(2, 3, figsize=(9.6, 5.95), gridspec_kw=dict(hspace=0.09, wspace=0.06))
    specs = [
        ("a", "AM (RF amplitude)", r"$U_{1,3}=(A_0+\Delta A\,u)\cos\omega_0 t,\; U_5=U_{dc0}$", "am"),
        ("b", "DC (end-cap bias)", r"$U_{1,3}=A_0\cos\omega_0 t,\; U_5=U_{dc0}+\Delta U\,u$", "dc"),
        ("c", "AM + DC (combined)", r"$U_{1,3}=(A_0+\Delta A\,u)\cos\omega_0 t,\; U_5=U_{dc0}+\Delta U\,u$", "amdc"),
        ("d", "FM (continuous phase)", r"$f(t)=f_0+\Delta f\,u,\; \phi(t)=\int 2\pi f\,dt,\; U_5=U_{dc0}$", "fm"),
        ("e", "Dipole + DC (indep. E1, E3)", r"$U_{1,3}=A_0\cos\omega_0 t \pm \Delta U_d\,u,\; U_5=U_{dc0}+\Delta U\,u$", "dipole"),
        ("f", "Time Coding (4 virt. slots)", r"$u_{\mathrm{eff}}=u_k m_j\;(320\text{ Hz}) \rightarrow \text{AM+DC}$", "tc"),
    ]
    for ax, sp in zip(axes.flat, specs):
        _draw_circuit_panel(ax, *sp)
    fig.suptitle("Proposed conceptual electrical schematics of six V0.4 control modes  (not construction-ready)",
                 fontsize=9.0, fontweight="bold", color=C_INK, y=0.985)
    fig.text(0.5, 0.012,
             "Nominal V0.4: $A_0=2500$ V pk vs GND, $f_0=80$ Hz, $U_{dc0}=260$ V, $\\Delta A=125$ V, $\\Delta U=8$ V, $\\Delta f=2$ Hz, $\\Delta U_d=5$ V. "
             "In all panels $U_{2,4}=-A_0\\cos\\phi(t)$ (except AM/AM+DC/Time Coding: $-(A_0+\\Delta A u_{\\mathrm{eff}})\\cos\\omega_0 t$). "
             "Dots (●) mark junctions; arcs mark non-connecting crossings. Thick lines denote HV outputs.",
             fontsize=5.6, color=C_SLATE, ha="center")
    _save("fig02_six_control_circuits")


# ---------------------------------------------------------------------------
# Figure 3: Quantitative V0.4 waveforms + detailed Time Coding zoom
# ---------------------------------------------------------------------------

def fig03_waveforms(data: dict[str, np.ndarray]) -> None:
    t = data["t_ms"]
    fig = plt.figure(figsize=(8.6, 7.6))
    gs = fig.add_gridspec(6, 2, height_ratios=[1.0, 1.0, 1.0, 0.25, 0.72, 0.78], hspace=0.58, wspace=0.28)

    sym_bounds = [12.5 * k for k in range(7)]

    def _add_bounds(ax, tmax=75.0):
        for xb in sym_bounds:
            if xb <= tmax:
                ax.axvline(xb, color="#CBD5E1", lw=0.6, ls=":", zorder=0)
        ax.set_xlim(0, tmax)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # (a) AM
    a = fig.add_subplot(gs[0, 0])
    _tag(a, "a", x=-0.13, y=1.02)
    a.plot(t, data["U1_am"] * 1e-3, color=C_BLUE, lw=0.75, label=r"$U_{1,3}(t)$")
    a.plot(t, data["A_am"] * 1e-3, color=C_VERM, lw=1.15, ls="--", label=r"$\pm(A_0+\Delta A u)$")
    a.plot(t, -data["A_am"] * 1e-3, color=C_VERM, lw=1.15, ls="--")
    _add_bounds(a)
    a.set_ylabel("AM: $U_{1,3}$ (kV)")
    a.set_ylim(-3.2, 4.15)
    a.legend(frameon=False, loc="upper right", ncol=2, fontsize=5.3)

    # (b) DC (end-cap)
    b = fig.add_subplot(gs[0, 1])
    _tag(b, "b", x=-0.13, y=1.02)
    b.plot(t, data["U5_dc_ideal"], color=C_AMBER, lw=1.3, label="Ideal step")
    b.plot(t, data["U5_dc_lpf"], color=C_INK, lw=1.05, ls="--", label=r"$\tau_{\mathrm{LPF}}=2$ ms")
    _add_bounds(b)
    b.set_ylabel("DC: $U_5$ (V)")
    b.set_ylim(249, 273)
    b.legend(frameon=False, loc="upper right", ncol=2, fontsize=5.3)

    # (c) AM + DC
    c = fig.add_subplot(gs[1, 0])
    _tag(c, "c", x=-0.13, y=1.02)
    c.plot(t, data["A_am"] * 1e-3, color=C_BLUE, lw=1.3, label="RF env. (left)")
    c.set_ylabel("AM+DC: $A$ (kV)", color=C_BLUE)
    c2 = c.twinx()
    c2.spines["top"].set_visible(False)
    c2.plot(t, data["U5_dc_ideal"], color=C_AMBER, lw=1.2, ls="--", label="$U_5$ DC (right)")
    c2.set_ylabel("$U_5$ (V)", color=C_AMBER)
    _add_bounds(c)
    c.set_ylim(2.35, 2.71)
    c2.set_ylim(250, 275)
    c.legend(frameon=False, loc="upper left", fontsize=5.1)
    c2.legend(frameon=False, loc="upper right", fontsize=5.1)

    # (d) FM (frequency + continuous phase slip vs fixed 80 Hz strobe)
    d = fig.add_subplot(gs[1, 1])
    _tag(d, "d", x=-0.13, y=1.02)
    d.step(t, data["f_fm"], where="post", color=C_BLUE, lw=1.3, label=r"$f(t)$ (Hz)")
    # Phase difference vs fixed 80 Hz carrier in radians
    dph = data["ph_fm"] - 2.0 * np.pi * 80.0 * (t * 1e-3)
    d2 = d.twinx()
    d2.spines["top"].set_visible(False)
    d2.plot(t, dph, color=C_VERM, lw=1.15, ls="--", label=r"$\Delta\phi$ vs 80 Hz")
    d2.set_ylabel(r"$\Delta\phi$ (rad)", color=C_VERM)
    _add_bounds(d)
    d.set_ylabel("FM: $f$ (Hz)", color=C_BLUE)
    d.set_ylim(77.4, 83.4)
    d2.set_ylim(-0.06, 0.165)
    d.legend(frameon=False, loc="upper left", fontsize=5.1)
    d2.legend(frameon=False, loc="upper right", fontsize=5.1)

    # (e) Dipole + DC (full width row 2)
    e = fig.add_subplot(gs[2, :])
    _tag(e, "e", x=-0.055, y=1.02)
    e.plot(t, data["U13_diff"], color=C_BLUE, lw=1.35, label=r"$U_1 - U_3 = 2\Delta U_{\mathrm{dip}}\,u(t)$ (E1$\neq$E3)")
    e.set_ylabel(r"Dipole: $U_1-U_3$ (V)", color=C_BLUE)
    e.set_xlabel("Time (ms)  —  6 input symbols at $T = 12.5$ ms ($f_0 = 80$ Hz)")
    e2 = e.twinx()
    e2.spines["top"].set_visible(False)
    e2.plot(t, data["U5_dc_ideal"], color=C_AMBER, lw=1.15, ls="--", label=r"$U_5(t)$ DC cap")
    e2.set_ylabel("$U_5$ (V)", color=C_AMBER)
    _add_bounds(e)
    e.set_ylim(-11.8, 15.8)
    e2.set_ylim(250, 276)
    e.legend(frameon=False, loc="upper left", fontsize=5.6)
    e2.legend(frameon=False, loc="upper right", fontsize=5.6)

    # --- (f) Detailed Time Coding zoom: first 3 symbols = 37.5 ms = 12 slots ---
    m3 = t <= 37.5
    tz = t[m3]
    slot_t = data["slot_t_ms"][data["slot_t_ms"] <= 37.51]

    # Top track of (f): held symbol u_k and fixed mask m_j
    f1 = fig.add_subplot(gs[4, :])
    _tag(f1, "f", x=-0.055, y=1.12)
    f1.set_title("Time Coding zoom (3 symbols = 37.5 ms; 4 virtual-node slots/symbol at 320 Hz; same 8 particles)", fontsize=7.6, fontweight="bold", pad=4)
    f1.step(tz, data["u_step"][m3], where="post", color=C_INK, lw=1.35, label=r"Input symbol $u_k$")
    f1.step(tz, data["mask"][m3], where="post", color=C_TEAL, lw=1.15, ls="--", label=r"Fixed mask $m_j$ ($\pm 0.7..1.0$)")
    for xs in slot_t:
        f1.axvline(xs, color=C_TEAL, lw=0.55, ls=":", alpha=0.65)
    _add_bounds(f1, 37.5)
    f1.set_ylabel("Normalized")
    f1.set_ylim(-1.25, 1.78)
    f1.set_xticklabels([])
    f1.legend(frameon=False, loc="upper right", ncol=2, fontsize=5.5)

    # Bottom track of (f): RF envelope + U5 + actual simulated N=8 crystal response + 320 fps strobe markers
    f2 = fig.add_subplot(gs[5, :])
    f2.plot(tz, data["A_tc"][m3] - 2500.0, color=C_BLUE, lw=1.25, label=r"$\Delta A(t) = 125\,u_k m_j$ (V)")
    f2.plot(tz, (data["U5_tc_lpf"][m3] - 260.0) * (125.0 / 8.0), color=C_AMBER, lw=0.95, ls="--", label=r"$\Delta U_5$ ($\tau=0.5$ ms, scaled)")
    f2.set_ylabel("Drive mod. (V)", color=C_BLUE)
    f2.set_xlabel("Time (ms)  —  teal markers: 320 fps camera triggers (4 virtual nodes per symbol)")
    f2r = f2.twinx()
    f2r.spines["top"].set_visible(False)
    sel = data["slot_t_ms"] <= 37.51
    f2r.plot(data["slot_t_ms"][sel], data["dz_com_slots"][sel], "o-", color=C_VERM, ms=3.8, lw=1.15, label=r"Sim. $N=8$ $\Delta z_{\mathrm{com}}$ ($\mu$m)")
    f2r.set_ylabel(r"Sim. $\Delta z_{\mathrm{com}}$ ($\mu$m)", color=C_VERM)
    for xs in slot_t:
        f2.axvline(xs, color=C_TEAL, lw=0.6, ls=":", alpha=0.75)
        f2.plot(xs, -125.0, marker="^", color=C_TEAL, ms=3.6, clip_on=False, zorder=6)
    _add_bounds(f2, 37.5)
    f2.set_ylim(-142, 200)
    f2.legend(frameon=False, loc="upper left", ncol=2, fontsize=5.2)
    f2r.legend(frameon=False, loc="upper right", fontsize=5.2)

    fig.suptitle("Quantitative V0.4 control waveforms  ($u = [0.85, -0.60, 0.35, -0.90, 0.50, -0.25]$, gain $= 1.0$)",
                 fontsize=9.0, fontweight="bold", y=0.975)
    _save("fig03_waveforms")


# ---------------------------------------------------------------------------
# Figure 4: Universal 4-channel programmable architecture + switching matrix
# ---------------------------------------------------------------------------

def fig04_universal_architecture() -> None:
    fig = plt.figure(figsize=(9.2, 5.45))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.48, 0.72], hspace=0.14)

    ax = fig.add_subplot(gs[0])
    _tag(ax, "a", x=-0.01, y=1.01)
    ax.set_xlim(0, 14.0)
    ax.set_ylim(0, 5.15)
    ax.axis("off")

    # Background domain zones (flat, restrained)
    ax.add_patch(FancyBboxPatch((0.15, 0.55), 3.35, 4.18, boxstyle="round,pad=0.04,rounding_size=0.10",
                                facecolor=C_DIG, edgecolor=C_BLUE, lw=0.9, ls="-", zorder=0))
    ax.text(1.82, 4.55, "Digital control domain (low-V)", fontsize=5.8, fontweight="bold", color=C_BLUE, ha="center")

    ax.add_patch(FancyBboxPatch((3.95, 0.55), 4.05, 4.18, boxstyle="round,pad=0.04,rounding_size=0.10",
                                facecolor=C_WARN, edgecolor=C_VERM, lw=1.0, ls="--", zorder=0))
    ax.text(5.97, 4.55, "Proposed HV amplifier & safety enclosure", fontsize=5.8, fontweight="bold", color=C_VERM, ha="center")

    ax.add_patch(FancyBboxPatch((10.65, 0.55), 3.20, 4.18, boxstyle="round,pad=0.04,rounding_size=0.10",
                                facecolor=C_OPT, edgecolor=C_TEAL, lw=0.9, ls="-", zorder=0))
    ax.text(12.25, 4.55, "Optical readout & ML", fontsize=5.8, fontweight="bold", color=C_TEAL, ha="center")

    # PC / FPGA controller
    _src_box(ax, 1.15, 3.05, 1.65, 2.20,
             "PC / FPGA\nMode Selector\n\n• AM / DC / AM+DC\n• FM (cont. DDS)\n• Dipole + DC\n• Time Coding\n\nNo rewiring!",
             color=C_INK, fill="white", fs=5.2, lw=1.1)

    # 4 independent low-voltage DAC channels
    dacs = [(3.85, "DAC1\n(E1)", C_BLUE), (3.00, "DAC2\n(E3)", C_BLUE), (2.15, "DAC3\n(E2, E4)", C_VERM), (1.30, "DAC4\n(E5)", C_AMBER)]
    for y, lbl, col in dacs:
        _src_box(ax, 2.86, y, 0.92, 0.56, lbl, color=col, fill="white", fs=4.9, lw=0.95)
        _wire(ax, [(1.99, min(max(y, 2.10), 4.00)), (2.40, y)], color=C_INK, lw=0.85)
        # Low-V coaxial to HV amplifier
        _wire(ax, [(3.32, y), (4.48, y)], color=col, lw=1.0)

    # HV amplifiers inside safety boundary (4 independent channels!)
    amps = [
        (3.85, "HV-A1", "500–4000 V pk", C_BLUE),
        (3.00, "HV-A3", "500–4000 V pk", C_BLUE),
        (2.15, "HV-A24", "500–4000 V pk", C_VERM),
        (1.30, "HV-A5", "100–300 V DC", C_AMBER),
    ]
    for y, lbl, sub, col in amps:
        _amp(ax, 4.92, y, lbl, w=0.88, h=0.52, color=col, lw=1.25)
        ax.text(5.78, y + 0.16, sub, fontsize=4.6, color=C_SLATE, ha="center", va="bottom")

    # 1000:1 calibrated HV monitor dividers -> Scope/ADC
    _src_box(ax, 6.95, 2.58, 1.32, 2.65,
             "1000:1 HV\nMonitor Probes\n&\nSafety Interlock\n\n• Discharge relay\n• Current limit\n• Shield switch\n(proposed)",
             color=C_VERM, fill="white", fs=4.65, lw=0.9)
    for y, col in [(3.85, C_BLUE), (3.00, C_BLUE), (2.15, C_VERM), (1.30, C_AMBER)]:
        _wire(ax, [(5.36, y), (6.28, y)], color=col, lw=1.5)
        _junc(ax, 6.08, y, col, 0.05)

    # Unchanged 5-electrode vertical trap
    _src_box(ax, 9.35, 2.58, 1.72, 2.95, "", color=C_INK, fill="white", lw=1.25)
    ax.text(9.35, 4.22, "Unchanged 5-Electrode Trap", fontsize=5.15, fontweight="bold", color=C_INK, ha="center")
    _elec_pin(ax, 8.62, 3.85, "E1 (+x, 0°)", "", C_BLUE)
    _elec_pin(ax, 8.62, 3.00, "E3 (−x, 0°)", "", C_BLUE)
    _elec_pin(ax, 8.62, 2.38, "E2 (+y, 180°)", "", C_VERM)
    _elec_pin(ax, 8.62, 1.92, "E4 (−y, 180°)", "", C_VERM)
    _elec_pin(ax, 8.62, 1.30, "E5 (cap, DC)", "", C_AMBER)
    # Connections from HV stage to trap (E1,E3 INDEPENDENT!)
    _wire(ax, [(7.61, 3.85), (8.53, 3.85)], C_BLUE, 1.65)
    _wire(ax, [(7.61, 3.00), (8.53, 3.00)], C_BLUE, 1.65)
    ax.text(8.08, 3.43, r"indep." "\n" r"(E1$\neq$E3)", fontsize=4.4, color=C_VERM, ha="center", va="center")
    # HV-A24 feeds E2 and E4 together
    _wire(ax, [(7.61, 2.15), (8.18, 2.15)], C_VERM, 1.65)
    _junc(ax, 8.18, 2.15, C_VERM, 0.05)
    _wire(ax, [(8.18, 2.15), (8.18, 2.38), (8.53, 2.38)], C_VERM, 1.65)
    _wire(ax, [(8.18, 2.15), (8.18, 1.92), (8.53, 1.92)], C_VERM, 1.65)
    _wire(ax, [(7.61, 1.30), (8.53, 1.30)], C_AMBER, 1.55)
    # Note inside trap (zorder above box fill)
    ax.text(9.45, 0.86, r"8 SiO$_2$ (40 $\mu$m), 1 atm air" "\n" r"$r_0=3.1$ mm, $\tau_{\mathrm{LPF}}\leq 5$ ms", fontsize=4.3, color=C_SLATE, ha="center", va="center", zorder=6)

    # Monitor return line (calibrated trace -> PC)
    _wire(ax, [(6.95, 1.25), (6.95, 0.30), (1.15, 0.30), (1.15, 1.93)], color=C_SLATE, lw=0.85, ls="-")
    ax.annotate("", xy=(1.15, 1.95), xytext=(1.15, 1.60), arrowprops=dict(arrowstyle="-|>", color=C_SLATE, lw=0.85, mutation_scale=7))
    ax.text(4.2, 0.34, "Calibrated voltage traces (for absolute A, U_dc & phase metrology)", fontsize=4.7, color=C_SLATE, ha="center", va="bottom")

    # Optical readout & ML domain
    _wire(ax, [(10.22, 2.95), (11.02, 2.95)], color=C_TEAL, lw=1.35, ls="-.")
    ax.text(10.42, 3.12, "Opt.", fontsize=4.6, color=C_TEAL, ha="center")
    _src_box(ax, 11.78, 2.95, 1.48, 1.05, "CMOS Camera\n80 / 320 fps\n(3D view prop.)", color=C_TEAL, fill="white", fs=5.0)
    _src_box(ax, 11.78, 1.45, 1.48, 0.92, "Tracking\nPCA / Ridge\nRecal. (300–900)", color=C_INK, fill="white", fs=4.9)
    ax.annotate("", xy=(11.78, 1.92), xytext=(11.78, 2.42), arrowprops=dict(arrowstyle="-|>", color=C_INK, lw=0.95, mutation_scale=8))

    # Master clock / camera trigger (dashed teal)
    _wire(ax, [(1.15, 4.16), (1.15, 4.92), (12.95, 4.92), (12.95, 2.95), (12.53, 2.95)], color=C_TEAL, lw=1.0, ls="--")
    ax.annotate("", xy=(12.52, 2.95), xytext=(12.74, 2.95), arrowprops=dict(arrowstyle="-|>", color=C_TEAL, lw=1.0, mutation_scale=8))
    ax.text(7.0, 4.98, "Master clock & software-selected camera strobe (80 Hz standard / 320 Hz Time Coding)", fontsize=5.0, color=C_TEAL, ha="center")

    # Legend strip at bottom of panel (a)
    _wire(ax, [(8.5, 0.25), (9.05, 0.25)], C_BLUE, 1.65)
    ax.text(9.15, 0.25, "HV output", fontsize=4.8, va="center", color=C_INK)
    _wire(ax, [(10.15, 0.25), (10.70, 0.25)], C_INK, 0.95)
    ax.text(10.80, 0.25, "Low-V signal", fontsize=4.8, va="center", color=C_INK)
    _wire(ax, [(11.88, 0.25), (12.43, 0.25)], C_TEAL, 1.0, ls="--")
    ax.text(12.53, 0.25, "Sync/trig.", fontsize=4.8, va="center", color=C_INK)
    _wire(ax, [(13.30, 0.25), (13.70, 0.25)], C_TEAL, 1.25, ls="-.")
    ax.text(13.76, 0.25, "Opt.", fontsize=4.8, va="center", color=C_INK)

    # --- Panel (b): Software mode-switching matrix ---
    ax_t = fig.add_subplot(gs[1])
    _tag(ax_t, "b", x=-0.01, y=1.04)
    ax_t.axis("off")
    cols = ["Mode", "DAC1 → E1 (+x)", "DAC2 → E3 (−x)", "DAC3 → E2,E4 (±y)", "DAC4 → E5 (cap)", "Camera (fps)"]
    rows = [
        ["AM", r"$(A_0+\Delta A u)\cos\omega_0 t$", "= DAC1", r"$-(A_0+\Delta A u)\cos\omega_0 t$", r"$U_{dc0}$", "80"],
        ["DC (Cap)", r"$A_0\cos\omega_0 t$", "= DAC1", r"$-A_0\cos\omega_0 t$", r"$U_{dc0}+\Delta U u$", "80"],
        ["AM + DC", r"$(A_0+\Delta A u)\cos\omega_0 t$", "= DAC1", r"$-(A_0+\Delta A u)\cos\omega_0 t$", r"$U_{dc0}+\Delta U u$", "80"],
        ["FM", r"$A_0\cos\phi(t)$", "= DAC1", r"$-A_0\cos\phi(t)$", r"$U_{dc0}$", "80 (fixed)"],
        ["Dipole + DC", r"$A_0\cos\omega_0 t + \Delta U_d u$", r"$A_0\cos\omega_0 t - \Delta U_d u$", r"$-A_0\cos\omega_0 t$", r"$U_{dc0}+\Delta U u$", "80"],
        ["Time Coding", r"$(A_0+\Delta A u_k m_j)\cos\omega_0 t$", "= DAC1", r"$-(A_0+\Delta A u_k m_j)\cos\omega_0 t$", r"$U_{dc0}+\Delta U u_k m_j$", "320 (4 slots)"],
    ]
    tbl = ax_t.table(cellText=rows, colLabels=cols, loc="center", cellLoc="center", bbox=[0.0, 0.0, 1.0, 0.96])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(5.65)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#CBD5E1")
        cell.set_linewidth(0.6)
        if r == 0:
            cell.set_facecolor(C_LIGHT)
            cell.set_text_props(fontweight="bold", color=C_INK)
        elif r == 5:
            cell.set_facecolor("#FFF8F2")  # subtle highlight for E1 != E3
        elif r == 6:
            cell.set_facecolor("#F2FAF7")  # subtle highlight for 320 fps
        else:
            cell.set_facecolor("white")

    fig.suptitle("Proposed universal 4-channel programmable architecture  (single trap, software mode switching)",
                 fontsize=9.0, fontweight="bold", y=0.985)
    _save("fig04_universal_architecture")


def main() -> None:
    recompute = "--recompute" in sys.argv
    needed = [DATA_EXP / "trap_eq8_coords.csv", DATA_EXP / "waveforms_v04_sample.csv", DATA_EXP / "timecode_slots.csv"]
    if recompute or not all(p.exists() for p in needed):
        print("[v04_exp] Computing exact V0.4 trap equilibrium & waveforms...", flush=True)
        r_eq, data = compute_and_save_data()
    else:
        print("[v04_exp] Loading cached V0.4 provenance CSVs...", flush=True)
        r_eq, data = load_cached_data()

    fig01_apparatus(r_eq)
    print("[v04_exp] Saved fig01_apparatus.{pdf,svg,png}", flush=True)
    fig02_six_control_circuits()
    print("[v04_exp] Saved fig02_six_control_circuits.{pdf,svg,png}", flush=True)
    fig03_waveforms(data)
    print("[v04_exp] Saved fig03_waveforms.{pdf,svg,png}", flush=True)
    fig04_universal_architecture()
    print("[v04_exp] Saved fig04_universal_architecture.{pdf,svg,png}", flush=True)


if __name__ == "__main__":
    main()
