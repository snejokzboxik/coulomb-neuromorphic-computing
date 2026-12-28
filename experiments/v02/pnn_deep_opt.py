"""Architecture B: Deep 2-stage matched-budget adaptive PNN optimization (9 electrodes).

Budget per condition (STRICTLY equal, NEVER touching test split during search):
  160 evaluations = 60 LHS global screen + 100 coordinate-pattern local refinement steps
  on validation error ONLY.

Evaluates:
  - fixed baseline
  - gain_only   (nominal field, optimize ONLY input gains gx, gy)
  - field_only  (input gains STRICTLY LOCKED at (25, 25), optimize 9 physical field params)
  - tuned       (joint 11-parameter optimization)
across 5 independent seeds on N=4 (and 1% / 2% device-transfer test to unseen perturbed
particles!) for moons, spirals, sectors, and nonlinear regression at camera noise
sigma = 0.0, 0.5, 1.0 um on physical 9-D readout (shape9) and full coords.

Saves:
  data/v02/pnn_deep_opt.csv
  data/v02/pnn_deep_paired.csv
  figures/v02/19_pnn_deep_opt.{png,svg}
"""
from __future__ import annotations

import csv
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import qmc

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src/v02"), str(ROOT / "experiments/v02")]

from pnn_extended import build_field9, center9, eval_batch9, evolve9, shape_features
from motion import initial, particles
from memory import predict
from train import generate

OUT = ROOT / "data/v02"
FIG = ROOT / "figures/v02"
FIG.mkdir(parents=True, exist_ok=True)


def main():
    G = build_field9()
    n = 4
    tasks = ["moons", "spirals", "sectors", "regression"]
    # [A, f, dc, qdc, bx, by, aux_skew, aux_dip, aux_oct, gx, gy]
    nominal = np.array([2500.0, 80.0, 260.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 25.0, 25.0])
    lo = np.array([2000.0, 62.0, 230.0, -55.0, -30.0, -30.0, -100.0, -70.0, -70.0, 5.0, 5.0])
    hi = np.array([3200.0, 105.0, 290.0, 55.0, 30.0, 30.0, 100.0, 70.0, 70.0, 140.0, 140.0])
    span = hi - lo

    P = particles(n)
    x_init = initial(n, center9(G, P, 260.0))

    def eval_par(par, inputs):
        A, f, dc, qdc, bx, by, ask, adip, aoct, gx, gy = par
        aux0 = np.array([ask + adip + aoct, -ask + adip - aoct, ask - adip + aoct, -ask - adip - aoct])
        x0, st = evolve9(G, P, x_init, A, f, dc, qdc, bx, by, aux0, 140, 48)
        if st != 0:
            return None
        X, ok = eval_batch9(G, P, x0, A, f, dc, qdc, bx, by, ask, adip, aoct, gx, gy, inputs, 6, 48)
        return X if ok else None

    def score_split(X, labels, sel, reg, noise_um, seed, readout="shape9"):
        if X is None or not np.isfinite(X).all():
            return np.inf, np.inf
        rng = np.random.default_rng(seed)
        Xn = X[sel] + rng.normal(size=X[sel].shape) * (noise_um * 1e-3)
        if readout == "shape9":
            Xn = shape_features(Xn, n)
        Y = labels[:, None] if reg else np.eye(int(labels.max()) + 1)[labels.astype(int)]
        pred, val, _ = predict([Xn[:250], Xn[250:400], Xn[400:]], [Y[:250], Y[250:400], Y[400:]])
        if reg:
            va = float(np.sqrt(np.mean((val[:, 0] - labels[250:400]) ** 2)) / labels[250:400].std())
            te = float(np.sqrt(np.mean((pred[:, 0] - labels[400:]) ** 2)) / labels[400:].std())
        else:
            va = float(1.0 - (val.argmax(1) == labels[250:400]).mean())
            te = float(1.0 - (pred.argmax(1) == labels[400:]).mean())
        return va, te

    def optimize_mode(mode, ALL, labels_all, task_idx, reg, noise_um, seed, n_screen=60, n_local=100):
        """Strictly matched 160-eval 2-stage search (LHS screen + adaptive coordinate-pattern)."""
        sel = slice(task_idx * 700, (task_idx + 1) * 700)
        y = labels_all[sel]
        if mode == "gain_only":
            active = np.array([9, 10])
        elif mode == "field_only":
            active = np.arange(9)
        else:
            active = np.arange(11)

        rng = np.random.default_rng(2000 + seed * 100 + task_idx)
        lhs = qmc.LatinHypercube(len(active), seed=3000 + seed * 50 + task_idx).random(n_screen - 1)
        screen = np.tile(nominal, (n_screen, 1))
        screen[1:, active] = lo[active] + lhs * span[active]

        # Batch screen in parallel
        with ThreadPoolExecutor(6) as pool:
            X_list = list(pool.map(lambda p: eval_par(p, ALL[sel]), screen))

        best_va, best_te, best_p = np.inf, np.inf, nominal.copy()
        hist = []
        for p, X in zip(screen, X_list):
            va, te = score_split(X, y, slice(None), reg, noise_um, 8000 + seed, "shape9")
            if va < best_va:
                best_va, best_te, best_p = va, te, p.copy()
            hist.append(best_va)

        # Stage 2: adaptive random/pattern local refinement (100 evals strictly on validation!)
        step = 0.22
        for it in range(n_local):
            cand = best_p.copy()
            # Perturb 1-3 active coordinates per proposal for clean hill-climbing
            k = 1 if it % 2 == 0 else min(len(active), 2)
            idx_sub = rng.choice(active, size=k, replace=False)
            cand[idx_sub] = np.clip(cand[idx_sub] + rng.normal(0.0, step, size=k) * span[idx_sub], lo[idx_sub], hi[idx_sub])
            X = eval_par(cand, ALL[sel])
            va, te = score_split(X, y, slice(None), reg, noise_um, 8000 + seed, "shape9")
            if va < best_va:
                best_va, best_te, best_p = va, te, cand.copy()
                step = min(0.35, step * 1.10)
            else:
                step = max(0.015, step * 0.96)
            hist.append(best_va)
        return best_p, best_va, best_te, hist

    rows = []
    conv_traces = {"gain_only": [], "field_only": [], "tuned": []}
    transfer_rows = []
    t0 = time.perf_counter()

    # Focus deep optimization on the 2 hardest nonlinear tasks (spirals, regression) + moons + sectors at sigma=0.5 um (and evaluate at 0.0, 0.5, 1.0 um)
    for seed in range(5):
        raw = [generate(t, m, 41000 + seed * 20 + j) for t in tasks for j, m in enumerate((250, 150, 300))]
        ALL = np.vstack([x for x, _ in raw])
        labels_all = np.concatenate([y for _, y in raw])
        print(f"[PNN-DEEP] seed={seed}...", flush=True)
        for ti, t in enumerate(tasks):
            reg = t == "regression"
            sel = slice(ti * 700, (ti + 1) * 700)
            y = labels_all[sel]
            X_fix = eval_par(nominal, ALL[sel])
            for ns in (0.0, 0.5, 1.0):
                vf, tf = score_split(X_fix, y, slice(None), reg, ns, 8000 + seed, "shape9")
                rows.append([t, seed, "shape9", ns, "fixed", vf, tf])

            # Optimize at realistic camera noise sigma = 0.5 um (strictly on validation!)
            best_map = {}
            for mode in ("gain_only", "field_only", "tuned"):
                bp, bva, bte, hist = optimize_mode(mode, ALL, labels_all, ti, reg, 0.5, seed, n_screen=60, n_local=100)
                best_map[mode] = bp
                if t == "regression":
                    conv_traces[mode].append(hist)
                # Re-evaluate the validation-chosen physical config across sigma = 0.0, 0.5, 1.0 um and coords
                Xb = eval_par(bp, ALL[sel])
                for ro in ("shape9", "coords"):
                    for ns in (0.0, 0.5, 1.0):
                        v_s, t_s = score_split(Xb, y, slice(None), reg, ns, 8000 + seed, ro)
                        rows.append([t, seed, ro, ns, mode, v_s, t_s])
                print(f"  {t:>10} {mode:>10}: val@0.5={bva:.3f} test@0.5={bte:.3f}", flush=True)

            # Transfer best 'field_only' and 'tuned' vs 'gain_only' to 5 unseen perturbed devices (1% and 2% diameter disp.)
            if t == "regression":
                for disp in (0.01, 0.02):
                    for ddraw in range(5):
                        rng_d = np.random.default_rng(9900 + seed * 50 + int(disp * 1000) + ddraw)
                        Pd = particles(n, d=40.0 * (1.0 + rng_d.normal(0.0, disp, n)))
                        xd0 = initial(n, center9(G, Pd, 260.0))
                        for mode in ("fixed", "gain_only", "field_only", "tuned"):
                            par = nominal if mode == "fixed" else best_map[mode]
                            A, f, dc, qdc, bx, by, ask, adip, aoct, gx, gy = par
                            aux0 = np.array([ask + adip + aoct, -ask + adip - aoct, ask - adip + aoct, -ask - adip - aoct])
                            xd, std = evolve9(G, Pd, xd0, A, f, dc, qdc, bx, by, aux0, 140, 48)
                            if std != 0:
                                transfer_rows.append([seed, disp, ddraw, mode, np.nan])
                                continue
                            Xd, ok = eval_batch9(G, Pd, xd, A, f, dc, qdc, bx, by, ask, adip, aoct, gx, gy, ALL[sel], 6, 48)
                            if not ok:
                                transfer_rows.append([seed, disp, ddraw, mode, np.nan])
                                continue
                            _, te_tr = score_split(Xd, y, slice(None), True, 0.5, 8000 + seed, "shape9")
                            transfer_rows.append([seed, disp, ddraw, mode, te_tr])

    with open(OUT / "pnn_deep_opt.csv", "w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp)
        w.writerow(["task", "seed", "readout", "noise_um", "model", "val_error", "test_error"])
        w.writerows(rows)

    # Paired bootstrap CIs (mode - gain_only) on shape9 across 5 seeds
    paired_rows = []
    for t in tasks:
        for ns in (0.0, 0.5, 1.0):
            base = np.array([r[6] for r in rows if r[0] == t and r[2] == "shape9" and r[3] == ns and r[4] == "gain_only"])
            for m in ("field_only", "tuned"):
                vals = np.array([r[6] for r in rows if r[0] == t and r[2] == "shape9" and r[3] == ns and r[4] == m])
                diff = vals - base  # negative = BETTER than gain_only!
                ci = np.percentile(np.random.default_rng(71).choice(diff, (20000, len(diff))).mean(1), [2.5, 97.5])
                paired_rows.append([t, ns, m, float(base.mean()), float(vals.mean()), float(diff.mean()), float(ci[0]), float(ci[1])])
                if ns == 0.5:
                    print(f"  PAIRED {t:>10} @0.5um {m:>10} - gain_only = {diff.mean():+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]", flush=True)

    # Add device-transfer summary rows
    for disp in (0.01, 0.02):
        for m in ("fixed", "gain_only", "field_only", "tuned"):
            vals = [r[4] for r in transfer_rows if r[1] == disp and r[3] == m and np.isfinite(r[4])]
            paired_rows.append([f"transfer_reg_d{int(disp*100)}pct", 0.5, m, np.nan, float(np.mean(vals)) if vals else np.nan, len(vals), np.nan, np.nan])
            print(f"  TRANSFER d={int(disp*100)}% {m:>10}: NRMSE={np.mean(vals):.3f} (valid {len(vals)}/25)", flush=True)

    with open(OUT / "pnn_deep_paired.csv", "w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp)
        w.writerow(["task", "noise_um", "model", "gain_only_mean", "model_mean", "diff_vs_gain_only_or_valid", "ci_low", "ci_high"])
        w.writerows(paired_rows)

    print(f"[PNN-DEEP] Completed in {time.perf_counter()-t0:.1f}s!", flush=True)
    plot_fig19(OUT, FIG)


def plot_fig19(out_dir=OUT, fig_dir=FIG):
    """Regenerate Figure 19 purely from saved CSV tables (zero search rerun)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with open(out_dir / "pnn_deep_opt.csv", newline="", encoding="utf-8") as fp:
        opt_rows = list(csv.DictReader(fp))
    with open(out_dir / "pnn_deep_paired.csv", newline="", encoding="utf-8") as fp:
        paired_rows = list(csv.DictReader(fp))

    tasks = ["moons", "spirals", "sectors", "regression"]
    task_labels = ["moons", "spirals", "sectors", "reg."]
    cols = {"fixed": "#94a3b8", "gain_only": "#1e5a83", "field_only": "#16816a", "tuned": "#b6411e"}
    labs = {"fixed": "fixed", "gain_only": "gain only", "field_only": "field only", "tuned": "joint"}

    plt.rcParams.update({
        "font.size": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    })
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(8.1, 3.0), layout="constrained")
    for j, ax in enumerate((a, b, c)):
        ax.text(-0.13, 1.05, chr(97 + j), weight="bold", transform=ax.transAxes)

    # Panel a: Horizontal 95% bootstrap CIs of (tuned - gain_only) across tasks for sigma = 0.0 and 0.5 um
    y_base = np.arange(len(tasks))[::-1]
    offsets = {0.0: 0.16, 0.5: -0.16}
    ns_style = {0.0: ("#1e5a83", "o", "σ = 0.0 µm"), 0.5: ("#b6411e", "s", "σ = 0.5 µm")}
    for ns in (0.0, 0.5):
        col, mk, lbl = ns_style[ns]
        means, err_lo, err_hi, ys = [], [], [], []
        for idx, t in enumerate(tasks):
            row = next(r for r in paired_rows if r["task"] == t and float(r["noise_um"]) == ns and r["model"] == "tuned")
            m = float(row["diff_vs_gain_only_or_valid"])
            lo = float(row["ci_low"])
            hi = float(row["ci_high"])
            means.append(m)
            err_lo.append(m - lo)
            err_hi.append(hi - m)
            ys.append(y_base[idx] + offsets[ns])
        a.errorbar(
            means, ys, xerr=[err_lo, err_hi], fmt=mk, color=col,
            ecolor=col, elinewidth=1.4, capsize=2.8, markersize=4.5, label=lbl, zorder=3,
        )
    a.axvline(0.0, ls="--", color="#475569", lw=1.0, zorder=1)
    a.set_yticks(y_base, task_labels)
    a.set_xlim(-0.365, 0.03)
    a.set_ylim(-0.55, 3.65)
    a.set(xlabel="tuned − gain only (↓ better)", title="95% paired CI (shape9)")
    a.legend(fontsize=6.4, frameon=False, loc="upper left")

    # Panel b: Held-out test error (shape9, sigma = 0.5 um)
    x = np.arange(len(tasks))
    w = 0.2
    for i, m in enumerate(("fixed", "gain_only", "field_only", "tuned")):
        vals = [
            float(np.mean([
                float(r["test_error"]) for r in opt_rows
                if r["task"] == t and r["readout"] == "shape9" and float(r["noise_um"]) == 0.5 and r["model"] == m
            ]))
            for t in tasks
        ]
        b.bar(x + (i - 1.5) * w, vals, width=w * 0.92, color=cols[m], label=labs[m])
    b.set_xticks(x, task_labels, fontsize=7.8)
    b.set_ylim(0.0, 0.98)
    b.set(ylabel="Held-out test error (↓)", title="160-eval test (σ = 0.5 µm)")
    b.legend(fontsize=6.2, frameon=False, ncol=2, loc="upper left")

    # Panel c: Transfer NRMSE on unseen disordered N=4 with survival counts
    transfer_tasks = [("transfer_reg_d1pct", "1% disp."), ("transfer_reg_d2pct", "2% disp.")]
    xd = np.arange(len(transfer_tasks))
    for i, m in enumerate(("fixed", "gain_only", "field_only", "tuned")):
        vals, survs = [], []
        for tk, _ in transfer_tasks:
            row = next(r for r in paired_rows if r["task"] == tk and r["model"] == m)
            vals.append(float(row["model_mean"]))
            survs.append(int(float(row["diff_vs_gain_only_or_valid"])))
        bars = c.bar(xd + (i - 1.5) * w, vals, width=w * 0.92, color=cols[m], label=labs[m])
        for bar, sv in zip(bars, survs):
            c.text(
                bar.get_x() + bar.get_width() / 2.0, bar.get_height() + 0.015,
                f"{sv}/25", ha="center", va="bottom", fontsize=5.3, color="#334155",
            )
    c.set_xticks(xd, [lbl for _, lbl in transfer_tasks])
    c.set_ylim(0.0, 1.07)
    c.set(ylabel="Transfer NRMSE (↓)", title="Unseen disordered N = 4")
    c.legend(fontsize=6.2, frameon=False, ncol=2, loc="upper center")

    fig_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg", "pdf"):
        plt.savefig(fig_dir / f"19_pnn_deep_opt.{ext}", dpi=220, bbox_inches="tight")
    plt.close()
    print("[PNN-DEEP] Saved figures/v02/19_pnn_deep_opt.{png,svg,pdf}", flush=True)


if __name__ == "__main__":
    if "--replot" in sys.argv:
        plot_fig19()
    else:
        main()
