"""Stage 3 (benchmarks): 9-task temporal benchmark suite across N=1,2,4,8 and linear vs nonlinear readouts."""
from __future__ import annotations

import csv
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/v04"))

from prc04_core import (  # noqa: E402
    CFG,
    OUT_DIR,
    ar2_stream,
    eval_metric,
    extract_readouts,
    fit_ridge,
    fit_transform_pca,
    mackey_glass_stream,
    make_iid_targets,
    make_particles,
    make_uniform_splits,
    run_single_split,
    waveform_stream,
)


def _write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _eval_stream_tasks(P, u_splits, Y_dict, enc, seed, wash, n, extra_tag):
    feats = []
    for j, u in enumerate(u_splits):
        ys, _, st = run_single_split(
            P, u, encoding=enc, wash=wash, temp=296.0, sigma_um=0.5,
            seed_init=13, seed_therm=15000 + seed * 10 + j, seed_cam=25000 + seed * 10 + j,
        )
        if st[0] != 0:
            return [dict(N=n, seed=seed, encoding=enc, readout="FAILED", task=extra_tag, metric="status", value=float(st[0]), status=int(st[0]))]
        feats.append(extract_readouts(ys))

    rnames = ["com", "coords", "coords_k6", "moments", "shape9"]
    if n >= 2:
        rnames.append("dists")
    rows = []
    for rn in rnames:
        if rn == "coords_k6":
            Xs = fit_transform_pca([f["coords"] for f in feats], 6)
        else:
            Xs = [f[rn] for f in feats]
        for tname, (Y_splits, kind, mname) in Y_dict.items():
            pred, _, _ = fit_ridge(Xs, Y_splits)
            val = eval_metric(pred, Y_splits[2], kind)
            rows.append(dict(N=n, seed=seed, encoding=enc, readout=rn, task=tname, metric=mname, value=val, status=0))
    return rows


def _job(job):
    n, enc, seed = job
    P = make_particles(n)
    wash = CFG["wash"]
    sizes = (CFG["train"], CFG["valid"], CFG["test"])

    # 1. i.i.d. tasks (recon, dxor, parity, NARMA2/5/10)
    u_iid = make_uniform_splits(seed, sizes=sizes, wash=wash)
    t_all = [make_iid_targets(u, wash) for u in u_iid]
    Y_iid = {}
    for k in t_all[0]:
        kind = t_all[0][k][1]
        mname = "nrmse" if kind == "reg" else "bal_acc"
        Y_iid[k] = ([t[k][0] for t in t_all], kind, mname)
    rows = _eval_stream_tasks(P, u_iid, Y_iid, enc, seed, wash, n, "iid")

    # 2. AR(2) 1-step forecasting
    ar_s = [ar2_stream(sz + wash, 30000 + seed * 10 + j) for j, sz in enumerate(sizes)]
    u_ar = [p[0] for p in ar_s]
    Y_ar = {"ar2_1step": ([p[1][wash:, None] for p in ar_s], "reg", "nrmse")}
    rows.extend(_eval_stream_tasks(P, u_ar, Y_ar, enc, seed, wash, n, "ar2"))

    # 3. Waveform 3-class chronological burst classification
    wf_s = [waveform_stream((sz + wash) // 8 + 1, 8, 40000 + seed * 10 + j) for j, sz in enumerate(sizes)]
    u_wf = [p[0][: sz + wash] for p, sz in zip(wf_s, sizes)]
    y_wf = [np.eye(3)[p[1][wash : sz + wash]] for p, sz in zip(wf_s, sizes)]
    rows.extend(_eval_stream_tasks(P, u_wf, {"waveform_3cls": (y_wf, "mc3", "bal_acc")}, enc, seed, wash, n, "waveform"))

    # 4. Chaotic Mackey-Glass 1-step and 5-step forecasting
    mg_s = [mackey_glass_stream(sz + wash, 50000 + seed * 10 + j) for j, sz in enumerate(sizes)]
    u_mg = [p[0] for p in mg_s]
    Y_mg = {
        "mg_1step": ([p[1][wash:, None] for p in mg_s], "reg", "nrmse"),
        "mg_5step": ([p[2][wash:, None] for p in mg_s], "reg", "nrmse"),
    }
    rows.extend(_eval_stream_tasks(P, u_mg, Y_mg, enc, seed, wash, n, "mg"))
    return rows


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    jobs = [(n, enc, s) for n in CFG["counts"] for enc in ("combined", "dip_cap") for s in range(CFG["seeds_confirm"])]
    print(f"[benchmarks04] Running {len(jobs)} multi-stream benchmark jobs...", flush=True)
    all_rows = []
    with ThreadPoolExecutor(CFG["threads"]) as pool:
        for rr in pool.map(_job, jobs):
            all_rows.extend(rr)
    _write(OUT_DIR / "benchmarks_main.csv", all_rows)

    for task in ("recon_1", "dxor_12", "parity3", "narma10", "ar2_1step", "waveform_3cls", "mg_1step", "mg_5step"):
        sub = [r for r in all_rows if r["N"] == 8 and r["encoding"] == "combined" and r["readout"] == "coords" and r["task"] == task and r["status"] == 0]
        if sub:
            print(f"  N=8 combined coords {task:>14}: {np.mean([r['value'] for r in sub]):.3f} ({sub[0]['metric']})", flush=True)
    print("[benchmarks04] Done.", flush=True)


if __name__ == "__main__":
    if (Path(__file__).resolve().parents[2] / "run_prc04.py").exists():
        raise SystemExit("Use run_prc04.py with a new run ID to protect the archive.")
    main()
