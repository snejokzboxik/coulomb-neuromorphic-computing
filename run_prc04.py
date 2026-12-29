"""Reproduce V0.4 Physical Reservoir Computing study in an isolated workspace.

Never overwrites historical archives. Usage:
    python run_prc04.py RUN_ID [all|audit|memory|benchmarks|parameters|dynamics|controls|robustness|stats|plots]
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = {
    "audit": "audit04",
    "memory": "memory04",
    "benchmarks": "benchmarks04",
    "parameters": "params04",
    "dynamics": "dynamics04",
    "controls": "controls04",
    "robustness": "robustness04",
    "stats": "stats04",
    "plots": "figures04",
}


def run() -> None:
    if len(sys.argv) < 2 or not re.fullmatch(r"[A-Za-z0-9_-]+", sys.argv[1]):
        raise SystemExit("Usage: python run_prc04.py RUN_ID [all|" + "|".join(STEPS) + "]")
    todo = sys.argv[2:] or ["all"]
    if todo == ["all"]:
        todo = list(STEPS)
    if any(k not in STEPS for k in todo):
        raise SystemExit("Unknown stage: " + ", ".join(k for k in todo if k not in STEPS))

    dest = ROOT / "runs" / sys.argv[1]
    inputs = [p for folder in ("src/v02", "experiments/v04") for p in sorted((ROOT / folder).glob("*.py"))]
    inputs += [ROOT / "configs/v04/prc.json", ROOT / "data/v02/nominal.npz"]
    hashes = {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
    hashes["environment"] = subprocess.check_output([sys.executable, "-m", "pip", "freeze"]).decode()

    manifest = dest / "prc04_manifest.json"
    if dest.exists():
        if not manifest.exists() or json.loads(manifest.read_text(encoding="utf-8")) != hashes:
            raise SystemExit("Choose another RUN_ID: manifest mismatch.")
    else:
        dest.mkdir(parents=True)
        manifest.write_text(json.dumps(hashes, indent=2), encoding="utf-8")

    for p in inputs:
        target = dest / p.relative_to(ROOT)
        target.parent.mkdir(exist_ok=True, parents=True)
        shutil.copy2(p, target)
    for folder in ("data/v04", "figures/v04"):
        (dest / folder).mkdir(exist_ok=True, parents=True)

    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", MPLBACKEND="Agg")
    for k in todo:
        print(f"[run_prc04] {k}", flush=True)
        subprocess.run([sys.executable, "-X", "utf8", f"experiments/v04/{STEPS[k]}.py"], cwd=dest, env=env, check=True)
    print(f"Complete {dest.name}", flush=True)


if __name__ == "__main__":
    run()
