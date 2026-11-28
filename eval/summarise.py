"""One line per Stage B run: last-200 attempts overall and by target, capped episodes, eval by target.

    python eval/summarise.py runs/m4_stageB_oracle_sc_s0 ...
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np


def line(run_dir: str) -> str:
    d = Path(run_dir)
    s = json.loads((d / "summary.json").read_text())
    rows = list(csv.DictReader(open(d / "episodes.csv")))[-200:]
    by = {}
    for r in rows:
        by.setdefault(r["target"], []).append(int(r["attempts"]))
    cap = sum(int(r["attempts"]) >= 100 for r in rows)
    ev = s.get("eval", {})
    tr = " ".join(f"{t} {np.mean(v):5.2f}" for t, v in sorted(by.items()))
    ea = " ".join(f"{t} {v:5.2f}" for t, v in sorted(ev.get("mean_attempts_by_target", {}).items()))
    ft = " ".join(f"{t} {v:.2f}" for t, v in sorted(ev.get("first_try_by_target", {}).items()))
    return (f"{d.name:38s} last200 {s['mean_attempts_last200']:5.2f} ({tr}) capped {cap:3d} | "
            f"eval attempts {ea} | eval first-try {ft}")


if __name__ == "__main__":
    for d in sys.argv[1:]:
        print(line(d))
