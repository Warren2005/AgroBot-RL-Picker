"""Paper-style training curves from runs/<name>/episodes.csv: raw (faint) and smoothed (solid).

    python eval/plot_runs.py runs/m4_stageA_oracle_s0 runs/m4_stageA_oracle_s1 --out runs/m4/stageA.png
"""
import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load(run_dir: str) -> dict[str, np.ndarray]:
    with open(Path(run_dir) / "episodes.csv") as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) for r in rows]) for k in ("episode", "attempts", "return", "first_try")}


def smooth(y: np.ndarray, window: int) -> np.ndarray:
    if len(y) < window:
        return y
    k = np.ones(window) / window
    return np.convolve(y, k, mode="valid")


def plot(run_dirs: list[str], out: str, window: int = 20, title: str = "") -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for i, rd in enumerate(run_dirs):
        d, c = load(rd), f"C{i}"
        name = Path(rd).name
        for ax, key, label in zip(axes, ("attempts", "return", "first_try"),
                                  ("attempts per episode", "episode return", "first-attempt success")):
            ax.plot(d["episode"], d[key], color=c, alpha=0.15, lw=0.8)
            ax.plot(d["episode"][window - 1:] if len(d[key]) >= window else d["episode"],
                    smooth(d[key], window), color=c, lw=1.8, label=name)
            ax.set_xlabel("episode")
            ax.set_ylabel(label)
    axes[0].set_yscale("log")
    axes[0].legend(fontsize=7)
    fig.suptitle(title)
    fig.tight_layout()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--window", type=int, default=20)
    ap.add_argument("--title", default="")
    a = ap.parse_args()
    plot(a.runs, a.out, a.window, a.title)
    print("wrote", a.out)
