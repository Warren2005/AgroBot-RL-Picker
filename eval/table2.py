"""Paper Table 2 (PLAN.md, M6): total grasp attempts and training time over the 1000 Stage B episodes for
Pre_Train, No_Pre_Train and Without_YOLO, 3 seeds each, as ratios to Pre_Train next to the paper's ratios.
Also draws the Figure 14 comparison (attempts per episode, mean over seeds).

    python eval/table2.py --out runs/m6
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.plot_runs import load, smooth

# Table 2 of the paper: (training time s, grasp attempts)
PAPER = {"Pre_Train": (6443, 1323), "No_Pre_Train": (15076, 3635), "Without_YOLO": (102580, 38066)}
RUNS = {"Pre_Train": "m5_stageB_yolo", "No_Pre_Train": "m6_no_pretrain", "Without_YOLO": "m6_without_yolo"}
STAGE_A = "m4_stageA_oracle_sclk"  # the Stage A runs Pre_Train starts from
SEEDS = (0, 1, 2)


def summaries(prefix: str, runs: Path) -> list[dict]:
    return [json.loads((runs / f"{prefix}_s{s}" / "summary.json").read_text()) for s in SEEDS]


def stats(xs) -> dict:
    xs = np.asarray(xs, dtype=float)
    return {"per_seed": xs.tolist(), "mean": float(xs.mean()), "std": float(xs.std(ddof=1))}


def table(runs: Path) -> dict:
    out = {}
    for name, prefix in RUNS.items():
        ss = summaries(prefix, runs)
        out[name] = {"attempts": stats([s["total_attempts"] for s in ss]), "time_s": stats([s["wall_s"] for s in ss]),
                     "last200": stats([s["mean_attempts_last200"] for s in ss]),
                     "converged_episode": [s["convergence"]["episode"] for s in ss]}
    a = summaries(STAGE_A, runs)
    out["Pre_Train incl. Stage A"] = {
        "attempts": stats([s["total_attempts"] + t["total_attempts"] for s, t in zip(summaries(RUNS["Pre_Train"], runs), a)]),
        "time_s": stats([s["wall_s"] + t["wall_s"] for s, t in zip(summaries(RUNS["Pre_Train"], runs), a)])}
    base = out["Pre_Train"]
    for name, row in out.items():
        row["ratio_attempts"] = row["attempts"]["mean"] / base["attempts"]["mean"]
        row["ratio_time"] = row["time_s"]["mean"] / base["time_s"]["mean"]
        if name in PAPER:
            row["paper_ratio_attempts"] = PAPER[name][1] / PAPER["Pre_Train"][1]
            row["paper_ratio_time"] = PAPER[name][0] / PAPER["Pre_Train"][0]
    return out


def markdown(t: dict) -> str:
    lines = ["| Run | Attempts (s0 / s1 / s2) | Mean | Ratio (paper) | Time s (mean) | Ratio (paper) | Last-200 |",
             "|---|---|---|---|---|---|---|"]
    for name, r in t.items():
        att = " / ".join(f"{x:,.0f}" for x in r["attempts"]["per_seed"])
        pa = f" ({r['paper_ratio_attempts']:.1f})" if "paper_ratio_attempts" in r else ""
        pt = f" ({r['paper_ratio_time']:.1f})" if "paper_ratio_time" in r else ""
        l2 = " / ".join(f"{x:.2f}" for x in r["last200"]["per_seed"]) if "last200" in r else ""
        lines.append(f"| {name} | {att} | {r['attempts']['mean']:,.0f} | {r['ratio_attempts']:.1f}{pa} | "
                     f"{r['time_s']['mean']:,.0f} | {r['ratio_time']:.1f}{pt} | {l2} |")
    return "\n".join(lines)


def plot(runs: Path, out: Path, window: int = 20) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for i, (name, prefix) in enumerate(RUNS.items()):
        curves = [load(runs / f"{prefix}_s{s}")["attempts"] for s in SEEDS]
        n = min(len(c) for c in curves)
        m = smooth(np.mean([c[:n] for c in curves], axis=0), window)
        for ax, last in zip(axes, (n, 200)):
            ax.plot(np.arange(window - 1, window - 1 + len(m))[:last], m[:last], color=f"C{i}", lw=1.8, label=name)
    for ax, title in zip(axes, ("1000 episodes", "first 200 episodes (paper Fig. 14b)")):
        ax.set_yscale("log")
        ax.set_xlabel("episode")
        ax.set_ylabel(f"attempts per episode (mean of 3 seeds, {window}-ep. average)")
        ax.set_title(title)
        ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=120)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="runs/m6")
    args = ap.parse_args()
    runs, out = Path(args.runs), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t = table(runs)
    (out / "table2.json").write_text(json.dumps(t, indent=2))
    (out / "table2.md").write_text(markdown(t) + "\n")
    plot(runs, out / "table2_curves.png")
    print(markdown(t))


if __name__ == "__main__":
    main()
