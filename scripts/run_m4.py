"""Run Stage A then Stage B (initialised from Stage A) for one seed. Resumes if interrupted.

    python scripts/run_m4.py --seed 0
    python scripts/run_m4.py --seed 0 --tag g0 --set gamma=0     # a named variant
    python scripts/run_m4.py --seed 0 --tag sclk --a-config m4_stageA_sclk.yaml --b-config m4_stageB_sclk.yaml
    python scripts/run_m4.py --seed 0 --tag crops --a-tag sclk --stages B --b-config m4_stageB_crops.yaml
    python scripts/run_m4.py --seed 0 --a-tag sclk --stages B --b-config m5_stageB_yolo.yaml --b-prefix m5_stageB_yolo
    python scripts/run_m4.py --seed 0 --stages B --no-pretrain --b-config m6_no_pretrain.yaml --b-prefix m6_no_pretrain
"""
import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from train.config import Config
from train.train import train

CONFIGS = Path(__file__).resolve().parents[1] / "train" / "configs"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="", help="variant tag inserted in the run name, e.g. g0")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--stages", default="AB")
    ap.add_argument("--a-tag", default=None, help="tag of the Stage A run to start Stage B from (default: none)")
    ap.add_argument("--a-config", default="m4_stageA.yaml", help="Stage A config in train/configs")
    ap.add_argument("--b-config", default="m4_stageB.yaml", help="Stage B config in train/configs")
    ap.add_argument("--b-prefix", default="m4_stageB_oracle", help="Stage B run name before the tag and seed")
    ap.add_argument("--no-pretrain", action="store_true", help="Stage B from random weights (M6 No_Pre_Train)")
    args = ap.parse_args()
    extra = {k: yaml.safe_load(v) for k, v in (kv.split("=", 1) for kv in args.set)}
    tag = f"_{args.tag}" if args.tag else ""
    a_tag = args.a_tag if args.a_tag is not None else (args.tag if "A" in args.stages else "")
    a_name = f"m4_stageA_oracle{'_' + a_tag if a_tag else ''}_s{args.seed}"
    b_name = f"{args.b_prefix}{tag}_s{args.seed}"
    log_dir = extra.get("log_dir", "runs")
    if "A" in args.stages:
        cfg = Config.from_yaml(CONFIGS / args.a_config, {"seed": args.seed, "run_name": a_name, **extra})
        train(cfg, resume=True)
    if "B" in args.stages:
        init = None if args.no_pretrain else str(Path(log_dir) / a_name / "final.pt")
        cfg = Config.from_yaml(CONFIGS / args.b_config,
                               {"seed": args.seed, "run_name": b_name, "init_from": init, **extra})
        train(cfg, resume=True)


if __name__ == "__main__":
    main()
