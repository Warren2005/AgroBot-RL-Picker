"""Training entry point. In M1 only --dry-run exists: a dummy env, a random policy, and a
TensorBoard log, to prove that the run plumbing (config, seed, run dir, logging) works.
The SAC loop arrives in M4.

    python train/train.py --dry-run
    python train/train.py --config train/configs/dry_run.yaml --seed 3 --run-name m1_dry_run_s3
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from envs.dummy_env import DummyGraspEnv
from train.config import Config

DEFAULT_CONFIG = Path(__file__).resolve().parent / "configs" / "dry_run.yaml"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_env(cfg: Config):
    if cfg.env == "dummy":
        return DummyGraspEnv(max_attempts=cfg.max_attempts)
    raise ValueError(f"unknown env '{cfg.env}' (real envs arrive in M3)")


def dry_run(cfg: Config) -> dict:
    """Random-policy episodes on cfg.env. Returns summary stats; writes config + TB log."""
    seed_everything(cfg.seed)
    run_dir = cfg.run_dir()
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg.save(run_dir / "config.yaml")
    writer = SummaryWriter(str(run_dir / "tb"))
    env = make_env(cfg)
    env.action_space.seed(cfg.seed)

    returns, attempts, first_try = [], [], []
    for ep in range(cfg.episodes):
        obs, info = env.reset(seed=cfg.seed + ep)
        ep_return, done = 0.0, False
        while not done:
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            ep_return += reward
            done = terminated or truncated
        returns.append(ep_return)
        attempts.append(info["attempt"])
        first_try.append(float(info["success"] and info["attempt"] == 1))
        writer.add_scalar("episode/return", returns[-1], ep)
        writer.add_scalar("episode/attempts", attempts[-1], ep)
        writer.add_scalar("episode/first_attempt_success", first_try[-1], ep)
    writer.close()
    return {"returns": returns, "attempts": attempts, "first_try": first_try, "run_dir": str(run_dir)}


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=str(DEFAULT_CONFIG))
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--seed", type=int)
    p.add_argument("--run-name")
    p.add_argument("--log-dir")
    p.add_argument("--episodes", type=int)
    args = p.parse_args(argv)
    cfg = Config.from_yaml(args.config, {"seed": args.seed, "run_name": args.run_name,
                                        "log_dir": args.log_dir, "episodes": args.episodes})
    if not args.dry_run:
        raise SystemExit("only --dry-run is implemented in M1; SAC training arrives in M4")
    out = dry_run(cfg)
    print(f"dry run ok: {len(out['returns'])} episodes, mean return {np.mean(out['returns']):.2f}, "
          f"mean attempts {np.mean(out['attempts']):.1f}; log in {out['run_dir']}")


if __name__ == "__main__":
    main()
