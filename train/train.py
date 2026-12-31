"""Training entry point.

    python train/train.py --dry-run                       # M1 plumbing check, random policy
    python train/train.py --config train/configs/m4_stageA.yaml --seed 0
    python train/train.py --config train/configs/m4_stageB.yaml --seed 0 --resume
    python train/train.py --config ... --set gamma=0 --set run_name=m6_stageA_oracle_g0_s0

A run writes to runs/<run_name>/: config.yaml, episodes.csv (one row per episode), tb/ (TensorBoard),
ckpt.pt + buffer.npz (every `checkpoint_every` episodes, atomic), final.pt (networks only) and summary.json.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import yaml
from torch.utils.tensorboard import SummaryWriter

from envs.dummy_env import DummyGraspEnv
from eval.evaluate import evaluate
from rl.replay import ReplayBuffer
from rl.sac import SAC
from train.config import Config

DEFAULT_CONFIG = Path(__file__).resolve().parent / "configs" / "dry_run.yaml"
CSV_FIELDS = ["episode", "attempts", "return", "first_try", "success", "steps", "wall_s", "target"]
CONVERGENCE_WINDOW, CONVERGENCE_ATTEMPTS = 50, 2.0  # SPEC.md section 11


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_detector(cfg: Config):
    """None means the env's default OracleDetector."""
    if cfg.detector == "yolo":
        from perception.yolo_detector import YoloDetector
        return YoloDetector(cfg.yolo_weights, conf=cfg.yolo_conf, device=cfg.yolo_device)
    if cfg.detector == "full_image":  # Without_YOLO ablation (M6)
        from perception.full_image import FullImageDetector
        return FullImageDetector()
    if cfg.detector != "oracle":
        raise ValueError(f"unknown detector '{cfg.detector}'")
    return None


def make_env(cfg: Config, evaluation: bool = False):
    """Training and evaluation environments differ only in the seed of the appearance schedule."""
    if cfg.env == "dummy":
        return DummyGraspEnv(max_attempts=cfg.max_attempts)
    if cfg.env == "mujoco":
        from envs.mujoco_grasp import MujocoGraspEnv
        from envs.sim_config import SimConfig
        detector = make_detector(cfg)
        return MujocoGraspEnv(stage=cfg.stage, max_attempts=cfg.max_attempts,
                              appearance_seed=cfg.seed + (10_000 if evaluation else 0), memory=cfg.memory, detector=detector,
                              sim=SimConfig(banana_tube=cfg.banana_tube), shape_coef=cfg.shape_coef,
                              shape_range=cfg.shape_range,
                              **({"targets": tuple(cfg.targets)} if cfg.targets else {}))
    raise ValueError(f"unknown env '{cfg.env}'")


def make_sac(cfg: Config, in_channels: int, device: str | None = None) -> SAC:
    """The agent a config describes. Evaluation scripts use this too, so they rebuild the same network."""
    return SAC(act_dim=2, lr=cfg.lr, gamma=cfg.gamma, tau=cfg.tau, alpha=cfg.alpha, auto_alpha=cfg.auto_alpha,
               device=device or cfg.device, in_channels=in_channels, target_entropy=cfg.target_entropy,
               modes=cfg.policy_modes, obs_scale=cfg.obs_scale, shared_encoder=cfg.shared_encoder,
               activation=cfg.activation, encoder_lr_mult=cfg.encoder_lr_mult)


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


# ----- SAC training -----------------------------------------------------------------------------

def _atomic_save(obj, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def save_checkpoint(run_dir: Path, sac, buf, rng, ep: int, steps: int, updates: int) -> None:
    tmp = run_dir / "buffer.tmp.npz"
    bs = buf.state_dict()
    np.savez(tmp, **{k: np.asarray(v) for k, v in bs.items()})
    os.replace(tmp, run_dir / "buffer.npz")
    _atomic_save({"sac": sac.state_dict(), "episode": ep, "steps": steps, "updates": updates,
                  "rng": rng.bit_generator.state, "torch_rng": torch.get_rng_state()}, run_dir / "ckpt.pt")


def load_checkpoint(run_dir: Path, sac, buf, rng) -> tuple[int, int, int]:
    ck = torch.load(run_dir / "ckpt.pt", map_location="cpu", weights_only=False)
    sac.load_state_dict(ck["sac"])
    with np.load(run_dir / "buffer.npz") as z:
        buf.load_state_dict({k: z[k] for k in z.files})
    rng.bit_generator.state = ck["rng"]
    torch.set_rng_state(ck["torch_rng"])
    return ck["episode"], ck["steps"], ck["updates"]


def convergence(attempts: list[int]) -> dict:
    """First episode whose trailing-50 mean attempts is at most 2.0, and the attempts spent up to it."""
    a = np.asarray(attempts, dtype=float)
    for e in range(CONVERGENCE_WINDOW - 1, len(a)):
        if a[e - CONVERGENCE_WINDOW + 1:e + 1].mean() <= CONVERGENCE_ATTEMPTS:
            return {"episode": e + 1, "attempts": int(a[:e + 1].sum())}
    return {"episode": None, "attempts": None}


def train(cfg: Config, resume: bool = False, verbose: bool = True) -> dict:
    seed_everything(cfg.seed)
    run_dir = cfg.run_dir()
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg.save(run_dir / "config.yaml")
    env = make_env(cfg)
    obs_shape = env.observation_space.shape
    sac = make_sac(cfg, obs_shape[-1])
    buf = ReplayBuffer(cfg.buffer_size, obs_shape, 2, seed=cfg.seed, success_boost=cfg.replay_success_boost,
                       attempt_decay=cfg.replay_attempt_decay)
    rng = np.random.default_rng(cfg.seed + 12_345)  # warm-up actions only
    start_ep, steps, updates = 0, 0, 0

    if cfg.init_from:
        sac.load_networks(torch.load(cfg.init_from, map_location="cpu", weights_only=False))
    if resume and (run_dir / "ckpt.pt").exists():
        start_ep, steps, updates = load_checkpoint(run_dir, sac, buf, rng)
        if hasattr(env, "fast_forward_episodes"):
            env.fast_forward_episodes(start_ep)
        if verbose:
            print(f"resumed from episode {start_ep} ({steps} steps)", flush=True)

    rows = []
    csv_path = run_dir / "episodes.csv"
    if start_ep and csv_path.exists():
        with open(csv_path) as f:
            rows = [r for r in csv.DictReader(f)][:start_ep]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, CSV_FIELDS)
        w.writeheader()
        w.writerows(rows)
    csv_file = open(csv_path, "a", newline="")
    writer_csv = csv.DictWriter(csv_file, CSV_FIELDS)
    tb = SummaryWriter(str(run_dir / "tb"), purge_step=start_ep or None)
    attempts_hist = [int(r["attempts"]) for r in rows]
    t0 = time.time() - (float(rows[-1]["wall_s"]) if rows else 0.0)
    stats = []

    for ep in range(start_ep, cfg.episodes):
        obs, info = env.reset(seed=cfg.seed + ep)
        target = info.get("target", "")
        ep_return, done, first_try = 0.0, False, 0
        while not done:
            if steps < cfg.warmup_steps:
                action = rng.uniform(-1, 1, 2).astype(np.float32)
            else:
                action = sac.act(obs)
            next_obs, reward, terminated, truncated, info = env.step(action)
            buf.add(obs, action, reward, next_obs, terminated, info["attempt"])  # truncation is not a true end
            obs = next_obs
            ep_return += reward
            done = terminated or truncated
            first_try = int(info["success"] and info["attempt"] == 1)
            steps += 1
            if steps > cfg.warmup_steps and len(buf) >= cfg.batch_size:
                stats.append(sac.update(buf.sample(cfg.batch_size, cfg.device)))
                updates += 1
                if updates % 100 == 0:
                    for k in stats[0]:
                        tb.add_scalar(f"update/{k}", float(np.mean([s[k] for s in stats])), updates)
                    stats.clear()

        attempts_hist.append(info["attempt"])
        row = {"episode": ep, "attempts": info["attempt"], "return": round(ep_return, 4),
               "first_try": first_try, "success": int(info["success"]), "steps": steps,
               "wall_s": round(time.time() - t0, 1), "target": target}
        writer_csv.writerow(row)
        csv_file.flush()
        tb.add_scalar("episode/return", ep_return, ep)
        tb.add_scalar("episode/attempts", info["attempt"], ep)
        tb.add_scalar("episode/first_attempt_success", first_try, ep)
        if verbose and (ep + 1) % 10 == 0:
            last = attempts_hist[-10:]
            print(f"ep {ep + 1:5d}  attempts(last10) {np.mean(last):6.2f}  steps {steps:7d}  "
                  f"updates {updates:7d}  {row['wall_s']:.0f}s", flush=True)
        if (ep + 1) % cfg.checkpoint_every == 0 and ep + 1 < cfg.episodes:
            save_checkpoint(run_dir, sac, buf, rng, ep + 1, steps, updates)

    csv_file.close()
    tb.close()
    final = {k: getattr(sac, k).state_dict() for k in ("actor", "q1", "q2", "q1_t", "q2_t")}
    _atomic_save(final, run_dir / "final.pt")
    save_checkpoint(run_dir, sac, buf, rng, cfg.episodes, steps, updates)

    last200 = attempts_hist[-200:]
    summary = {"run_name": cfg.run_name, "seed": cfg.seed, "episodes": cfg.episodes, "total_attempts": steps,
               "wall_s": round(time.time() - t0, 1), "mean_attempts_last200": float(np.mean(last200)),
               "convergence": convergence(attempts_hist)}
    if cfg.eval_episodes:
        ev_env = make_env(cfg, evaluation=True)
        summary["eval"] = evaluate(sac, ev_env, cfg.eval_episodes, seed=1_000_000 + cfg.seed)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    if verbose:
        print(json.dumps(summary), flush=True)
    return summary


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=str(DEFAULT_CONFIG))
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--seed", type=int)
    p.add_argument("--run-name")
    p.add_argument("--log-dir")
    p.add_argument("--episodes", type=int)
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="override any config field, e.g. --set gamma=0")
    args = p.parse_args(argv)
    overrides = {"seed": args.seed, "run_name": args.run_name, "log_dir": args.log_dir, "episodes": args.episodes}
    for kv in args.set:
        k, v = kv.split("=", 1)
        overrides[k] = yaml.safe_load(v)
    cfg = Config.from_yaml(args.config, overrides)
    if args.dry_run:
        out = dry_run(cfg)
        print(f"dry run ok: {len(out['returns'])} episodes, mean return {np.mean(out['returns']):.2f}, "
              f"mean attempts {np.mean(out['attempts']):.1f}; log in {out['run_dir']}")
        return
    train(cfg, resume=args.resume)


if __name__ == "__main__":
    main()
