"""Does a trained agent read the image? (docs/encoder_fix.md)

Per target class, over unseen Stage B scenes:
- encoder health for the actor and critic q1: fraction of dead units (zero on every scene) and how much the
  features vary between scenes (mean over units of the across-scene std);
- policy image-dependence: across-scene std of the deterministic action (crop coordinates, range [-1, 1]);
  a blind policy gives 0;
- critic ranking: within each scene, sample random actions, label them by the suction rule (no physics) and
  score them with Q1; the AUC says how well Q1 tells hits from misses in that scene (0.5 = no better than
  chance). Averaged over scenes that have both hits and misses;
- deterministic hit rate (the policy's single most likely action).

    python eval/encoder_health.py runs/m4_stageB_oracle_s0 [more run dirs]
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from envs.mujoco_grasp import MujocoGraspEnv, action_to_pixel
from envs.sim_config import SimConfig
from train.config import Config
from train.train import make_sac


def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Probability that a random hit scores above a random miss (ties count half)."""
    pos, neg = scores[labels], scores[~labels]
    diff = pos[:, None] - neg[None, :]
    return float((diff > 0).mean() + 0.5 * (diff == 0).mean())


def health(run_dir: str, scenes: int = 16, samples: int = 64, targets=None) -> dict:
    cfg = Config.from_yaml(Path(run_dir) / "config.yaml")
    sac = make_sac(cfg, 2 if cfg.memory else 1, device="cpu")
    sac.load_networks(torch.load(Path(run_dir) / "final.pt", weights_only=False))
    env_kw = {"shape_coef": 0.0}
    if targets:
        env_kw["targets"] = tuple(targets)
    env = MujocoGraspEnv(stage="B", appearance_seed=900 + cfg.seed, memory=cfg.memory,
                         sim=SimConfig(banana_tube=cfg.banana_tube), **env_kw)
    rng = np.random.default_rng(cfg.seed + 5)
    per = {}
    for i in range(600):
        obs, info = env.reset(seed=9000 + i)
        t = info["target"]
        rows = per.setdefault(t, [])
        if len(rows) >= scenes:
            if len(per) >= len(env.targets) and all(len(v) >= scenes for v in per.values()):
                break
            continue
        x = sac._prep(obs)
        with torch.no_grad():
            fa = sac.actor.encoder(x)[0].numpy()
            fq = sac.q1.encoder(x)[0].numpy()
            a_det, _ = sac.actor.sample(x, deterministic=True)
            acts = rng.uniform(-1, 1, (samples, 2)).astype(np.float32)
            q = sac.q1(x.expand(samples, *x.shape[1:]), torch.from_numpy(acts)).numpy()
        hits = np.array([env.grasp_at_pixel(*action_to_pixel(a, env._det), physics=False)[0] for a in acts])
        det_hit = env.grasp_at_pixel(*action_to_pixel(a_det[0].numpy(), env._det), physics=False)[0]
        rows.append({"fa": fa, "fq": fq, "a": a_det[0].numpy(), "auc": auc(q, hits) if 0 < hits.sum() < samples else None,
                     "det": float(det_hit)})
    out = {"run": Path(run_dir).name}
    all_rows = [r for v in per.values() for r in v]
    for key, name in (("fa", "actor"), ("fq", "critic")):
        f = np.stack([r[key] for r in all_rows])
        out[f"{name}_dead"] = float((np.abs(f).max(0) == 0).mean())
        out[f"{name}_feature_std"] = float(f.std(0).mean())
    for t, rows in per.items():
        aucs = [r["auc"] for r in rows if r["auc"] is not None]
        out[t] = {"action_std": float(np.stack([r["a"] for r in rows]).std(0).mean()),
                  "critic_auc": float(np.mean(aucs)) if aucs else None,
                  "deterministic_hit": float(np.mean([r["det"] for r in rows]))}
    return out


def fmt(h: dict) -> str:
    s = (f"{h['run']:38s} actor dead {h['actor_dead']:.2f} std {h['actor_feature_std']:.4f} | "
         f"critic dead {h['critic_dead']:.2f} std {h['critic_feature_std']:.4f}")
    for t in sorted(k for k, v in h.items() if isinstance(v, dict)):
        v = h[t]
        a = "  -  " if v["critic_auc"] is None else f"{v['critic_auc']:.2f}"
        s += f" | {t}: act-std {v['action_std']:.3f} auc {a} det {v['deterministic_hit']:.2f}"
    return s


if __name__ == "__main__":
    for d in sys.argv[1:]:
        h = health(d)
        print(fmt(h), flush=True)
        (Path(d) / "health.json").write_text(json.dumps(h, indent=2))
