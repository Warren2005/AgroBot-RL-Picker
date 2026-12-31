"""Run configuration: a YAML file plus command-line overrides, saved next to every run."""
from __future__ import annotations

import copy
import dataclasses
from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class Config:
    # identity: every run has all three
    run_name: str = "dry_run"
    phase: str = "m1"
    seed: int = 0
    # environment / loop
    env: str = "dummy"          # "dummy" or "mujoco"
    stage: str = "A"            # curriculum stage for env "mujoco": "A" or "B" (SPEC.md section 9)
    detector: str = "oracle"    # "oracle", "yolo" (M5) or "full_image" (M6 Without_YOLO)
    yolo_weights: str = "runs/yolo/m5_yolo11n_v2/weights/best.pt"
    yolo_conf: float = 0.25       # minimum box confidence; below it the target counts as not found
    yolo_device: str = "cpu"      # where YOLO inference runs during RL (the SAC update uses `device`)
    init_from: str | None = None  # path to a final.pt whose networks start this run (Stage B <- Stage A)
    eval_episodes: int = 100
    memory: bool = False          # env adds the "tried here" channel (docs/stage_b_banana_options.md, option 1)
    replay_success_boost: float = 1.0   # option 2: sampling weight multiplier for successful attempts
    replay_attempt_decay: float = 0.0   # option 2: sampling weight is attempt^-decay (stuck scenes count less)
    banana_tube: float = 0.018    # banana tube radius in metres (experiment X1 `thick`; design value 0.018)
    shape_coef: float = 0.0       # X3: near-miss reward on failed banana attempts (0 = the paper's reward)
    shape_range: float = 0.05     # X3: distance (m) from the centre line at which the near-miss reward reaches 0
    targets: list | None = None   # Stage B target objects (None = the paper's block and banana)
    episodes: int = 5
    max_attempts: int = 100
    device: str = "cpu"
    log_dir: str = "runs"
    # SAC hyperparameters (Table 1); used from M2
    lr: float = 1e-3
    buffer_size: int = 200_000
    batch_size: int = 64
    gamma: float = 0.99
    tau: float = 0.005
    alpha: float = 0.01
    auto_alpha: bool = False
    warmup_steps: int = 500
    target_entropy: float | None = None   # X4: auto-alpha target (None = -act_dim, the standard choice)
    policy_modes: int = 1                 # X5: number of Gaussians in the actor (1 = the paper's policy)
    # encoder fix (docs/encoder_fix.md); defaults are the paper's
    obs_scale: float | None = None        # None: obs / 255; a number: (obs - 127.5) / obs_scale
    shared_encoder: bool = False          # one critic-trained encoder, actor reads detached features
    activation: str = "relu"              # "relu" or "leaky" in the conv encoder
    encoder_lr_mult: float = 1.0          # encoder learning rate = lr * this
    checkpoint_every: int = 50
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: str | Path, overrides: dict | None = None) -> "Config":
        raw = yaml.safe_load(Path(path).read_text()) or {}
        raw.update({k: v for k, v in (overrides or {}).items() if v is not None})
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        return cls(**raw)

    def run_dir(self) -> Path:
        return Path(self.log_dir) / self.run_name

    def save(self, path: str | Path) -> None:
        Path(path).write_text(yaml.safe_dump(dataclasses.asdict(copy.deepcopy(self)), sort_keys=False))
