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
    detector: str = "oracle"    # "oracle" now; "yolo" from M5
    init_from: str | None = None  # path to a final.pt whose networks start this run (Stage B <- Stage A)
    eval_episodes: int = 100
    memory: bool = False          # env adds the "tried here" channel (docs/stage_b_banana_options.md, option 1)
    replay_success_boost: float = 1.0   # option 2: sampling weight multiplier for successful attempts
    replay_attempt_decay: float = 0.0   # option 2: sampling weight is attempt^-decay (stuck scenes count less)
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
