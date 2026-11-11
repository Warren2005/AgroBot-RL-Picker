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
    env: str = "dummy"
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
