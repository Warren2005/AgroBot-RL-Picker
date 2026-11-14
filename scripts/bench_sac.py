"""Updates/s for the paper-size SAC update on each device (PLAN.md M2: pick the faster)."""
import argparse
import time

import numpy as np
import torch

from rl.replay import ReplayBuffer
from rl.sac import SAC


def bench(device: str, n: int = 60, batch: int = 64) -> float:
    rng = np.random.default_rng(0)
    buf = ReplayBuffer(512, (64, 64, 1), 2)
    for _ in range(512):
        buf.add(rng.integers(0, 256, (64, 64, 1), dtype=np.uint8), rng.uniform(-1, 1, 2), 0.0,
                rng.integers(0, 256, (64, 64, 1), dtype=np.uint8), False)
    sac = SAC(device=device)
    sync = torch.mps.synchronize if device == "mps" else (lambda: None)
    for _ in range(10):
        sac.update(buf.sample(batch, device))
    sync()
    t = time.perf_counter()
    for _ in range(n):
        sac.update(buf.sample(batch, device))
    sync()
    return n / (time.perf_counter() - t)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=None)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    print("threads", torch.get_num_threads())
    for dev in ["cpu"] + (["mps"] if torch.backends.mps.is_available() else []):
        print(f"{dev}: {bench(dev):.1f} updates/s")
