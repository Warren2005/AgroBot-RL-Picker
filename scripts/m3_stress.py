"""Stress tests for the MuJoCo GraspEnv (beyond the unit tests).

    python -u scripts/m3_stress.py solvable margins robust learn [N]

solvable : is every Stage B scene solvable, and how big is the success region in action space?
margins  : how much positional error can a grasp tolerate? (precision demanded of a policy)
robust   : crashes, drift, leaks, determinism, extreme actions, physics settling, visibility
learn    : can a small CNN predict the success map from the 64x64 state? (learnability proxy)
"""
import hashlib
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from envs.mujoco_grasp import MujocoGraspEnv, action_to_pixel
from envs.scene import SLOTS
from envs.sim_config import SimConfig
from envs.suction import check_seal
from eval.heatmap import action_grid_success, success_heatmap

A = lambda *x: np.array(x, dtype=np.float32)


def pct(x, q):
    return float(np.percentile(x, q)) if len(x) else float("nan")


def solvable(n=300):
    print(f"\n=== solvable: {n} random Stage B scenes (scales and layouts vary) ===")
    env = MujocoGraspEnv(stage="B", sim=SimConfig(resample_every=5))
    rows = []
    for ep in range(n):
        env.reset(seed=ep)
        t = env._target
        grid = action_grid_success(env, 33)
        full = success_heatmap(env)["mask"]
        rows.append((t, env._scales.get(t, 1.0), grid.mean(), int(full.sum()), full.mean()))
    for t in ("block", "banana"):
        r = [x for x in rows if x[0] == t]
        g = np.array([x[2] for x in r]); px = np.array([x[3] for x in r]); sc = np.array([x[1] for x in r])
        print(f"{t:7s} n={len(r):3d}  action-space success area: min {g.min():.3f}  p5 {pct(g,5):.3f}  "
              f"median {np.median(g):.3f}  max {g.max():.3f}")
        print(f"        success pixels: min {px.min()}  p5 {pct(px,5):.0f}  median {np.median(px):.0f}"
              f"   | scenes with ZERO success pixels: {(px == 0).sum()}   with <20 px: {(px < 20).sum()}")
        for lo, hi in ((0.8, 0.93), (0.93, 1.07), (1.07, 1.2)):
            m = (sc >= lo) & (sc < hi + 1e-9)
            if m.any():
                print(f"          scale {lo:.2f}-{hi:.2f}: median area {np.median(g[m]):.3f}, min {g[m].min():.3f}, "
                      f"min pixels {px[m].min()}")


def margins(n_scenes=40):
    print(f"\n=== margins: fraction of successful grasp points that survive a lateral positioning error ===")
    env = MujocoGraspEnv(stage="B", sim=SimConfig(resample_every=5))
    res = {"block": {3: [], 6: []}, "banana": {3: [], 6: []}}
    dirs = [(np.cos(a), np.sin(a)) for a in np.linspace(0, 2 * np.pi, 8, endpoint=False)]
    for ep in range(n_scenes * 3):
        env.reset(seed=1000 + ep)
        t = env._target
        if len(res[t][3]) >= n_scenes // 2 * 1:
            continue
        mask = success_heatmap(env)["mask"]
        u0, v0 = int(round(env._det.u_c - env._det.x / 2)), int(round(env._det.v_c - env._det.y / 2))
        ys, xs = np.nonzero(mask)
        if len(ys) == 0:
            continue
        idx = np.random.default_rng(ep).choice(len(ys), min(150, len(ys)), replace=False)
        body = env._body[t]
        for mm in (3, 6):
            ok = 0
            for k in idx:
                _, info = env.grasp_at_pixel(u0 + xs[k] + 0.5, v0 + ys[k] + 0.5, physics=False)
                px, py, _ = info["grasp_point_3d"]
                ok += all(check_seal(env.model, env.data, px + mm / 1000 * dx, py + mm / 1000 * dy, body, env.sim).ok
                          for dx, dy in dirs)
            res[t][mm].append(ok / len(idx))
    for t in res:
        print(f"{t:7s} successful points still successful after a positioning error of 3 mm: "
              f"{100 * np.mean(res[t][3]):5.1f}%   6 mm: {100 * np.mean(res[t][6]):5.1f}%   (n={len(res[t][3])} scenes)")


def _rss_mb():
    return int(subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())]).split()[0]) / 1024


def _hash_obs(stage, seeds, resample_every=100):
    env = MujocoGraspEnv(stage=stage, sim=SimConfig(resample_every=resample_every))
    h = hashlib.md5()
    for s in seeds:
        h.update(env.reset(seed=s)[0].tobytes())
    return h.hexdigest()


def robust():
    print("\n=== robust ===")
    # 1. long random run: crashes, scene drift, speed drift
    env = MujocoGraspEnv(stage="B", sim=SimConfig(resample_every=20))
    rng = np.random.default_rng(0)
    env.reset(seed=0)
    q_ref, worst, times, n, ep = env.data.qpos.copy(), 0.0, [], 0, 0
    rss0 = _rss_mb()
    while n < 3000:
        t0 = time.time()
        _, _, te, tr, info = env.step(rng.uniform(-1, 1, 2).astype(np.float32))
        times.append(time.time() - t0)
        worst = max(worst, float(np.abs(env.data.qpos - q_ref).max()))
        n += 1
        assert info["reason"] in ("ok", "miss", "wrong_object", "leak", "tilt", "off_image", "no_depth"), info["reason"]
        if te or tr:
            ep += 1
            env.reset(seed=ep)
            q_ref = env.data.qpos.copy()
    print(f"3000 random attempts over {ep} episodes ({ep // 20} model rebuilds): no exceptions")
    print(f"  max change of any object's pose caused by an attempt: {worst:.2e} (0 = scene never disturbed)")
    print(f"  time/attempt first 500: {1000 * np.mean(times[:500]):.1f} ms, last 500: {1000 * np.mean(times[-500:]):.1f} ms")
    print(f"  memory: {rss0:.0f} MB -> {_rss_mb():.0f} MB")

    # 2. extreme / odd actions
    env = MujocoGraspEnv(stage="A"); env.reset(seed=0)
    bad = 0
    for a in [(1, 1), (-1, -1), (1, -1), (-1, 1), (1, 0), (0, 1), (0, 0), (1e-9, 1e-9), (1.0000009, -1.0000009)]:
        env2 = MujocoGraspEnv(stage="A", max_attempts=2); env2.reset(seed=0)
        try:
            env2.step(A(*a))
        except Exception as e:
            bad += 1; print("  action", a, "raised", repr(e))
    for a in [(np.nan, 0), (np.inf, 0), (2, 0), (0, -1.5)]:
        try:
            env.step(np.array(a, dtype=np.float32)); bad += 1; print("  action", a, "was ACCEPTED (should be rejected)")
        except AssertionError:
            pass
    print(f"  extreme actions: {'all handled' if bad == 0 else str(bad) + ' problems'}")

    # 3. physics settling / stability
    env = MujocoGraspEnv(stage="B", sim=SimConfig(resample_every=10))
    worst_v, worst_move = 0.0, 0.0
    import mujoco
    for ep in range(150):
        env.reset(seed=ep)
        on = [n for n in SLOTS if env.data.xpos[env._body[n]][0] < 2.0]
        p0 = {n: env.data.xpos[env._body[n]].copy() for n in on}
        worst_v = max(worst_v, float(np.abs(env.data.qvel).max()))
        d = mujoco.MjData(env.model); d.qpos[:] = env.data.qpos; d.qvel[:] = env.data.qvel
        for _ in range(1000):
            mujoco.mj_step(env.model, d)
        mujoco.mj_forward(env.model, d)
        worst_move = max(worst_move, max(float(np.linalg.norm(d.xpos[env._body[n]] - p0[n])) for n in on))
    print(f"objects after settling: max speed {worst_v:.2e} m/s; max drift over a further 2 s: {1000 * worst_move:.3f} mm")

    # 4. visibility
    mins, touch, none = [], 0, 0
    for ep in range(300):
        env.reset(seed=ep)
        d = env._det
        if d is None:
            none += 1; continue
        mins.append(min(d.x, d.y))
        if d.u_c - d.x / 2 <= 0 or d.v_c - d.y / 2 <= 0 or d.u_c + d.x / 2 >= 640 or d.v_c + d.y / 2 >= 480:
            touch += 1
            print(f"    border case: seed {ep} target {env._target} scale {env._scales.get(env._target, 1.0):.2f} box {d}")
    print(f"300 Stage B scenes: target not detected {none}; box touching the image border {touch}; "
          f"smallest box side {min(mins):.0f} px")

    # 5. other objects inside the target's box
    frac = []
    for ep in range(200):
        env.reset(seed=ep)
        d = env._det
        u0, u1 = int(d.u_c - d.x / 2), int(d.u_c + d.x / 2); v0, v1 = int(d.v_c - d.y / 2), int(d.v_c + d.y / 2)
        patch = env._bodies[v0:v1, u0:u1]
        other = np.isin(patch, [env._body[n] for n in SLOTS if n != env._target])
        frac.append(other.mean())
    frac = np.array(frac)
    print(f"other objects' pixels inside the target box: scenes with any {np.mean(frac > 0) * 100:.0f}%, "
          f"mean share {100 * frac.mean():.1f}%, worst {100 * frac.max():.1f}%")

    # 6. determinism
    a = _hash_obs("B", range(8)); b = _hash_obs("B", range(8))
    code = ("import sys;sys.path.insert(0,'.');from scripts.m3_stress import _hash_obs;print(_hash_obs('B',range(8)))")
    root = Path(__file__).resolve().parents[1]
    c = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=root).stdout.strip().splitlines()[-1]
    print(f"determinism: same process {'OK' if a == b else 'DIFFERS'}; fresh process {'OK' if a == c else 'DIFFERS'}")
    e1 = MujocoGraspEnv(stage="B", appearance_seed=0); o1 = e1.reset(seed=7)[0]
    e2 = MujocoGraspEnv(stage="B", appearance_seed=0)
    for s in (1, 2, 3):
        e2.reset(seed=s)
    o2 = e2.reset(seed=7)[0]
    print(f"history independence with appearance_seed (reset(seed=7) after different histories): {'identical' if np.array_equal(o1, o2) else 'DIFFERENT'}")


def learn(n_train=1500, n_test=300, n=33):
    import torch
    import torch.nn as nn
    print(f"\n=== learn: supervised proxy. Predict the {n}x{n} success map from the 64x64 state ===")
    env = MujocoGraspEnv(stage="B", sim=SimConfig(resample_every=5))

    def make(count, off):
        X, Y, T = [], [], []
        for k in range(count):
            obs, info = env.reset(seed=off + k)
            X.append(obs[..., 0]); Y.append(action_grid_success(env, n)); T.append(info["target_slot"])
        return np.array(X), np.array(Y), np.array(T)

    t0 = time.time()
    Xtr, Ytr, Ttr = make(n_train, 0)
    Xte, Yte, Tte = make(n_test, 100_000)
    print(f"  built {n_train}+{n_test} labelled scenes in {time.time() - t0:.0f} s")
    torch.manual_seed(0)
    net = nn.Sequential(nn.Conv2d(1, 32, 8, 4), nn.ReLU(), nn.Conv2d(32, 64, 4, 2), nn.ReLU(),
                        nn.Conv2d(64, 64, 3, 1), nn.ReLU(), nn.Flatten(), nn.Linear(1024, 512), nn.ReLU(),
                        nn.Linear(512, n * n))
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    xt = torch.tensor(Xtr, dtype=torch.float32)[:, None] / 255; yt = torch.tensor(Ytr, dtype=torch.float32).reshape(-1, n * n)
    xe = torch.tensor(Xte, dtype=torch.float32)[:, None] / 255
    t0 = time.time()
    for epoch in range(40):
        perm = torch.randperm(len(xt))
        for i in range(0, len(xt), 64):
            b = perm[i:i + 64]
            loss = nn.functional.binary_cross_entropy_with_logits(net(xt[b]), yt[b])
            opt.zero_grad(); loss.backward(); opt.step()
    print(f"  trained 40 epochs in {time.time() - t0:.0f} s, final train loss {loss.item():.4f}")
    with torch.no_grad():
        pred = net(xe).numpy().reshape(-1, n, n)
    c = n // 2
    for t in ("block", "banana"):
        m = Tte == t
        best = np.array([pred[k].reshape(-1).argmax() for k in np.nonzero(m)[0]])
        hit = np.array([Yte[k].reshape(-1)[b] for k, b in zip(np.nonzero(m)[0], best)])
        solvable = Yte[m].reshape(m.sum(), -1).any(axis=1).mean()
        print(f"  {t:7s} held-out scenes {m.sum():3d}: learned-map first-try {100 * hit.mean():5.1f}%   "
              f"box centre {100 * Yte[m][:, c, c].mean():5.1f}%   random {100 * Yte[m].mean():5.1f}%   "
              f"ceiling (some grid action works) {100 * solvable:5.1f}%")


if __name__ == "__main__":
    args = sys.argv[1:] or ["solvable", "margins", "robust"]
    for a in args:
        if a == "solvable": solvable()
        elif a == "margins": margins()
        elif a == "robust": robust()
        elif a == "learn": learn()
