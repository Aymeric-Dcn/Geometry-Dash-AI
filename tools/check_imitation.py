"""
Why does imitation work offline but not in the game? (debugging tool, mod v0.5.1+)

Open any level in GD, then:
    python -m tools.check_imitation 1          # Stereo Madness, with the lazy bot's clean run

1. Replays the clean run twice and compares what the network sees, step by step: the view must be
   exactly the same both times (the game is deterministic), otherwise imitation cannot work.
2. Trains a network to imitate the run (about a minute), then lets it play the level from the start
   and reports the first step where it does something different from the demonstration, with what it
   saw there compared to what was recorded.
"""
import os
import sys

import numpy as np

from deep.mlp import MLP
from deep.realdqn import SIZE, observe
from realenv import RealGDEnv
from run_batch import LEVELS


def record(env, level_id, actions):
    env.load_level(level_id)
    env.normal_mode()
    env.reset()
    obs, held = [], 0
    for a in actions:
        obs.append(observe(env, held))
        env.step(a)
        held = a
        if env.state.dead or env.state.won:
            break
    return np.array(obs)


def main():
    level_id = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    name = LEVELS[level_id]
    actions = [int(c) for c in open(os.path.join("results", "clean", f"{name}.txt")).read().strip()]
    env = RealGDEnv(speed=20, max_fall=1.5)

    o1 = record(env, level_id, actions)
    o2 = record(env, level_id, actions)
    n = min(len(o1), len(o2))
    diff = np.abs(o1[:n] - o2[:n]).max(axis=1)
    bad = np.where(diff > 1e-4)[0]
    print(f"1. Two recordings: {len(o1)} and {len(o2)} steps; "
          + (f"FIRST DIFFERENCE at step {bad[0]} (max diff {diff[bad[0]]:.3f}), {len(bad)} steps differ"
             if len(bad) else "identical views at every step"))

    acts = np.array(actions[:len(o1)])
    rng = np.random.default_rng(0)
    net = MLP([SIZE, 128, 64, 2])
    for k in range(20000):                      # plain imitation (cross-entropy)
        i = rng.integers(0, len(o1), 64)
        q = net.forward(o1[i], keep=True)
        p = np.exp(q - q.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        p[np.arange(64), acts[i]] -= 1
        net.backward(p / 64)
        net.step(5e-4)
    pred = net.forward(o1).argmax(1)
    wrong = np.where(pred != acts)[0]
    print(f"2. Imitation on the recorded views: {100 * (pred == acts).mean():.1f}% right; "
          f"first mistake at step {wrong[0] if len(wrong) else '-'}")

    env.load_level(level_id)
    env.normal_mode()
    env.reset()
    held = 0
    for t in range(len(actions)):
        s = observe(env, held)
        a = int(net.forward(s[None])[0].argmax())
        if t < len(o1) and (a != actions[t] or np.abs(s - o1[t]).max() > 1e-4):
            d = np.abs(s - o1[t])
            print(f"3. Playing: first difference at step {t}: network {a}, demonstration {actions[t]}; "
                  f"view difference {d.max():.3f} (in {int((d > 1e-4).sum())} inputs, "
                  f"first input index {int(np.argmax(d > 1e-4))})")
            print(f"   player: x={env.raw.x:.1f} y={env.raw.y:.1f} mode={env.raw.mode} {env.raw.percent:.1f}%")
            break
        env.step(a)
        held = a
        if env.state.dead:
            print(f"3. Playing: died at step {t} ({env.raw.percent:.1f}%) with no difference before")
            break
    else:
        print("3. Playing: the network reproduced the whole run")
    env.close()


if __name__ == "__main__":
    main()
