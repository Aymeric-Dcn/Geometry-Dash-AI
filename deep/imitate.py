"""
Behaviour cloning in the real game: a network learns to do what the lazy bot did (tools/clean_run.py)
on some levels, by plain supervised learning ("when you see this, do that"), then plays levels it has
never seen. No reinforcement learning at all. Needs mod v0.5.1+ and results/clean/<level>.txt.

Open any level in GD, then:
    python -m deep.imitate --train 1-5 --valid 6 --test 7
    python -m deep.imitate --train 1-5 --test 6,7 --updates 60000
    python -m deep.imitate --show 6        # watch the saved network die: grid + decisions before the death

It records what the network sees along the clean runs, trains on it (cross-entropy, presses weighted
more because they are rare), keeps the network that does best on the validation levels, and reports
how far it gets on every level. Result: deep/imitate_real.npz.
"""
import argparse
import os
import time

import numpy as np

from deep.mlp import MLP
from deep.realdqn import SIZE, frac_x, observe
from deep.realview import draw, grid
from realenv import RealGDEnv
from run_batch import LEVELS, parse_levels


def record(env, level_id):
    name = LEVELS[level_id]
    path = os.path.join("results", "clean", f"{name}.txt")
    if not os.path.exists(path):
        raise SystemExit(f"No clean run for {name}: run  python -m tools.clean_run {level_id}  first.")
    actions = [int(c) for c in open(path).read().strip()]
    env.load_level(level_id)
    env.normal_mode()
    env.reset()
    obs, acts, held = [], [], 0
    for a in actions:
        obs.append(observe(env, held))
        acts.append(a)
        env.step(a)
        held = a
        if env.state.dead or env.state.won:
            break
    print(f"  {name}: {len(acts)} demonstrated moves, {sum(acts)} presses")
    return np.array(obs, np.float32), np.array(acts, np.int64)


def play(env, net, level_id, max_steps=8000):
    env.load_level(level_id)
    env.normal_mode()
    env.reset()
    held, info = 0, {"progress": 0.0, "won": False}
    for _ in range(max_steps):
        held = int(net.forward(observe(env, held)[None])[0].argmax())
        _, _, term, trunc, info = env.step(held)
        if term or trunc:
            break
    return info["progress"], info["won"]


def fmt(env, net, ids):
    out = []
    for i in ids:
        p, w = play(env, net, i)
        out.append((p, w))
    return out, "  ".join(f"{LEVELS[i]}: {'WON' if w else f'{100 * p:.0f}%'}" for i, (p, w) in zip(ids, out))


def show(level_id, path, last=30, every=3):
    """Play a level with the saved network and print what it saw just before dying."""
    env = RealGDEnv(speed=20, max_fall=1.5)
    net = MLP([SIZE, 128, 64, 2])
    net.load(path)
    env.load_level(level_id)
    env.normal_mode()
    env.reset()
    held, hist = 0, []
    for t in range(8000):
        objs = env.view()
        s = observe(env, held)
        q = net.forward(s[None])[0]
        held = int(q.argmax())
        hist.append((t, env.raw.percent, env.raw.mode, env.state.y, env.state.grounded, q, held,
                     draw(grid(objs, env.state.y, frac_x(env))), sorted({o[0] for o in objs})))
        env.step(held)
        if env.state.dead or env.state.won:
            break
    print(f"{LEVELS[level_id]}: {'WON' if env.state.won else f'died at step {t} ({env.raw.percent:.1f}%)'}")
    presses = [h[0] for h in hist if h[6] == 1]
    print(f"presses at steps: {presses[:40]}")
    for t, pct, mode, y, gr, q, a, g, types in hist[-last::every]:
        print(f"\nstep {t}  {pct:.1f}%  mode={mode}  height={y:.2f}  grounded={int(gr)}  "
              f"Q(nothing)={q[0]:.2f} Q(press)={q[1]:.2f} -> {'PRESS' if a else 'nothing'}  object types {types}")
        print(g)
    env.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="1-5")
    ap.add_argument("--valid", default="6")
    ap.add_argument("--test", default="7")
    ap.add_argument("--updates", type=int, default=40000)
    ap.add_argument("--press-weight", type=float, default=3.0, help="presses are rare: count them more")
    ap.add_argument("--eval-every", type=int, default=10000)
    ap.add_argument("--save", default="deep/imitate_real.npz")
    ap.add_argument("--show", type=int, help="only play this level with the saved network and show its death")
    args = ap.parse_args()
    if args.show:
        show(args.show, args.save)
        return
    tr, va, te = (parse_levels(x) if x else [] for x in (args.train, args.valid, args.test))
    t0 = time.time()
    env = RealGDEnv(speed=20, max_fall=1.5)
    print("Recording the clean runs as the network sees them...")
    data = [record(env, i) for i in tr]
    X = np.concatenate([d[0] for d in data])
    Y = np.concatenate([d[1] for d in data])
    rng = np.random.default_rng(0)
    net = MLP([SIZE, 128, 64, 2])
    best = -1.0
    for k in range(1, args.updates + 1):
        i = rng.integers(0, len(X), 64)
        q = net.forward(X[i], keep=True)
        p = np.exp(q - q.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        w = np.where(Y[i] == 1, args.press_weight, 1.0)[:, None]
        p[np.arange(64), Y[i]] -= 1
        net.backward(p * w / 64)
        net.step(5e-4 * (1 - 0.9 * k / args.updates))
        if k % args.eval_every == 0 or k == args.updates:
            acc = (net.forward(X).argmax(1) == Y).mean()
            res_tr, s_tr = fmt(env, net, tr)
            res_va, s_va = fmt(env, net, va)
            score = sum(p + w for p, w in res_va) + 0.1 * sum(p for p, _ in res_tr)
            mark = ""
            if score > best:
                best, mark = score, "  <- best so far, saved"
                net.save(args.save)
            print(f"update {k:6d}  {(time.time() - t0) / 60:4.1f} min  copies the bot {100 * acc:.1f}% of the time\n"
                  f"    trained on: {s_tr}\n    never trained on (validation): {s_va}{mark}", flush=True)
    if te:
        net.load(args.save)
        print(f"\nBest network on levels it has NEVER played: {fmt(env, net, te)[1]}")
    env.close()


if __name__ == "__main__":
    main()
