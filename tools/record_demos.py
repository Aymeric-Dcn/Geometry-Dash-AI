"""
Records what the neural network sees along the blind agent's winning runs, to check offline that the
view is consistent (debugging tool, needs mod v0.5.1+).

Open any level in GD, then:
    python -m tools.record_demos 1-5
It replays each winning run and writes demos_real.npz: for every step, the observation (as in
deep/realdqn.py), the action taken, the reward, and the player's raw state (x, y, percent, mode).
"""
import sys

import numpy as np

from deep.realdqn import observe
from realenv import RealGDEnv
from replay_wins import find_win
from run_batch import LEVELS, parse_levels


def main():
    ids = parse_levels(sys.argv[1] if len(sys.argv) > 1 else "1-5")
    env = RealGDEnv(speed=20, max_fall=0)
    obs, acts, rews, level, raw = [], [], [], [], []
    for i in ids:
        path = find_win(LEVELS[i])
        if not path:
            print(f"{LEVELS[i]}: no winning run, skipped")
            continue
        actions = [int(c) for c in open(path).read().strip()]
        env.load_level(i)
        env.normal_mode()
        env.reset()
        held = 0
        for a in actions:
            obs.append(observe(env, held))
            raw.append((env.raw.x, env.raw.y, env.raw.y_velocity, env.raw.percent, env.raw.mode,
                        float(env.raw.grounded), env.state.x, env.state.y, env.state.vy))
            _, r, term, _, _ = env.step(a)
            acts.append(a)
            rews.append(r)
            level.append(i)
            held = a
            if term:
                break
        print(f"{LEVELS[i]}: {len(actions)} steps, ends {'WON' if env.raw.won else f'dead at {env.raw.percent:.1f}%'}")
    np.savez_compressed("demos_real.npz", obs=np.array(obs), act=np.array(acts), rew=np.array(rews),
                        level=np.array(level), raw=np.array(raw))
    print(f"Written demos_real.npz ({len(acts)} steps)")
    env.close()


if __name__ == "__main__":
    main()
