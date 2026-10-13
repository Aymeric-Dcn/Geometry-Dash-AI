"""
"Lazy" bot (no AI): plays a whole level pressing the button ONLY when it has to, with a
backtracking search in the real game. Its runs are clean demonstrations for the neural network:
every press has a visible reason (an obstacle ahead), unlike the blind agent's runs, which press
almost one step in two because it never saw the obstacles.

Open any level in GD (mod v0.5.0+), then:
    python -m tools.clean_run 1-5            # writes results/clean/<level>.txt for each level
    python -m tools.clean_run 3 --max-minutes 30

How it works: depth-first search that always tries "do nothing" first and only presses when doing
nothing leads to a death; a state already known to only lead to death is never tried again. So it
jumps as late as possible, the same way at every obstacle. The level is searched in segments: once
a way is found through the next SEGMENT steps, the first COMMIT of them are kept for good and a
practice checkpoint is placed there, so that each backtrack only replays a few seconds of the level.
If a segment has no way through, it goes back one segment and searches again. If it still finds
nothing, the clean part found so far is kept (results/clean/<level>.txt): a partial clean run is
still a good demonstration for the network.
"""
import argparse
import os
import time

from realenv import RealGDEnv
from run_batch import LEVELS, parse_levels

SEGMENT = 240        # search this far ahead of the checkpoint (4 s)...
COMMIT = 120         # ...then keep the first 2 s for good and move the checkpoint there
REPEAT = 3           # outside cube mode (ship, wave...), decide every 3 steps: far fewer branches


def key(env, held):
    r = env.raw
    return (env.steps, round(r.y, 2), round(r.y_velocity, 2), held, r.mode)


def search(env, cp, base, start_step, goal, deadline, max_respawns=20000):
    """Lazy depth-first search from checkpoint cp (None = start of the level), after replaying the
    already-kept actions `base` that follow it. Returns the new actions of a path reaching step `goal`
    (or the end), or None."""
    def goto(actions):
        env.reset(start_state=cp)
        for a in base + actions:
            env.step(a)

    dead, stack, actions = set(), [("start", [])], []
    moves_of = []                                       # how many steps each decision on the stack took
    synced, respawns = False, 0
    while stack and respawns < max_respawns and time.time() < deadline:
        k, tried = stack[-1]
        if len(tried) == 2 or k in dead:
            dead.add(k)
            stack.pop()
            if len(moves_of) > 0:
                del actions[len(actions) - moves_of.pop():]
            synced = False
            continue
        a = 0 if 0 not in tried else 1                   # lazy: "do nothing" first
        tried.append(a)
        if not synced:
            goto(actions)
            respawns += 1
        # In cube mode one decision = one step; in the other modes the action is held REPEAT steps
        n = 1 if env.raw.mode == 0 else REPEAT
        moves = []
        for _ in range(n):
            env.step(a)
            moves.append(a)
            if env.state.dead or env.state.won:
                break
        synced = True
        held = a
        if env.state.dead or key(env, held) in dead:
            synced = False
            continue
        actions.extend(moves)
        if env.state.won or start_step + len(actions) >= goal:
            return actions
        stack.append((key(env, held), []))
        moves_of.append(len(moves))
    return None


def clean_level(env, level_id, max_minutes):
    name = LEVELS[level_id]
    env.load_level(level_id)
    env.normal_mode()
    env.air_checkpoints = True
    deadline = time.time() + 60 * max_minutes
    t0 = time.time()
    env.reset()
    path, states, cp = [], [env.state], None          # committed actions from the start, their states
    history = []                                      # (path, states, cp) before each commit, to go back
    commit = COMMIT
    while True:
        base = path[cp.step:] if cp else list(path)       # kept actions after the checkpoint
        try:
            found = search(env, cp, base, len(path), len(path) + SEGMENT, deadline)
        except RuntimeError as e:
            # GD did not respawn exactly at this checkpoint (it happens at a few places of some
            # levels): go back one segment and keep a shorter part, so the next checkpoint lands
            # somewhere else
            if not history or time.time() > deadline:
                print(f"  {name}: checkpoint not reproducible ({e}); keeping the clean part")
                return path, False
            print(f"  {name}: checkpoint at step {cp.step} not reproducible, placing another one")
            path, states, cp = history.pop()
            commit = max(15, commit // 2 - 7)
            continue
        if found is None:
            if history and time.time() < deadline:
                # The part kept last time may lead into a dead end: go back one segment, search again
                # from there with a longer horizon
                path, states, cp = history.pop()
                base = path[cp.step:] if cp else list(path)
                found = search(env, cp, base, len(path), len(path) + 2 * SEGMENT, deadline)
            if found is None:
                print(f"  {name}: stuck at step {len(path)} ({env.raw.percent:.1f}%, "
                      f"mode {env.raw.mode}), no clean way found: keeping the clean part")
                return path, False
        # Replay the found segment from the checkpoint to record its states, then keep part of it
        env.reset(start_state=cp)
        for a in base:
            env.step(a)
        seg_states = []
        for a in found:
            env.step(a)
            seg_states.append(env.state)
        if env.state.won:
            path += found
            print(f"  {name}: WON, {len(path)} steps, {sum(path)} presses "
                  f"({100 * sum(path) / len(path):.0f}% of the steps), {(time.time() - t0) / 60:.1f} min")
            return path, True
        history.append((list(path), list(states), cp))
        keep = min(commit, len(found))
        commit = COMMIT
        path += found[:keep]
        states += seg_states[:keep]
        new_cp = env.make_checkpoint(len(path) - 1, path, states)
        if new_cp is not None:
            cp = new_cp
            # the checkpoint may sit a little before the end of the kept part: cut the path there
            del path[cp.step:]
            del states[cp.step + 1:]
        print(f"  {name}: {env.raw.percent:5.1f}%  step {len(path)}  presses so far {sum(path)}  "
              f"({(time.time() - t0) / 60:.1f} min)", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("levels", nargs="?", default="1-5")
    p.add_argument("--max-minutes", type=float, default=40, help="per level")
    p.add_argument("--redo", action="store_true", help="search again levels that already have a clean run")
    args = p.parse_args()
    env = RealGDEnv(speed=20, max_fall=1.5)
    os.makedirs(os.path.join("results", "clean"), exist_ok=True)
    for level_id in parse_levels(args.levels):
        name = LEVELS[level_id]
        if os.path.exists(os.path.join("results", "clean", f"{name}.txt")) and not args.redo:
            print(f"{name}: already done (results/clean/{name}.txt), skipped (--redo to search again)")
            continue
        print(f"{name}:")
        try:
            path, complete = clean_level(env, level_id, args.max_minutes)
        except (RuntimeError, OSError) as e:               # never lose the other levels
            print(f"  {name}: failed ({e}), next level")
            continue
        if not path:
            continue
        # Save first (a crash during the check must not lose the run), then check it from the start,
        # in normal mode. The level is reopened: restarting a level that has just been finished (end
        # animation running) crashed GD.
        out = os.path.join("results", "clean", f"{name}.txt")
        with open(out, "w") as f:
            f.write("".join(map(str, path)))
        env.load_level(level_id)
        env.normal_mode()
        env.reset()
        for a in path:
            env.step(a)
            if env.state.dead or env.state.won:
                break
        ok = env.state.won if complete else not env.state.dead
        what = "WON" if complete else f"partial run up to {env.raw.percent:.1f}%"
        if ok:
            print(f"  check from the start: {what} -> {out}")
        else:
            os.replace(out, out + ".failed")
            print(f"  check from the start FAILED, dies at {env.raw.percent:.1f}% (kept as {out}.failed)")
    env.close()


if __name__ == "__main__":
    main()
