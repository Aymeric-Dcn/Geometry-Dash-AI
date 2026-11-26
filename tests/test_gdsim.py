"""Physics and rules of the simulator (sim/gdsim.py)."""
import unittest

from sim.gdsim import GDEnv, GRAVITY, JUMP_V, PHYS_HZ, SPEED, TICKS_PER_STEP, PlayerState, play

EMPTY = ["." * 100]
STEP_DX = SPEED * TICKS_PER_STEP / PHYS_HZ          # blocks travelled per agent decision


def run(rows, actions):
    env = GDEnv(rows)
    env.reset()
    rewards = []
    for a in actions:
        _, reward, terminated, truncated, _ = env.step(a)
        rewards.append(reward)
        if terminated or truncated:
            break
    return env, rewards


class Movement(unittest.TestCase):
    def test_runs_at_constant_speed_on_flat_ground(self):
        env, rewards = run(EMPTY, [0] * 30)
        self.assertAlmostEqual(env.state.x, 30 * STEP_DX, places=6)
        self.assertEqual(env.state.y, 0.0)
        self.assertTrue(env.state.grounded)
        for r in rewards:                               # reward = progress in blocks
            self.assertAlmostEqual(r, STEP_DX, places=6)

    def test_jump_height_matches_the_physics(self):
        env = GDEnv(EMPTY)
        env.reset()
        heights = []
        for i in range(40):
            env.step(1 if i == 0 else 0)
            heights.append(env.state.y)
        apex = JUMP_V ** 2 / (2 * GRAVITY)              # ~2.2 blocks
        self.assertAlmostEqual(max(heights), apex, delta=0.1)
        self.assertTrue(env.state.grounded)             # back on the ground after the jump

    def test_holding_the_button_jumps_again_on_landing(self):
        env = GDEnv(EMPTY)
        env.reset()
        takeoffs, was_grounded = 0, True
        for _ in range(120):
            env.step(1)
            if was_grounded and not env.state.grounded:
                takeoffs += 1
            was_grounded = env.state.grounded
        self.assertGreaterEqual(takeoffs, 3)

    def test_same_inputs_give_the_same_run(self):
        actions = [0, 0, 1, 0, 0, 0, 1, 1, 0] * 20
        self.assertEqual(play(actions, "stereo_lite"), play(actions, "stereo_lite"))


class Obstacles(unittest.TestCase):
    def test_spike_kills(self):
        env, rewards = run(["..........^........."], [0] * 100)
        self.assertTrue(env.state.dead)
        self.assertLess(rewards[-1], 0)                 # -10 on death outweighs the progress
        self.assertLess(env.state.x, 11)

    def test_jumping_over_a_spike_survives(self):
        # Jump a few steps before the spike at x = 10.
        jump_at = int(7.5 / STEP_DX)
        actions = [1 if i == jump_at else 0 for i in range(120)]
        env, _ = run(["..........^.........................."], actions)
        self.assertFalse(env.state.dead)
        self.assertGreater(env.state.x, 12)

    def test_running_into_the_side_of_a_block_kills(self):
        env, _ = run(["." * 12 + "#" * 20 + "." * 10], [0] * 100)
        self.assertTrue(env.state.dead)
        self.assertAlmostEqual(env.state.x, 11.0, delta=0.1)

    def test_the_cube_can_land_on_a_block(self):
        from sim.search_bot import solve
        rows = ["." * 12 + "#" * 20 + "." * 10]
        actions, _, _ = solve(rows)
        self.assertIsNotNone(actions)
        trajectory = play(actions, rows)
        self.assertTrue(trajectory[-1].won)
        self.assertTrue(any(s.grounded and abs(s.y - 1.0) < 1e-9 for s in trajectory))


class Episode(unittest.TestCase):
    def test_leaving_the_level_wins_with_a_bonus(self):
        env, rewards = run(["." * 10], [0] * 100)
        self.assertTrue(env.state.won)
        self.assertGreater(rewards[-1], 50.0)
        self.assertEqual(env.progress(), 1.0)

    def test_episode_is_truncated_after_max_seconds(self):
        env = GDEnv(["." * 10_000], max_seconds=1)
        env.reset()
        truncated, steps = False, 0
        while not truncated:
            _, _, terminated, truncated, _ = env.step(0)
            steps += 1
            self.assertFalse(terminated)
        self.assertEqual(steps, PHYS_HZ // TICKS_PER_STEP)

    def test_reset_can_start_from_a_checkpoint(self):
        env = GDEnv(EMPTY)
        start = PlayerState(x=40.0)
        obs, _ = env.reset(start_state=start)
        self.assertEqual(obs[0], 40.0)
        env.step(0)
        self.assertAlmostEqual(env.state.x, 40.0 + STEP_DX, places=6)

    def test_observation_is_blind(self):
        # Same position in two levels with different obstacles ahead: identical observations.
        a, b = GDEnv(["." * 50]), GDEnv(["." * 20 + "^" * 5 + "." * 25])
        a.reset()
        b.reset()
        for _ in range(10):
            obs_a, *_ = a.step(0)
            obs_b, *_ = b.step(0)
        self.assertEqual(obs_a, obs_b)


if __name__ == "__main__":
    unittest.main()
