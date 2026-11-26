"""The blind Q-learning agent (train_qlearning.py), on the simulator."""
import random
import unittest

from sim.gdsim import PlayerState, play
from train_qlearning import clock, hold_duration, make_key, train, upgrade_qtable


class Helpers(unittest.TestCase):
    def test_clock(self):
        self.assertEqual(clock(3), "3s")
        self.assertEqual(clock(123), "2m03s")
        self.assertEqual(clock(3723), "1h02m03s")

    def test_keys_by_observation_mode(self):
        s = PlayerState(x=5.0, y=1.3, vy=-2.6, grounded=False)
        self.assertEqual(make_key("x", 12, s), 12)
        self.assertEqual(make_key("state", 12, s, held=1), (12, 5, -3, False, 1))
        self.assertEqual(make_key("fine", 12, s), (12, 21, -10, False, 0))

    def test_old_qtables_are_upgraded_with_both_held_values(self):
        old = {(3, 0, 0, True): [1.0, 2.0], 7: [0.5, 0.0]}
        new = upgrade_qtable(old)
        self.assertEqual(new[(3, 0, 0, True, 0)], [1.0, 2.0])
        self.assertEqual(new[(3, 0, 0, True, 1)], [1.0, 2.0])
        self.assertEqual(new[7], [0.5, 0.0])                 # "x" keys are kept as they are

    def test_hold_duration_is_bounded_and_mostly_short(self):
        random.seed(0)
        durations = [hold_duration(30) for _ in range(5000)]
        self.assertTrue(all(1 <= d <= 30 for d in durations))
        self.assertGreater(sum(d <= 2 for d in durations) / len(durations), 0.4)


class Training(unittest.TestCase):
    def check_beats(self, level, mode, episodes):
        result = train(level, mode=mode, episodes=episodes, verbose=False, seed=0)
        self.assertTrue(result["won"], f"{level} ({mode}) not beaten in {episodes} episodes")
        # The returned run must win on its own, played from the start without checkpoints.
        self.assertTrue(play(result["actions"], level)[-1].won)
        return result

    def test_beats_tuto_in_practice_mode(self):
        self.check_beats("tuto", "practice", 3000)

    def test_beats_stereo_lite_in_practice_mode(self):
        self.check_beats("stereo_lite", "practice", 5000)

    def test_beats_tuto_in_normal_mode(self):
        self.check_beats("tuto", "normal", 5000)

    def test_training_is_reproducible_with_a_seed(self):
        a = train("tuto", episodes=3000, verbose=False, seed=1)
        b = train("tuto", episodes=3000, verbose=False, seed=1)
        self.assertEqual(a["episodes"], b["episodes"])
        self.assertEqual(a["actions"], b["actions"])


if __name__ == "__main__":
    unittest.main()
