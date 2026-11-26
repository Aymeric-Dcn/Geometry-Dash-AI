"""The search bot and the random level generator (sim/search_bot.py, sim/levelgen.py)."""
import unittest

from sim.gdsim import play
from sim.levelgen import HEIGHT, generate, solvable
from sim.levels import LEVELS
from sim.search_bot import solve


class SearchBot(unittest.TestCase):
    def test_solves_every_hand_made_level(self):
        for name in LEVELS:
            with self.subTest(level=name):
                actions, sims, _ = solve(name)
                self.assertIsNotNone(actions)
                self.assertTrue(play(actions, name)[-1].won)     # the solution really wins

    def test_reports_an_impossible_level(self):
        actions, _, _ = solve(["....." + "^" * 12 + "....."])  # too long to jump over
        self.assertIsNone(actions)


class LevelGenerator(unittest.TestCase):
    def test_same_seed_same_level(self):
        self.assertEqual(generate(seed=3), generate(seed=3))
        self.assertNotEqual(generate(seed=3), generate(seed=4))

    def test_generated_levels_are_well_formed_and_beatable(self):
        for seed in range(5):
            with self.subTest(seed=seed):
                rows = generate(seed)
                self.assertEqual(len(rows), HEIGHT)
                self.assertEqual(len({len(r) for r in rows}), 1)
                self.assertTrue(set("".join(rows)) <= set(".#^"))
                self.assertTrue(set(r[:8] for r in rows) == {"." * 8})   # a calm start
                actions, _, _ = solve(rows)
                self.assertIsNotNone(actions)

    def test_solvable_rejects_an_impossible_level(self):
        self.assertTrue(solvable(["......^......"]))
        self.assertFalse(solvable(["....." + "^" * 12 + "....."]))


if __name__ == "__main__":
    unittest.main()
