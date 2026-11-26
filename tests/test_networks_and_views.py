"""The NumPy neural network (deep/mlp.py) and the grids it sees (sim/vision.py, deep/realview.py)."""
import os
import tempfile
import unittest

import numpy as np

from deep import realview
from deep.mlp import MLP
from sim import vision
from sim.gdsim import Level, PlayerState


class NumpyMLP(unittest.TestCase):
    def test_shapes_and_parameter_count(self):
        net = MLP([5, 8, 2])
        self.assertEqual(net.forward(np.zeros((3, 5), dtype=np.float32)).shape, (3, 2))
        self.assertEqual(net.n_params(), 5 * 8 + 8 + 8 * 2 + 2)

    def test_backward_matches_numerical_gradient(self):
        net = MLP([4, 6, 3], seed=1)
        net.W = [W.astype(np.float64) for W in net.W]     # float64 for a precise finite difference
        net.b = [b.astype(np.float64) + 0.1 for b in net.b]
        rng = np.random.default_rng(2)
        x = rng.standard_normal((5, 4))
        target = rng.standard_normal((5, 3))

        def loss():
            return 0.5 * float(((net.forward(x) - target) ** 2).sum())

        out = net.forward(x, keep=True)
        net.backward(out - target)
        h = 1e-6
        for layer in range(len(net.W)):
            for i, j in [(0, 0), (1, 2), (3, 1)]:
                if j >= net.W[layer].shape[1]:
                    continue
                old = net.W[layer][i, j]
                net.W[layer][i, j] = old + h
                up = loss()
                net.W[layer][i, j] = old - h
                down = loss()
                net.W[layer][i, j] = old
                self.assertAlmostEqual(net.gW[layer][i, j], (up - down) / (2 * h), places=4)

    def test_adam_learns_a_simple_function(self):
        rng = np.random.default_rng(0)
        x = rng.uniform(-1, 1, (256, 2)).astype(np.float32)
        y = np.stack([x[:, 0] + x[:, 1], x[:, 0] - x[:, 1]], axis=1)
        net = MLP([2, 32, 2], seed=0)
        first = None
        for _ in range(500):
            out = net.forward(x, keep=True)
            mse = float(((out - y) ** 2).mean())
            first = first if first is not None else mse
            net.backward(2 * (out - y) / len(x))
            net.step(1e-2)
        self.assertLess(mse, first / 20)

    def test_save_and_load(self):
        a, b = MLP([3, 4, 2], seed=0), MLP([3, 4, 2], seed=5)
        x = np.ones((1, 3), dtype=np.float32)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "net.npz")
            a.save(path)
            b.load(path)
        np.testing.assert_array_equal(a.forward(x), b.forward(x))


class SimulatorGrid(unittest.TestCase):
    def test_grid_sees_the_ground_and_a_spike_ahead(self):
        level = Level(["....^....."])
        obs = vision.grid_obs(level, PlayerState(x=2.0, y=0.0))
        self.assertEqual(obs.shape, (vision.SIZE,))
        g = obs[:-4].reshape(2, vision.ROWS, vision.COLS)
        np.testing.assert_array_equal(g[0, :2], 1.0)       # two rows below the feet: ground
        self.assertEqual(g[0, 2:].sum(), 0.0)              # nothing solid above
        # Spike at x = 4, y = 0: column 4 - (2 - 1) = 3, row 0 - (0 - 2) = 2
        self.assertEqual(g[1, 2, 3], 1.0)
        self.assertEqual(g[1].sum(), 1.0)


class RealGameGrid(unittest.TestCase):
    def test_object_types_go_to_their_channel(self):
        self.assertEqual(realview.channel(0), 0)            # solid
        self.assertEqual(realview.channel(2), 1)            # hazard
        self.assertEqual(realview.channel(12), 2)           # orb / pad / portal
        self.assertIsNone(realview.channel(999))            # ignored

    def test_block_on_the_ground_fills_its_cell(self):
        # A 1x1 hazard 3 blocks ahead, on the player's level, player on the ground, aligned on the grid.
        g = realview.grid([(2, 3.0, 0.0, 1.0, 1.0)], height_above_ground=0.0, frac_x=0.0)
        self.assertEqual(g.shape, (3, realview.ROWS, realview.COLS))
        self.assertAlmostEqual(float(g[1, realview.BELOW, 4]), 1.0)
        self.assertAlmostEqual(float(g[1].sum()), 1.0)
        np.testing.assert_array_equal(g[0, :realview.BELOW], 1.0)   # the ground below the feet
        self.assertEqual(float(g[0, realview.BELOW:].sum()), 0.0)

    def test_object_between_two_cells_is_split(self):
        g = realview.grid([(0, 3.5, 2.0, 1.0, 1.0)], height_above_ground=3.0, frac_x=0.0)
        row = realview.BELOW + 2
        self.assertAlmostEqual(float(g[0, row, 4]), 0.5)
        self.assertAlmostEqual(float(g[0, row, 5]), 0.5)


if __name__ == "__main__":
    unittest.main()
