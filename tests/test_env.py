import unittest
from env import InventoryEnv


class InventoryTests(unittest.TestCase):
    def test_seed_and_conservation(self):
        a, b = InventoryEnv(), InventoryEnv()
        self.assertEqual(a.reset(42), b.reset(42))
        for _ in range(12):
            before = a.stock
            result = a.step(2)
            self.assertEqual(result, b.step(2))
            _, reward, done, info = result
            self.assertEqual(a.stock, before + info['ordered'] - info['sold'])
            self.assertEqual(reward, 4 * info['sold'] - 2 * info['ordered'] - a.stock - 3 * info['lost'])
            self.assertLessEqual(a.stock, a.capacity)
        self.assertTrue(done)
        with self.assertRaises(RuntimeError):
            a.step(0)

    def test_invalid_actions(self):
        env = InventoryEnv()
        env.reset(1)
        for action in (-1, 3, True, 1.0):
            with self.assertRaises(ValueError):
                env.step(action)
        self.assertEqual(env.day, 0)

    def test_capacity_and_horizon(self):
        env = InventoryEnv(horizon=1, capacity=4)
        env.reset(5)
        _, _, done, info = env.step(2)
        self.assertEqual(info['ordered'], 0)
        self.assertTrue(done)
        with self.assertRaises(ValueError):
            InventoryEnv(horizon=0)
