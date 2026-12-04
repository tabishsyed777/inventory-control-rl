import unittest
from train import train, evaluate


class IntegrationTests(unittest.TestCase):
    def test_training_and_held_out_evaluation(self):
        first = train(episodes=300, seed=10)
        self.assertEqual(first, train(episodes=300, seed=10))
        result = evaluate(first, episodes=10, seed=90000)
        self.assertEqual(result['episodes'], 10)
        self.assertIsInstance(result['mean_return'], float)

    def test_random_baseline_reproducible(self):
        self.assertEqual(evaluate({}, episodes=10, random_policy=True), evaluate({}, episodes=10, random_policy=True))
