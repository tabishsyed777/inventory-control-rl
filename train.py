"""Tabular Q-learning with seeded training and separate evaluation."""
import argparse
import random
from env import InventoryEnv


def train(episodes=5000, seed=7):
    rng = random.Random(seed)
    q = {}
    env = InventoryEnv()
    for episode in range(episodes):
        state = env.reset(seed=seed + episode)
        epsilon = max(0.05, 1 - episode / max(1, episodes * 0.8))
        done = False
        while not done:
            values = q.setdefault(state, [0.0] * 3)
            action = rng.randrange(3) if rng.random() < epsilon else max(range(3), key=values.__getitem__)
            new_state, reward, done, _ = env.step(action)
            future = 0 if done else max(q.setdefault(new_state, [0.0] * 3))
            values[action] += 0.15 * (reward + 0.95 * future - values[action])
            state = new_state
    return q


def evaluate(q, episodes=100, seed=100000, random_policy=False):
    rng, returns, successes = random.Random(seed), [], 0
    env = InventoryEnv()
    for episode in range(episodes):
        state, done, total = env.reset(seed=seed + episode), False, 0
        while not done:
            values = q.get(state, [0.0] * 3)
            action = rng.randrange(3) if random_policy else max(range(3), key=values.__getitem__)
            state, reward, done, info = env.step(action)
            total += reward
        returns.append(total)
        successes += bool(info.get('success', False))
    return {'episodes': episodes, 'mean_return': round(sum(returns) / episodes, 2), 'success_rate': successes / episodes if False else None}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--episodes', type=int, default=5000)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error('episodes must be positive')
    q = train(args.episodes)
    print('random:', evaluate({}, random_policy=True))
    print('trained:', evaluate(q))
