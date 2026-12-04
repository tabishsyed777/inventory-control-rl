"""Finite-horizon stochastic inventory control."""
import random


class InventoryEnv:
    ACTIONS = (0, 2, 4)

    def __init__(self, horizon=12, capacity=8):
        if horizon < 1 or capacity < 4:
            raise ValueError('horizon must be positive and capacity at least 4')
        self.horizon, self.capacity = horizon, capacity
        self.rng = random.Random()
        self.done = True

    def reset(self, seed=None):
        self.rng.seed(seed)
        self.stock, self.day, self.done = min(4, self.capacity), 0, False
        return self._observation()

    def _observation(self):
        return (self.stock, self.horizon - self.day)

    def step(self, action):
        if self.done:
            raise RuntimeError('reset required')
        if type(action) is not int or action not in range(len(self.ACTIONS)):
            raise ValueError('action must be 0, 1, or 2')
        order = min(self.ACTIONS[action], self.capacity - self.stock)
        available = self.stock + order
        demand = self.rng.randrange(5)
        sold = min(available, demand)
        lost = demand - sold
        self.stock = available - sold
        reward = 4 * sold - 2 * order - self.stock - 3 * lost
        self.day += 1
        self.done = self.day == self.horizon
        return self._observation(), reward, self.done, {'demand': demand, 'sold': sold, 'lost': lost, 'ordered': order}
