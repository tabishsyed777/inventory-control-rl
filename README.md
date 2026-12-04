# Inventory Control RL

A small finite-horizon inventory system. An agent chooses how much stock to order before stochastic demand arrives.

## Environment and reward

State: stock and remaining days. Actions: order 0, 2 or 4 units, capped at warehouse capacity. Demand is uniformly sampled from 0–4. Reward = 4 × sold − 2 × ordered − remaining stock − 3 × lost sales. Episode ends after 12 days.

The environment has a deliberately small, custom Python interface: `reset(seed)` returns the state and `step(action)` returns `(state, reward, done, info)`. It is **not** a Gymnasium environment. Reset is required before stepping and after an episode ends.

## Run on macOS, Linux or Windows

1. Install Python 3.12 or later. No extra packages or paid APIs are required.
2. Open a terminal in this project's folder.
3. Run the tests: `python3 -m unittest discover -s tests -v` (on Windows use `python`).
4. Check syntax: `python3 -m compileall -q .`.
5. Train and evaluate: `python3 train.py`. Change training length with `python3 train.py --episodes 10000`.
6. Optional Docker: `docker build -t inventory-rl .` then `docker run --rm inventory-rl`.

## How learning and evaluation work

`train.py` uses tabular Q-learning, epsilon-greedy exploration, learning rate 0.15 and discount 0.95. The default is 5,000 training episodes with seed 7. Evaluation runs 100 episodes using seeds starting at 100000 and reports a random policy alongside the learned greedy policy. This is one training run, not a statistical comparison across seeds.

Observed on Python 3.12: random mean return -3.39; trained mean return 24.94. This is a toy simulator: demand is independent and stationary, orders arrive instantly, and results are not business forecasts.

## Project files

- `env.py`: transition and reward rules.
- `train.py`: training, random baseline and evaluation.
- `tests/test_env.py`: unit tests for environment behavior and boundaries.
- `tests/test_integration.py`: training/evaluation and reproducibility tests.
- `TEST_REPORT.md`: actual verification results and limitations.
- `.github/workflows/ci.yml`: runs checks on pushes and pull requests.
- `Dockerfile`: optional container execution.

## Limitations and next steps

This is a toy simulator: demand is independent and stationary, orders arrive instantly, and results are not business forecasts. The project does not use a neural network, and the action/state spaces are small. Useful extensions include Gymnasium compatibility, multiple training seeds, broader scenario distributions and stronger benchmark policies.
