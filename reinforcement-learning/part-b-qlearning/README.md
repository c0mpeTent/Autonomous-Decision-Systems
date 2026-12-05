# Module 2B: Autonomous Highway Controller (`HighwayEnv`)

Sample-efficient reinforcement learning controller for stochastic multi-lane autonomous driving under unknown transition dynamics and strict training latency caps.

## Key Engineering Highlights
- **14× Ego-Relative State Space Compression:** Projects the raw 6D tabular state $x_t = (s_t, l_t, d_t^1, d_t^2, d_t^3, d_t^4)$ (`10,000` states) onto ego-centric local neighborhood features `(speed, own_dist, left_dist, right_dist)` with road-boundary wall sentinels (`720` states / `3,600` Q-states), enabling rapid cross-lane generalization within tight training budgets.
- **Online Empirical Model + Dyna-Q Planning (`K = 30`):** Tracks exact transition counts and reward totals online to perform immediate parameter-free Bellman backups alongside 30 cyclic background planning updates per step and an end-of-budget full convergence sweep ($\Delta < 10^{-6}$).
- **1-Step Delayed Collision Credit Assignment:** Detects the simulator's 1-step delayed collision emission (`r = -5.0`) and retroactively attributes terminal crash credit (`pend_r + gamma * r`) to the preceding hazardous state-action transition, while properly bootstrapping 1,000-step horizon truncations.
- **Adaptive Time-Budgeted Exploration & Safety Fallback:** Pairs an horizon-invariant exponential $\epsilon$-greedy decay schedule $\epsilon(t) = 0.02 + 0.98 e^{-4t/T}$ with a deterministic lane-clearance heuristic fallback for zero-shot safety on unvisited states.

## Benchmark Performance
| Evaluation Metric | Reference Baseline | Controller Result |
| :--- | :---: | :---: |
| **Mean Discounted Return ($\gamma = 0.99$)** | `~5.00` (`T = 240 s`) | **`6.91`** (`+38.2%` over baseline in just `T = 20 s`) |
| **Adversarial Seed & Discount Suite (30 Cases)** | Reference Q-Learner | **Outperformed in `28 / 30` (`93.3%`)** cases, **`0` errors** |

## CLI Usage
```bash
# Train for T = 60 seconds and render GIF rollouts to ./outputs/highway
python run.py --num_runs 10 --T 60 --output_dir ./outputs/highway --df 0.99

# Fast headless evaluation across 50 runs (--no_visualize)
python run.py --num_runs 50 --T 60 --output_dir ./outputs/highway --df 0.99 --no_visualize
```
