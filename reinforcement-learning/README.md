# Module 2: Stochastic MDP Planning & Tabular Reinforcement Learning Suite

This module benchmarks **model-based exact dynamic programming** against **sample-efficient reinforcement learning** under stochastic dynamics, partial transition observability, and strict single-CPU latency budgets.

## Directory Contents
- [`part-a-mdp/`](part-a-mdp/): **Stochastic MDP Engine (`TreasureHunt`)** — Solves $N \times N$ (up to $30 \times 30$) maritime navigation with wind-slip stochasticity and two autonomous patrolling pirates via **Reverse-Topological DAG Sub-MDP Decomposition** and **SIMD/BLAS Tensor Contractions (`np.einsum`)**, converging **$3{,}260\times$ faster** than reference time budgets (`0.24 s` vs `900 s`).
- [`part-b-qlearning/`](part-b-qlearning/): **Autonomous Highway Controller (`HighwayEnv`)** — Learns collision-free high-speed lane-changing with zero prior knowledge of $P(s' \mid s, a)$ or $R(s, a)$ via **14× Ego-Relative State Abstraction (`10,000 → 720` states)**, **Dyna-style Interleaved Q-Value Iteration**, and **1-Step Delayed Crash Credit Assignment**.
- [`TECHNICAL_REPORT.md`](TECHNICAL_REPORT.md): Concise mathematical and algorithmic specification of both engines.

## Quick Start & Execution

### 1. Environment Setup
```bash
conda create -n ads-rl python=3.10 -y
conda activate ads-rl
pip install -r ../requirements.txt
```

### 2. Run Module 2A: Stochastic MDP Planner
```bash
cd part-a-mdp

# 10x10 Grid Benchmark (T = 60s budget; converges in ~0.03s)
python run.py --layout_file tests/1/layout.txt --prob_file tests/1/prob.txt --num_runs 10 --T 60 --output_dir ./outputs/1

# 30x30 Large-Scale Grid Benchmark (T = 900s budget; converges in ~0.24s)
python run.py --layout_file tests/2/layout.txt --prob_file tests/2/prob.txt --num_runs 10 --T 900 --output_dir ./outputs/2 --no_visualize
```

### 3. Run Module 2B: Autonomous Highway Controller
```bash
cd part-b-qlearning

# Train for T = 60s with discount factor 0.99 and evaluate across 10 trajectories
python run.py --num_runs 10 --T 60 --output_dir ./outputs/highway --df 0.99
```
