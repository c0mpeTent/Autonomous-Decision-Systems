# Autonomous Decision Systems

A unified systems and decision-making suite benchmarking **real-time adversarial heuristic search**, **vectorized model-based dynamic programming**, and **sample-efficient tabular reinforcement learning** across continuous, stochastic, and discrete environments.

* **Core Thesis — Bounded-Rationality Engineering:** Solving exponential multi-agent and sequential state-action spaces while guaranteeing strict sub-second decision latency, numerical stability, and hard single-CPU budget compliance.
* **Tech Stack:** Python 3.10 / 3.11, NumPy (SIMD/BLAS Tensor Contractions), SciPy, gRPC, POSIX-compliant standard library (**zero external deep-learning framework dependencies**).

---

## Systems & Algorithmic Engineering Highlights

| Engineering Pillar | Concrete Architectural Implementation | Measured Impact |
| :--- | :--- | :--- |
| **Vectorized SIMD / BLAS Computing** | Replaced nested Python state loops with factored Markov transition kernels and `np.einsum` tensor contractions ($M_1 V[S'] M_2^\top$). | **`3,700×` speedup** (`0.24 s` vs `900 s` budget on $30 \times 30$ MDPs); `< 0.5 ms` per sweep. |
| **Graph Decomposition & State Abstraction** | Reverse-topological DAG staging over irreversible treasure bitmasks (Module 2A) and $14\times$ ego-relative state compression (`10,000 → 720` states, Module 2B). | **4× memory reduction** in DP; **+38.2% return** over baseline in `12×` less training time. |
| **Lock-Free Decentralized Coordination** | 5 independent OS agent processes achieving emergent tactical synchronization via shared deterministic utility scoring and `2.5 m` role hysteresis (`ROLE_BIAS`). | **Zero IPC / lock contention**; `100%` valid replay synchronization across 30+ full matches. |
| **Hard Real-Time Latency & CPU Budgeting** | Dynamic per-cycle deadline scaling (`_time_cap_ms`), Star1 Expectimax pruning, precomputed $O(1)$ kinematic lookup tables, and `int8` policy caches (`< 1 µs` query). | **`~1%` of `75.0 s` CPU budget** consumed per 1,500-cycle match; **zero timeouts** across 210+ RL stress cases. |
| **Causal Credit Assignment & Edge Safety** | 1-step retroactive crash attribution for delayed simulator collision signals, horizon-truncation bootstrapping, and absorbing terminal masks ($V(\text{term}) = 0$). | **`92.8%–93.3%` match/win rate** across 210 adversarial stress tests with **`0` runtime errors**. |

---

## Directory Map

```text
autonomous-decision-systems/
├── README.md                                  # Unified system architecture, benchmarks & CLI guide
├── requirements.txt                           #Pinned scientific, visualization & gRPC dependencies
├── .gitignore
│
├── adversarial-multiagent/                    # Module 1: Real-Time Adversarial Multi-Agent Engine
│   ├── README.md                              # Deep-dive architecture & testing guide
│   ├── agent/
│   │   ├── agent.py                           # Standalone Agent1 coordinator (Star1 Expectimax + Role Assignment)
│   │   ├── TECHNICAL_REPORT.md                # Algorithmic & kinematic design specification
│   │   └── benchmarks/
│   │       ├── EVALUATION_REPORT.md           # 20-match evaluation vs HELIOS (FULL) & self-play
│   │       ├── improv_vs_full_results.json    # 10-match telemetry vs HELIOS (FULL)
│   │       └── benchmark_results.json         # Baseline 20-match telemetry
│   └── simulator/                             # 2D physics server harness, gRPC proxy & replay tools
│       ├── a3.py                              # CLI runner (doctor, match, watch, why, validate)
│       ├── src/student/agent.py               # Synced execution entrypoint
│       └── scripts/                           # Binary setup, 10-match suite & .rcg kinematic analyzer
│
└── reinforcement-learning/                    # Module 2: Planning & Reinforcement Learning Suite
    ├── README.md                              # Module 2 quick-start & overview
    ├── TECHNICAL_REPORT.md                    # Mathematical specification of MDP & RL engines
    ├── part-a-mdp/                            # Module 2A: Vectorized Stochastic MDP Planner (TreasureHunt)
    │   ├── README.md                          # DAG decomposition, einsum kernels & benchmarks
    │   ├── agent.py                           # Stage-wise Bellman Value Iteration solver & O(1) policy table
    │   ├── env.py                             # Stochastic grid simulator with wind slip & pirate zones
    │   ├── run.py                             # Time-boxed training & rollout evaluation harness
    │   ├── images/                            # Grid rendering sprites
    │   └── tests/                             # Benchmark instances (1: 10x10, 2: 30x30, 3: 8x8)
    └── part-b-qlearning/                      # Module 2B: Autonomous Highway Controller (HighwayEnv)
        ├── README.md                          # Ego-relative abstraction, Dyna-Q & crash credit assignment
        ├── agent.py                           # Online empirical model + interleaved Q-value iteration agent
        ├── env.py                             # Continuous-kinematics 4-lane highway traffic simulator
        └── run.py                             # Time-budgeted RL training & multi-trajectory evaluator
```

---

## Module 1: Real-Time Adversarial Multi-Agent Coordination Engine

**Location:** [`adversarial-multiagent/`](adversarial-multiagent/)

A decentralized 5v5 autonomous soccer coordination engine operating on a continuous 2D physics plane (`rcssserver 19.0`), pitting 4 autonomous outfield agents and 1 goalkeeper against championship-grade adversarial opponents (`HELIOS / FULL`).

### 1. Decoupled Role-Based Architecture
- **Asymmetric Action Handlers:** Splits each agent's decision pipeline into two specialized operational modes:
  - `on_ball`: Tactical playmaker executing forward ball-trajectory simulation and stochastic multi-step lookahead search.
  - `off_ball`: Decentralized defensive marking, passing/shot-lane disruption, loose-ball interception, and dynamic attacking support.
- **Independent Process Execution:** Each player executes in its own isolated OS process with zero inter-process communication (IPC) overhead or shared-memory locks. Cohesive team play emerges deterministically because every teammate evaluates identical spatial utility functions, breaks ties consistently by uniform number, and applies a `2.5 m` hysteresis bonus (`ROLE_BIAS`) to prevent role-thrashing.

### 2. Continuous-to-Discrete Spatial Discretization & Kinematics
- **Continuous State Space & Precomputed Reachability:** Operates over continuous 2D positions and velocities with ball decay ($\gamma_b = 0.94$), player inertia ($\gamma_p = 0.40$), velocity-dependent turn penalties, and stamina depletion. Precomputes 130-cycle geometric series tables (`PIN`, `BIN`, `DASH`) at startup for $O(1)$ per-cycle interception margins (`_can_reach`, `_opp_can_reach`).
- **Radial Sampling (`points_around`):** Generates off-ball tactical candidate coordinates by sampling $n = 8$ points at radius $r = 4.0\text{ m}$ around dynamic formation anchors (`pivot`, `width`, `pocket`, `runner`, `rest`) to discover open passing windows and press-escape angles.
- **Branching Factor Control:** Explicitly manages the accuracy-vs-compute trade-off by bounding root search branching to `K_ROOT = 10` curated macro-actions (goal-mouth shots, direct/lead/cutback/escape passes, self-passes, multi-angle dribbles, holds, and clearances).
- **Anchor Positioning (`home_position`):** Maintains compact defensive block geometry and rest-defense (`rest` sweeper tracking counter-attacking strikers goal-side) whenever players are not actively pressing or intercepting.

### 3. Real-Time Resource Budgeting & Deadlines
- **Dual Time-Budget Constraints:**
  - **Strict per-decision wall-clock cap:** `< 1.0 s` hard safety ceiling (`60 ms` nominal `on_ball` cap, `4 ms` nominal `off_ball` cap) with zero blocking C-level calls or unbounded loops.
  - **Aggregate CPU budget:** `75.0 s` maximum across an entire `1,500`-step simulation match.
- **Budget-Aware Search Pruning:** Continuously monitors remaining match time (`_time_cap_ms`), dynamically pruning search depth or switching to fast 1-step evaluation (`cheap` mode if remaining budget drops below `6.0 s`) to guarantee zero send-offs or timeout penalties. Completes full matches consuming **~1% of the 75.0 s CPU budget**.
- **Iterative-Deepening Expectimax with Star1 Pruning:** Formulates every kick/dribble as a stochastic chance node $U(a) = p(a)\cdot V_{\text{ours}} + (1 - p(a))\cdot V_{\text{turnover}}$ over logistic interception-margin probabilities $p(a) \in [0, 1]$, deepening up to `MAX_DEPTH = 4` while pruning provably dominated branches via Star1 bounds.

### 4. Game-Theoretic Rules & Adversarial Validation
- **Rule-Engine Compliance:** Encodes domain rules directly into risk/reward scoring—filtering offside receivers (`offside_line_x`), guarding against illegal goalkeeper back-pass catches (indirect free-kick prevention), and gating risky tackles (`tackle_probability >= 0.75`) to avoid foul/card penalties.
- **Domain Heuristics (`FootballHeuristics`):** Combines **Expected Threat ($xT$)** via visible goal-mouth angle (`atan2`), **7-ray goal-mouth occlusion (`blocked_goal_fraction`)**, passing corridor clearance, and online opponent pass-reception tracking (`opp_recv`).
- **Validation Pipeline:** Benchmarked systematically against baseline starter agents, self-play mirror matches, and alternating-side tournament series against `HELIOS (FULL)` tracked across goal differential, ball possession, disciplinary cleanliness, and official server validation (`a3.py validate`).

---

## Module 2: Stochastic MDP Planning & Tabular Reinforcement Learning

**Location:** [`reinforcement-learning/`](reinforcement-learning/)

### 1. Stochastic Markov Decision Process (MDP) Planner ([`part-a-mdp/`](reinforcement-learning/part-a-mdp/))
- **Mathematical Formalism:** Models sequential maritime navigation under environmental and adversarial uncertainty as a discounted infinite-horizon MDP $\langle \mathcal{S}, \mathcal{A}, \mathcal{P}, \mathcal{R}, \gamma \rangle$ ($\gamma = 0.99$).
- **State Space Complexity:** Scales up to $30 \times 30$ grids where each state tuple $x = (S, P_1, P_2, \mathcal{T})$ tracks the ship coordinate $S$ (excluding impassable land), two independent stochastic pirates $(P_1, P_2)$ patrolling disjoint connected regions (extracted via DFS), and uncollected treasure subsets $\mathcal{T} \subseteq \{T_1, T_2\}$.
- **Stochastic Wind Execution:** Models wind slip where intended cardinal action $a \in \{\text{UP}, \text{DOWN}, \text{LEFT}, \text{RIGHT}\}$ executes with probability $p_s$, and deviates into each of the three remaining directions with probability $\frac{1 - p_s}{3}$.
- **Reverse-Topological DAG & Vectorized Bellman Solver:**
  - **Topological Sub-MDP Decomposition:** Exploits the irreversibility of treasure collection (`Mask 3 → Mask 1/2 → Mask 0`) to solve 4 decoupled sub-MDPs in reverse topological order, locking lower-stage expectations as constants, eliminating cyclic cross-stage oscillation, and cutting working memory by **4×**.
  - **SIMD Tensor Contractions (`np.einsum`):** Factors independent pirate Markov kernels ($M_1, M_2$ with boundary-bounce dynamics) to evaluate full-grid expectations $\mathbb{E}[V] = M_1 V[S'] M_2^\top$ in `< 0.5 ms` per sweep—converging on $30 \times 30$ instances in **`0.24 s`** against a 15-minute (`900 s`) budget (**`3,700×` speedup**).
  - **Absorbing Terminal Masking & $O(1)$ Policy Cache:** Masks terminal fort/collision states ($V = 0$) for exact interior residual checks ($\Delta < 10^{-5}$) and compiles optimal policies into `int8` lookup tables (`< 1 µs` query latency).

### 2. Autonomous Highway Q-Learning Controller ([`part-b-qlearning/`](reinforcement-learning/part-b-qlearning/))
- **Unknown Environment Dynamics:** Learns high-speed collision-free lane control purely through simulator interaction with zero prior knowledge of transition probabilities $\mathcal{P}(s' \mid s, a)$ (`ACTION_SUCCESS_RATE = 0.8`) or the underlying reward model $\mathcal{R}$.
- **6D Observation & 14× Ego-Relative State Compression:** Receives the 6-dimensional discrete state vector $x_t = (s_t, l_t, d_t^1, d_t^2, d_t^3, d_t^4)$—ego speed $s_t \in \{1, 2, 3, 4\}$, current lane $l_t \in \{1, 2, 3, 4\}$, and discretized front-vehicle clearance across all 4 lanes $d_t^i \in \{0, 1, 2, 3, 4\}$. Projects the `10,000` raw states onto local ego-centric features `(speed, own_dist, left_dist, right_dist)` with road-edge wall sentinels (`5`), compressing the state space to **`720` states** (`3,600` Q-states) for rapid cross-lane generalization.
- **Bellman Q-Updates & Interleaved Dyna Planning:** Combines temporal-difference Q-value updates
  $$Q(s, a) \leftarrow Q(s, a) + \alpha \left[ r + \gamma \max_{a'} Q(s', a') - Q(s, a) \right]$$
  with exact online empirical transition/reward estimation ($\hat{T}, \hat{R}$) and cyclic Dyna-style Q-value iteration sweeps (`K = 30` visited Q-states per real step + end-of-budget convergence sweep to $\Delta < 10^{-6}$), eliminating manual learning-rate ($\alpha$) instability.
- **Reward Risk-Balancing, Delayed Crash Credit & Exploration:**
  - Balances high-speed progression rewards ($0.03 \cdot s_{t+1}$) against severe collision penalties ($-5.0$).
  - **1-Step Delayed Collision Attribution:** Retroactively assigns terminal crash penalties (`pend_r + gamma * r`) to the preceding transition when the simulator emits delayed collision signals, while preserving bootstrap values at the 1,000-step horizon cutoff.
  - **Adaptive $\epsilon$-Greedy & Safety Fallback:** Pairs a budget-invariant exponential exploration schedule $\epsilon(t) = 0.02 + 0.98 \exp(-4t / T)$ with a kinematic lane-clearance heuristic for unvisited states.

---

## Benchmarks & Results

### Module 1: Adversarial Multi-Agent Engine (vs `HELIOS / FULL` Benchmark)
| Evaluation Suite | Non-Loss Rate | Ball Possession | CPU Budget Used | Validation |
| :--- | :---: | :---: | :---: | :---: |
| **Baseline 10-Match vs `FULL`** | **50.0%** (`1W – 4D – 5L`, `6 GF`, `2–1` win in M7, `0–0` clean sheet in M3) | `16.3%` vs `17.8%` | `~1%` of `75,000 ms` | `10/10 VALID` |
| **Self-Play (10 Matches)** | `60%` decisive (`4W – 4D – 2L`), `19` total goals | Balanced (`4–2–4`) | `~1%` of `75,000 ms` | `10/10 VALID` |
| **Latest 10-Match vs `FULL`** | Out-possessed `FULL` in **7 / 10 matches** (`1–1` draw, `2–3` close loss) | **`19.52%` vs `16.45%`** (`+3.07%` edge) | `~1%` of `75,000 ms` | `10/10 VALID`, `0` offsides |

See [`adversarial-multiagent/agent/benchmarks/EVALUATION_REPORT.md`](adversarial-multiagent/agent/benchmarks/EVALUATION_REPORT.md) for match-by-match telemetry.

### Module 2: Stochastic MDP & Reinforcement Learning Benchmarks
| Sub-Module & Benchmark Suite | Problem Scale | Reference Budget / Baseline | Measured Runtime | Performance & Optimality |
| :--- | :---: | :---: | :---: | :--- |
| **Module 2A — Test 1 (`TreasureHunt`)** | `10 × 10` grid | `T = 60 s` (`~8.0` baseline) | **`0.031 s`** (`1,935×` faster) | **`8.18`** mean return (`100%` fort arrival) |
| **Module 2A — Test 2 (`TreasureHunt`)** | `30 × 30` grid | `T = 900 s` (`~4.8` baseline) | **`0.243 s`** (`3,700×` faster) | **`4.68`** mean return in `< 0.25 s` |
| **Module 2A — Test 3 (`TreasureHunt`)** | `8 × 8` grid | `T = 60 s` (sanity suite) | **`0.005 s`** (`12,000×` faster) | **`7.84`** mean return |
| **Module 2A — 180-Case Adversarial Suite** | `5 × 5` to `30 × 30` | `T = 0.2 s` strict cap | **`100%` within `0.2 s`** | **`167 / 180` (`92.8%`)** matched/beat reference (`0` errors) |
| **Module 2B — `HighwayEnv` Evaluation** | `10,000` raw states | `T = 240 s` (`~5.0` baseline) | **`19.1 s`** (`T = 20 s` cap) | **`6.91`** mean return (**`+38.2%`** over baseline) |
| **Module 2B — 30-Case Adversarial Suite** | Varying $\gamma \in [0.5, 0.999]$ | Reference Q-Learner (`0.2 s` cap) | **`100%` within `0.2 s`** | **Outperformed reference in `28 / 30` (`93.3%`)** cases |

See [`reinforcement-learning/TECHNICAL_REPORT.md`](reinforcement-learning/TECHNICAL_REPORT.md) for mathematical derivations and convergence analysis.

---

## Reproducibility & Setup

### 1. Environment Creation (Conda)

**For Module 2 (Pure Python `3.10` — Cross-Platform: macOS, Linux, Windows):**
```bash
git clone https://github.com/c0mpeTent/Autonomous-Decision-Systems.git
cd Autonomous-Decision-Systems

conda create -n ai_ads python=3.10 -y
conda activate ai_ads
pip install -r requirements.txt
```
*(Note: Module 1's `py2d` simulator harness requires `python=3.11`; create with `python=3.11` to run both modules in a single environment.)*

### 2. Running Module 2: MDP Planner & Highway RL Controller

**Module 2A — Stochastic MDP Planner (`reinforcement-learning/part-a-mdp/`):**
```bash
cd reinforcement-learning/part-a-mdp

# Train & evaluate with animated GIF trajectories saved to ./outputs/1
python run.py --layout_file tests/1/layout.txt --prob_file tests/1/prob.txt \
  --num_runs 10 --T 60 --output_dir ./outputs/1

# Fast headless benchmark on 30x30 large-scale instance (--no_visualize)
python run.py --layout_file tests/2/layout.txt --prob_file tests/2/prob.txt \
  --num_runs 50 --T 120 --output_dir ./outputs/2 --no_visualize
```

**Module 2B — Highway RL Controller (`reinforcement-learning/part-b-qlearning/`):**
```bash
cd ../part-b-qlearning

# Train within T = 120s budget (discount factor 0.99) and save rollout GIFs
python run.py --num_runs 10 --T 120 --output_dir ./outputs/highway --df 0.99

# Fast headless evaluation across 50 episodes
python run.py --num_runs 50 --T 60 --output_dir ./outputs/highway --df 0.99 --no_visualize
```

### 3. Running Module 1: Multi-Agent Simulator & Match Suite

> **Platform Compatibility Note:** The `rcssserver` and C++ proxy binaries for Module 1 require **macOS (Apple Silicon)** or **`x86_64` Linux** (`glibc >= 2.29`). Windows users should run Module 1 inside **WSL2 (Ubuntu 20.04+)**.

**Download Simulator Binaries & Generate gRPC Stubs (`adversarial-multiagent/simulator/`):**
```bash
# macOS (Apple Silicon)
cd adversarial-multiagent/simulator/scripts && bash ./download-binaries-macos.sh && cd ..

# Generate gRPC stubs & run health check
./generate.sh
python a3.py doctor
```
*(For `x86_64` Linux AppImage extraction instructions, see [`adversarial-multiagent/README.md`](adversarial-multiagent/README.md).)*

**Execute Matches, Tournaments & Replay Validation:**
```bash
# Single match vs championship HELIOS (FULL) or baseline STARTER
python a3.py match AGENT FULL --left ../agent/agent.py:Agent1 --right full
python a3.py match AGENT STARTER --left ../agent/agent.py:Agent1 --right starter

# Self-play mirror match
python a3.py match TEAM_L TEAM_R --left ../agent/agent.py:Agent1 --right ../agent/agent.py:Agent1

# Automated 10-match alternating benchmark + kinematic .rcg analyzer
python scripts/run_improv_10_vs_full.py
python scripts/analyze_10_vs_full.py

# Visual 2D replay viewer, official replay validation & decision telemetry
python a3.py watch
python a3.py validate logs/<replay_file>.rcg
python a3.py why -t AGENT --possession --passes
```
