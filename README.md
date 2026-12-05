# Autonomous Decision Systems

A unified benchmark and engineering suite comparing **real-time adversarial heuristic search**, **model-based dynamic programming**, and **model-free reinforcement learning** across continuous, stochastic, and discrete environments.

* **Core Theme — Bounded-Rationality Engineering:** Solving exponential multi-agent and sequential state-action spaces while guaranteeing strict sub-second decision latency, numerical stability, and hard CPU-budget compliance.
* **Tech Stack:** Python 3.10+ / 3.11, NumPy, SciPy, gRPC, POSIX-compliant standard library (zero heavyweight deep-learning framework dependencies).

---

## Directory Map

```text
autonomous-decision-systems/
├── README.md
├── requirements.txt
├── .gitignore
│
├── adversarial-multiagent/                    # Module 1: Real-Time Adversarial Multi-Agent Engine
│   ├── README.md                              # Deep-dive architecture & testing guide
│   ├── agent/
│   │   ├── agent.py                           # Standalone Agent1 coordinator (Expectimax + Role Assignment)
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
    ├── part-a-mdp/                            # Stochastic MDP Engine (Value & Policy Iteration)
    └── part-b-qlearning/                      # Model-Free Tabular Q-Learning Highway Controller
```

---

## Module 1: Real-Time Adversarial Multi-Agent Coordination Engine

**Location:** [`adversarial-multiagent/`](adversarial-multiagent/)

A decentralized 5v5 autonomous soccer coordination engine operating on a continuous 2D physics plane (`rcssserver 19.0`), pitting 4 autonomous outfield agents and 1 goalkeeper against championship-grade adversarial opponents (`HELIOS / FULL`).

### 1. Decoupled Role-Based Architecture
- **Asymmetric Action Handlers:** Splits each agent's decision pipeline into two specialized modes:
  - `on_ball`: Tactical playmaker running forward trajectory simulation and stochastic lookahead search.
  - `off_ball`: Decentralized defensive marking, shot-lane disruption, loose-ball interception, and dynamic attacking support.
- **Independent Process Execution:** Each player runs in its own isolated OS process with zero inter-process communication (IPC) bottlenecks or shared-memory locks. Coordination emerges deterministically because all teammates share identical slot scoring, tie-breaking by uniform number, and a `2.5m` role-hysteresis bias (`ROLE_BIAS`).

### 2. Continuous-to-Discrete Spatial Discretization & Kinematics
- **Continuous Physics & Precomputed Reachability:** Models ball decay ($\gamma_b = 0.94$), player inertia ($\gamma_p = 0.40$), velocity-dependent turn penalties, and stamina effort via precomputed 130-cycle geometric series tables (`PIN`, `BIN`, `DASH`), enabling $O(1)$ per-cycle reachability checks (`_can_reach`, `_opp_can_reach`).
- **Radial Sampling (`Tools.points_around`):** Generates off-ball support candidates by sampling $n = 8$ points at radius $r = 4.0\text{m}$ around dynamic formation anchors (`pivot`, `width`, `pocket`, `runner`, `rest`), scoring each candidate by immediate 1-step pass expected utility.
- **Branching Factor Control:** Bounds root search branching to `K_ROOT = 10` high-potential macro-actions (shots, direct/lead/cutback/escape passes, self-passes, multi-angle dribbles, holds, and clearances), balancing spatial granularity against exponential search blowup.
- **Anchor Positioning (`home_position` & Dynamic Anchors):** Maintains compact defensive structure and rest-defense (`rest` sweeper tracking counter-attacking strikers goal-side) when players are not directly pressing or intercepting.

### 3. Real-Time Resource Budgeting & Deadlines
- **Dual Time-Budget Constraints:**
  - **Per-decision wall-clock cap:** `< 1.0 s` hard safety limit (`60 ms` nominal `on_ball` cap, `4 ms` nominal `off_ball` cap) with zero blocking C-level calls or unbounded loops.
  - **Aggregate CPU budget:** `75.0 s` maximum across an entire `1,500+` cycle match.
- **Budget-Aware Search Pruning:** Dynamically scales per-cycle deadlines from remaining match budget (`_time_cap_ms`), falling back to fast shallow evaluation (`cheap` mode when remaining budget drops below `6.0 s`). Consistently completes full matches using **~1% of the 75.0 s CPU budget** with zero timeouts.
- **Iterative-Deepening Expectimax with Star1 Pruning:** Models every kick/dribble as a stochastic chance node $U(a) = p(a)\cdot V_{\text{ours}} + (1 - p(a))\cdot V_{\text{turnover}}$ using logistic cycle-margin survival probabilities $p(a) \in [0, 1]$. Iteratively deepens up to `MAX_DEPTH = 4` while pruning provably dominated branches via Star1 bounds.

### 4. Game-Theoretic Rules, Domain Heuristics & Adversarial Validation
- **Domain Heuristics (`FootballHeuristics`):** Evaluates states using **Expected Threat ($xT$)** via visible goal-mouth angle (`atan2`), passing-lane corridor clearance, rest-defense & box-rebound bonuses, **7-ray goal-mouth occlusion (`blocked_goal_fraction`)**, and online opponent pass-reception frequency tracking (`opp_recv`).
- **Rule-Engine Compliance:** Enforces offside-line filtering (`offside_line_x`), back-pass guards against illegal goalkeeper catches in the penalty box, and angle/zone-aware tackle gating (`tackle_probability >= 0.75`).
- **Validation Pipeline:** Verified through automated 10-match alternating-side benchmarks and best-of-3 knockout tournament evaluation tracking goal differential, possession, disciplinary metrics, and server replay validation (`a3.py validate`).

---

## Module 2: Stochastic MDP Planning & Tabular Reinforcement Learning

**Location:** [`reinforcement-learning/`](reinforcement-learning/)

### 1. Stochastic Markov Decision Process (MDP) Planner ([`part-a-mdp/`](reinforcement-learning/part-a-mdp/))
- **Mathematical Formalism:** Formulates navigation under adversarial uncertainty as an infinite-horizon discounted MDP $\langle S, A, P, R, \gamma \rangle$ with $\gamma = 0.99$.
- **State Space Complexity:** Scales up to a $30 \times 30$ grid where state $x = (S, P_1, P_2, T)$ tracks the agent's ship $S$, two independent stochastic adversarial pirates $(P_1, P_2)$ patrolling bounded regions, and uncollected treasure subsets $T \subseteq \{T_1, T_2\}$.
- **Stochastic Action Execution:** Models wind uncertainty where the intended movement succeeds with probability $p_s$, and slips into any of the remaining three orthogonal directions with probability $\frac{1 - p_s}{3}$.
- **Algorithms & Convergence Optimizations:** Implements both **Value Iteration** and **Policy Iteration** under fixed training time bounds ($T$), leveraging compact hash-based discrete coordinate indexing and prioritized/vectorized Bellman updates to converge on $N = 30$ instances within a 15-minute budget.

### 2. Model-Free Tabular Q-Learning Highway Controller ([`part-b-qlearning/`](reinforcement-learning/part-b-qlearning/))
- **Unknown Environment Dynamics:** Learns an optimal high-speed lane-changing policy with zero a priori knowledge of transition dynamics $P(s' \mid s, a)$ or reward function $R$.
- **Compact Discrete State Representation:** Encodes observations into a 6-dimensional discrete vector $x_t = (s_t, l_t, d_t^1, d_t^2, d_t^3, d_t^4)$ representing ego-vehicle speed $s_t \in \{1,2,3,4\}$, current lane $l_t \in \{1,2,3,4\}$, and discretized front obstacle distance across all 4 lanes $d_t^i \in \{0,1,2,3,4\}$.
- **Temporal-Difference Learning:**
  $$Q(s, a) \leftarrow Q(s, a) + \alpha \left[ r + \gamma \max_{a'} Q(s', a') - Q(s, a) \right]$$
- **Reward Shaping & Exploration Schedule:** Balances progression rewards ($0.03 \cdot s_{t+1}$) against severe collision penalties ($-5.0$) using an adaptive $\epsilon$-greedy and decaying learning-rate ($\alpha$) schedule that transitions smoothly from early state-action exploration to stable high-speed policy convergence.

---

## Benchmarks & Results

### Module 1: Adversarial Multi-Agent Engine (vs `HELIOS / FULL` Benchmark)
| Evaluation Suite | Non-Loss Rate | Ball Possession | CPU Budget Used | Validation |
| :--- | :---: | :---: | :---: | :---: |
| **Baseline 10-Match vs `FULL`** | **50.0%** (`1W – 4D – 5L`, `6 GF`, `2–1` win in M7, `0–0` clean sheet in M3) | `16.3%` vs `17.8%` | `~1%` of `75,000 ms` | `10/10 VALID` |
| **Self-Play (10 Matches)** | `60%` decisive (`4W – 4D – 2L`), `19` total goals | Balanced (`4–2–4`) | `~1%` of `75,000 ms` | `10/10 VALID` |
| **Latest 10-Match vs `FULL`** | Out-possessed `FULL` in **7 / 10 matches** (`1–1` draw, `2–3` close loss) | **`19.52%` vs `16.45%`** (`+3.07%` edge) | `~1%` of `75,000 ms` | `10/10 VALID`, `0` offsides |

See [`adversarial-multiagent/agent/benchmarks/EVALUATION_REPORT.md`](adversarial-multiagent/agent/benchmarks/EVALUATION_REPORT.md) for full match-by-match logs and [`adversarial-multiagent/README.md`](adversarial-multiagent/README.md) for kinematic `.rcg` analysis details.

---

## Reproducibility & Setup

### 1. Environment Setup (Conda)
```bash
git clone https://github.com/c0mpeTent/Autonomous-Decision-Systems.git
cd Autonomous-Decision-Systems

conda create -n ads-env python=3.11 -y
conda activate ads-env
pip install -r requirements.txt
```
*(Python `3.10+` is supported for Module 2; `Python >= 3.11` is required by the Module 1 `py2d` simulator harness.)*

### 2. Module 1: Simulator Binaries & Match Execution

> **Platform Compatibility Note:** The `rcssserver` and C++ proxy binaries for Module 1 are **not supported natively on Windows** — they require **macOS (Apple Silicon)** or **`x86_64` Linux** (`glibc >= 2.29`). Windows users should run Module 1 inside **WSL2 (Ubuntu 20.04+)** using the Linux setup below. *(Module 2 is pure Python/NumPy and runs natively on Windows, macOS, and Linux.)*

**On macOS (Apple Silicon):**
```bash
cd adversarial-multiagent/simulator/scripts
bash ./download-binaries-macos.sh
cd ..
```

**On Linux (`x86_64`, `glibc >= 2.29`):**
```bash
cd adversarial-multiagent/simulator/scripts
./download-rcssserver.sh
./download-proxy.sh
cd rcssserver && ./rcssserver --appimage-extract && cd ..
cd proxy
for b in sample_player sample_coach sample_trainer; do
    mkdir -p extract_$b && cd extract_$b
    ../$b --appimage-extract >/dev/null
    cd ..
    mv $b $b.AppImage
    ln -s extract_$b/squashfs-root/AppRun $b
done
cd ../..
```

**Generate gRPC Stubs & Verify Setup (`adversarial-multiagent/simulator/`):**
```bash
./generate.sh
python -c "import service_pb2_grpc; print('ok')"
python a3.py doctor
```

**Run Matches & Benchmarks:**
```bash
# Single match vs HELIOS (FULL)
python a3.py match AGENT FULL --left ../agent/agent.py:Agent1 --right full

# Single match vs baseline STARTER agent
python a3.py match AGENT STARTER --left ../agent/agent.py:Agent1 --right starter

# Self-play mirror match
python a3.py match TEAM_L TEAM_R --left ../agent/agent.py:Agent1 --right ../agent/agent.py:Agent1

# Automated 10-match alternating benchmark vs FULL + kinematic .rcg analyzer
python scripts/run_improv_10_vs_full.py
python scripts/analyze_10_vs_full.py
```

**Inspect, Validate & Visualize Replays:**
```bash
# Launch visual 2D viewer on the most recent match (or pass logs/<replay>.rcg)
python a3.py watch

# Validate match legality & official scoreline
python a3.py validate logs/<replay_file>.rcg

# Inspect decision distribution, pass breakdown, and ball possession
python a3.py why -t AGENT --possession --passes
```
