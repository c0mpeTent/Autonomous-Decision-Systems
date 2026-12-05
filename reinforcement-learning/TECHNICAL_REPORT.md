# Technical Report — Stochastic MDP Planning & Reinforcement Learning

**Authors:** Om Meena, Om Bavishi

---

## Part A: Vectorized Stage-Wise MDP Planner (`TreasureHunt`)

### 1. Formal MDP Specification
The maritime navigation domain is formulated as an infinite-horizon discounted Markov Decision Process $\langle \mathcal{S}, \mathcal{A}, \mathcal{P}, \mathcal{R}, \gamma \rangle$:
- **State Space ($\mathcal{S}$):** Factored tuple $x = (S, P_1, P_2, \mathcal{T})$, where $S \in \mathcal{S}_{\text{sea}}$ is the ship's valid non-land coordinate ($|\mathcal{S}_{\text{sea}}| \le N^2$), $P_1 \in \text{Area}_1$ ($K_1$ cells) and $P_2 \in \text{Area}_2$ ($K_2$ cells) track two independent adversarial pirates in disjoint connected patrol zones (extracted via Depth-First Search), and $\mathcal{T} \in \{0, 1, 2, 3\}$ is a 2-bit bitmask over remaining uncollected treasures $\{T_1, T_2\}$.
- **Action Space ($\mathcal{A}$):** Discrete cardinal controls $\{\text{UP}, \text{DOWN}, \text{LEFT}, \text{RIGHT}\}$.
- **Wind-Slip Transition Kernel ($\mathcal{P}_{\text{ship}}$):** Intended action $a$ executes with probability $p_s$ and slips uniformly into each of the remaining three orthogonal directions with probability $\frac{1 - p_s}{3}$. Boundary or land collisions leave the ship in place.
- **Reward Structure ($\mathcal{R}$):** Step penalty $R_s < 0$ per transition, treasure collection bonus $+R_t$, terminal fort arrival $+R_f$, and terminal pirate collision penalty $R_p < 0$, discounted by $\gamma \in [0, 1)$.

### 2. Reverse-Topological Sub-MDP DAG Decomposition
Because collected treasures never respawn, transitions across the bitmask $\mathcal{T}$ form a strict **Directed Acyclic Graph (DAG)**:
$$\text{Mask } 3 \;(\{T_1, T_2\}) \longrightarrow \text{Mask } 1 \;(\{T_1\}) \;\lor\; \text{Mask } 2 \;(\{T_2\}) \longrightarrow \text{Mask } 0 \;(\emptyset)$$
Instead of solving a monolithic $4 \cdot |\mathcal{S}_{\text{sea}}| \cdot K_1 \cdot K_2$ system with cyclic cross-stage dependencies, we solve the four sub-MDPs in **reverse topological order** (`[0, 1, 2, 3]`):
1. **Stage 0 ($\mathcal{T} = \emptyset$):** Pure navigation to the fort while evading pirates. Converged to fixed-point $V^*_0$ and frozen.
2. **Stage 1 ($\mathcal{T} \in \{\{T_1\}, \{T_2\}\}$):** Transitions collecting the remaining treasure bootstrap directly against the exact, immutable expectation $\mathbb{E}[V^*_0]$ from Stage 0.
3. **Stage 2 ($\mathcal{T} = \{T_1, T_2\}$):** Bootstraps treasure pickups against the locked Stage 1 expectations.

This decomposition cuts working tensor memory by $4\times$ per sweep and eliminates inter-stage value oscillation.

### 3. Factored Pirate Independence & SIMD Tensor Contractions
Because Pirate 1 and Pirate 2 act independently ($P(P_1', P_2' \mid P_1, P_2) = M_1[P_1, P_1'] \cdot M_2[P_2, P_2']$), we precompute 1-step Markov transition matrices $M_1 \in \mathbb{R}^{K_1 \times K_1}$ and $M_2 \in \mathbb{R}^{K_2 \times K_2}$ incorporating region-boundary bounce rules. Across all valid ship cells simultaneously, expected future value is evaluated in a single C/BLAS tensor contraction:
$$\mathbb{E}_{P_1', P_2'}[V(S', P_1', P_2')] = M_1 V[S'] M_2^\top \quad \Longleftrightarrow \quad \texttt{np.einsum('ia,sab,jb->sij', M1, V\_curr, M2)}$$
Wind-slip action expectations are similarly contracted via `np.einsum('ae,esij->asij', ship_exec_probs, V_exec)`, reducing full-grid Bellman sweeps on $30 \times 30$ instances to `< 0.5 ms` per iteration.

### 4. Absorbing Boundary Masking & Dynamic Stage Deadlines
Fort and pirate-collision states are enforced as absorbing boundaries ($V(\text{terminal}) = 0$) via a precomputed boolean `non_terminal_mask`. Evaluating the $L_\infty$ Bellman residual $\Delta = \|V_{k+1} - V_k\|_\infty$ strictly over non-terminal states prevents artificial boundary reset residuals and converges to $\Delta < 10^{-5}$ in 30–45 iterations (`0.03 s` on $10 \times 10$, `0.24 s` on $30 \times 30$). Optimal actions $\pi^*(s) = \arg\max_a Q^*(s, a)$ are cached in compact `int8` lookup tables for $O(1)$ (`< 1 µs`) runtime execution.

---

## Part B: Autonomous Highway Controller (`HighwayEnv`)

### 1. Problem Formulation & Ego-Relative State Abstraction
The agent controls vehicle speed $s_t \in \{1, 2, 3, 4\}$ and lane $l_t \in \{1, 2, 3, 4\}$ across a 4-lane highway with stochastic traffic (`ACTION_SUCCESS_RATE = 0.8`) and unknown transition/reward functions.
- **Raw Tabular Space:** $4 \text{ speeds} \times 4 \text{ lanes} \times 5^4 \text{ lane distances} = 10{,}000$ states ($50{,}000$ state-action pairs).
- **14× State Space Compression:** Recognizing that collision avoidance and overtaking depend on local ego-centric geometry rather than absolute distant lanes, we project the 6D observation into `(speed, own_lane_dist, left_lane_dist, right_lane_dist)` with a sentinel road-edge boundary marker (`5`) when `lane == 0` or `lane == 3`. This compresses the state space from **10,000 to 720 states** (`3,600` Q-states), accelerating sample generalization by over an order of magnitude under short training budgets $T$.

### 2. Empirical Model Learning & Interleaved Dyna-Q Planning
While standard model-free TD(0) updates only a single $(s, a)$ pair per environment step:
$$\text{TD(0):}\quad Q(s, a) \leftarrow Q(s, a) + \alpha \left[ r + \gamma \max_{a'} Q(s', a') - Q(s, a) \right]$$
our controller maximizes sample efficiency within strict wall-clock budgets by maintaining exact empirical transition counts $N(s, a, s')$ and reward sums $R_{\text{sum}}(s, a)$ from online rollouts to estimate $\hat{T}(s' \mid s, a)$ and $\hat{R}(s, a)$:
1. **Online Bellman Backup:** Every environment step updates the empirical model and immediately backs up $Q(s, a) = \hat{R}(s, a) + \gamma \sum_{s'} \hat{T}(s' \mid s, a) V(s')$, eliminating manual learning-rate ($\alpha$) tuning noise.
2. **Cyclic Dyna Planning (`K = 30`):** After each real simulator transition, 30 previously visited Q-states are backed up in a zero-allocation cyclic ring sweep, followed by full Q-value iteration sweeps until convergence ($\Delta < 10^{-6}$) prior to the training deadline $T$.

### 3. Delayed Collision Credit Assignment & Horizon Bootstrapping
- **1-Step Delayed Crash Attribution:** `HighwayEnv.step()` checks pre-action overlap before moving vehicles, emitting the `-5.0` collision reward one step *after* the hazardous transition. The controller buffers `(pend_sa, pend_r)` and retroactively assigns `pend_r + gamma * r_crash` as a terminal transition (`s2 = -1`) to the exact action that caused the collision.
- **1,000-Step Horizon Truncation vs. Termination:** Episode termination at `steps == 1000` is a time-horizon truncation rather than a physical crash; the controller preserves value bootstrapping ($\gamma V(s_{\text{next}})$) instead of treating step 1,000 as zero-value terminal.
- **Time-Scaled Exploration & Cold-Start Safety Heuristic:** Uses exponential time-based exploration $\epsilon(t) = 0.02 + 0.98 \exp(-4t / T_{\text{interact}})$ that adapts automatically to any time budget $T$, paired with a kinematic rule-based fallback (`_heuristic`) for any unvisited state encountered during evaluation.
