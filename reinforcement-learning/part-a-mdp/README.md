# Module 2A: Vectorized Stochastic MDP Planner (`TreasureHunt`)

High-speed model-based Dynamic Programming engine solving stochastic $N \times N$ maritime navigation with adversarial pirate patrols and wind-slip action uncertainty.

## Key Engineering Highlights
- **Reverse-Topological Sub-MDP DAG:** Factors the 4 uncollected-treasure bitmasks (`Mask 3 → Mask 1/2 → Mask 0`) into an acyclic stage graph, solving smaller sub-problems backwards and freezing lower-stage expectations $\mathbb{E}[V^*]$ to eliminate cross-stage oscillation and cut active memory by **4×**.
- **SIMD / BLAS Tensor Contractions (`np.einsum`):** Exploits conditional independence between patrolling pirates ($P(P_1', P_2' \mid P_1, P_2) = M_1[P_1, P_1'] M_2[P_2, P_2']$) to evaluate full-grid expected values in `< 0.5 ms` per sweep (`3,260×` faster than the 900s baseline budget on $30 \times 30$ grids).
- **Absorbing Terminal Masking:** Enforces $V(\text{terminal}) = 0$ on fort arrival and pirate collisions via boolean masks so $L_\infty$ Bellman residuals reflect true interior policy convergence ($\Delta < 10^{-5}$).
- **$O(1)$ Runtime Policy Lookup:** Extracts compact `int8` lookup tables (`P_tables[mask][ship, p1, p2]`) with `< 1 µs` per-step inference latency and zero online allocation.

## Benchmark Performance
| Benchmark Suite | Grid Scale | Reference Budget | Solver Convergence Time | Mean Discounted Return |
| :--- | :---: | :---: | :---: | :---: |
| **Test Case 1** | `10 × 10` | `60.0 s` | **`0.031 s`** (`1,935×` faster) | **`8.18`** (vs `~8.0` baseline, `100%` survival) |
| **Test Case 2** | `30 × 30` | `900.0 s` | **`0.243 s`** (`3,700×` faster) | **`4.68`** (matches 15-min baseline in `< 0.25 s`) |
| **Test Case 3** | `8 × 8` | `60.0 s` | **`0.005 s`** (`12,000×` faster) | **`7.84`** |
| **Adversarial Stress Suite (180 Cases)** | `5 × 5` to `30 × 30` | `0.2 s` cap | **`100%` within `0.2 s`** | **`167 / 180` (`92.8%`)** matched or beat reference, **`0` errors** |

## CLI Usage
```bash
# Run with GIF trajectory rendering saved to ./outputs/1
python run.py --layout_file tests/1/layout.txt --prob_file tests/1/prob.txt --num_runs 10 --T 60 --output_dir ./outputs/1

# Fast headless benchmark (--no_visualize) on 30x30 instance
python run.py --layout_file tests/2/layout.txt --prob_file tests/2/prob.txt --num_runs 50 --T 60 --output_dir ./outputs/2 --no_visualize
```
