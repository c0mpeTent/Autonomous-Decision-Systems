# Module 1: Real-Time Adversarial Multi-Agent Coordination Engine

This module implements a decentralized 5v5 autonomous soccer coordination engine (`Agent1`) for continuous 2D physics simulation (`rcssserver 19.0` + gRPC proxy).

## Directory Contents
- [`agent/agent.py`](agent/agent.py): Standalone `Agent1` implementation (kinematics engine, `FootballHeuristics`, Star1 Expectimax search, and decentralized role assignment).
- [`agent/TECHNICAL_REPORT.md`](agent/TECHNICAL_REPORT.md): Detailed design specification of the reachability model, candidate generation, Expectimax pruning, and off-ball coordination.
- [`agent/benchmarks/`](agent/benchmarks/): Match reports and JSON telemetry from 10-match and 20-match evaluation suites against `FULL` (`HELIOS`) and self-play.
- [`simulator/`](simulator/): Simulation runner (`a3.py`), gRPC bridge, server configs, and automated benchmark/kinematic analysis scripts.

## Quick Start & Testing

> **Platform Note:** Native **Windows** is not supported by the `rcssserver` and proxy binaries. Run on **macOS (Apple Silicon)**, **`x86_64` Linux** (`glibc >= 2.29`), or **WSL2 (Ubuntu 20.04+)** on Windows using the Linux instructions.

1. **Install dependencies & download binaries** (from `adversarial-multiagent/simulator/`):
   ```bash
   pip install -r requirements.txt
   cd scripts && ./download-binaries-macos.sh && cd ..   # macOS Apple Silicon
   ./generate.sh
   python a3.py doctor
   ```
   *(On `x86_64` Linux, run `./download-rcssserver.sh` and `./download-proxy.sh` in `scripts/` and extract the AppImages as described in `simulator/README.md`.)*

2. **Run a match against `FULL` (`HELIOS`) or `STARTER`:**
   ```bash
   python a3.py match AGENT FULL --left ../agent/agent.py:Agent1 --right full
   python a3.py match AGENT STARTER --left ../agent/agent.py:Agent1 --right starter
   ```

3. **Run the 10-match alternating benchmark & kinematic analyzer:**
   ```bash
   python scripts/run_improv_10_vs_full.py
   python scripts/analyze_10_vs_full.py
   ```

4. **Inspect & visualize replays:**
   ```bash
   python a3.py watch
   python a3.py validate logs/<replay_file>.rcg
   python a3.py why -t AGENT --possession
   ```
