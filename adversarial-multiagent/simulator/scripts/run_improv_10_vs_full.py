#!/usr/bin/env python3
import subprocess
import sys
import os
import re
import glob
import json
import time
import shutil

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PYTHON_BIN = sys.executable
ROOT_DIR = os.path.dirname(REPO_DIR)
AGENT_DIR = os.path.join(ROOT_DIR, "agent")
LOGS_DIR = os.path.join(AGENT_DIR, "benchmarks", "logs")
os.makedirs(LOGS_DIR, exist_ok=True)

AGENT_SPEC = "../agent/agent.py:Agent1"
FULL_SPEC = "full"

def run_match(match_num, total_matches, left_team, left_spec, right_team, right_spec, port=6000):
    print(f"\n========================================================")
    print(f"[IMPROV_VS_FULL] Match {match_num}/{total_matches}: {left_team} (L) vs {right_team} (R) on port {port}")
    print(f"========================================================")
    sys.stdout.flush()

    cmd = [
        PYTHON_BIN, "a3.py", "match",
        left_team, right_team,
        "--left", left_spec,
        "--right", right_spec,
        "-p", str(port),
        "--no-sandbox"
    ]
    
    t0 = time.time()
    res = subprocess.run(cmd, cwd=REPO_DIR, capture_output=True, text=True)
    duration = time.time() - t0
    out = res.stdout + res.stderr
    print(out)
    sys.stdout.flush()

    replay_m = re.search(r"replay\s*:\s*([a-zA-Z0-9_.-]+\.rcg)", out)
    replay_file = replay_m.group(1) if replay_m else None
    
    result_m = re.search(r"result\s*:\s*([a-zA-Z0-9_-]+)\s+(\d+)-(\d+)\s+([a-zA-Z0-9_-]+)", out)
    if result_m:
        t1, s1, s2, t2 = result_m.groups()
        score_str = f"{t1} {s1}-{s2} {t2}"
    else:
        score_str = "Unknown"

    match_stamp = replay_file.replace(".rcg", "") if replay_file else None

    val_res = {"valid": False, "official_score": score_str, "cycles": 0}
    l_actual_team, r_actual_team = left_team, right_team
    l_goals, r_goals = 0, 0
    goals = []

    if replay_file:
        rcg_path = os.path.join(REPO_DIR, "logs", replay_file)
        if os.path.exists(rcg_path):
            dest_rcg = os.path.join(LOGS_DIR, f"M{match_num}_{replay_file}")
            shutil.copy2(rcg_path, dest_rcg)
            
            val_cmd = [PYTHON_BIN, "a3.py", "validate", rcg_path]
            v_p = subprocess.run(val_cmd, cwd=REPO_DIR, capture_output=True, text=True)
            v_out = v_p.stdout + v_p.stderr
            val_res["valid"] = "VALID" in v_out
            vm = re.search(r"([a-zA-Z0-9_-]+)\s+(\d+)-(\d+)\s+([a-zA-Z0-9_-]+)\s+(\d+)\s+cycles", v_out)
            if vm:
                val_res["official_score"] = f"{vm.group(1)} {vm.group(2)}-{vm.group(3)} {vm.group(4)}"
                val_res["cycles"] = int(vm.group(5))

            with open(rcg_path, "r", errors="ignore") as f:
                for line in f:
                    if "(team 1 " in line:
                        tm = re.search(r"\(team 1 ([^\s\)]+) ([^\s\)]+)", line)
                        if tm:
                            l_actual_team, r_actual_team = tm.group(1), tm.group(2)
                    gm = re.search(r"\(playmode\s+(\d+)\s+goal_([lr])\)", line)
                    if gm:
                        cycle = int(gm.group(1))
                        side = gm.group(2)
                        scorer = l_actual_team if side == "l" else r_actual_team
                        goals.append({"cycle": cycle, "side": side, "team": scorer})
                        if side == "l":
                            l_goals += 1
                        else:
                            r_goals += 1

    poss_data = {"left_ball": 0.0, "right_ball": 0.0, "loose": 0.0}
    if match_stamp:
        poss_cmd = [PYTHON_BIN, "a3.py", "why", "--possession", "--match", match_stamp]
        p_res = subprocess.run(poss_cmd, cwd=REPO_DIR, capture_output=True, text=True)
        p_out = p_res.stdout + p_res.stderr
        pm = re.search(r"on the ball\s+([\d.]+)%\s+opponent on the ball\s+([\d.]+)%\s+loose\s+([\d.]+)%", p_out)
        if pm:
            poss_data = {
                "left_ball": float(pm.group(1)),
                "right_ball": float(pm.group(2)),
                "loose": float(pm.group(3))
            }

    out_file = os.path.join(LOGS_DIR, f"M{match_num}.stdout")
    with open(out_file, "w") as f:
        f.write(out)

    time.sleep(2)
    return {
        "match_num": match_num,
        "left_team": l_actual_team,
        "right_team": r_actual_team,
        "l_goals": l_goals,
        "r_goals": r_goals,
        "score_str": f"{l_actual_team} {l_goals}-{r_goals} {r_actual_team}",
        "goals": goals,
        "possession": poss_data,
        "validation": val_res,
        "duration_sec": round(duration, 1),
        "replay": replay_file
    }

def main():
    print("=== STARTING 10-MATCH EVALUATION: IMPROVED FINAL_SUBMISSION vs FULL ===")
    port = 6000
    json_path = os.path.join(AGENT_DIR, "benchmarks", "improv_vs_full_results.json")
    results = []

    for m in range(1, 11):
        if m % 2 == 1:
            r = run_match(m, 10, "FINAL_IMPROV", AGENT_SPEC, "FULL", FULL_SPEC, port=port)
        else:
            r = run_match(m, 10, "FULL", FULL_SPEC, "FINAL_IMPROV", AGENT_SPEC, port=port)
        results.append(r)
        with open(json_path, "w") as f:
            json.dump(results, f, indent=2)

    print("\n=== ALL 10 MATCHES COMPLETED SUCCESSFULLY ===")

if __name__ == "__main__":
    main()
