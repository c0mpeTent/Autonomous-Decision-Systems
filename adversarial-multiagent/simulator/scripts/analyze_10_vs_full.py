#!/usr/bin/env python3
import json
import os
import re
import math

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_FILE = os.path.join(os.path.dirname(REPO_DIR), "agent", "benchmarks", "improv_vs_full_results.json")
LOGS_DIR = os.path.join(REPO_DIR, "logs")

with open(RESULTS_FILE) as f:
    matches = json.load(f)

show_re = re.compile(r"\(show\s+(\d+)\s+\(\(b\)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\)(.*)\)\s*$")
player_re = re.compile(r"\(\(([lr])\s+(\d+)\)\s+\d+\s+0x[0-9a-fA-F]+\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)")
pm_re = re.compile(r"\(playmode\s+(\d+)\s+([a-zA-Z0-9_]+)\)")

def parse_rcg(path):
    frames = {}
    playmodes = []
    with open(path, errors="ignore") as f:
        for line in f:
            pm = pm_re.search(line)
            if pm:
                playmodes.append((int(pm.group(1)), pm.group(2)))
            sm = show_re.search(line)
            if sm:
                cyc = int(sm.group(1))
                bx, by, bvx, bvy = map(float, sm.groups()[1:5])
                pstr = sm.group(6)
                players = {"l": {}, "r": {}}
                for pm2 in player_re.finditer(pstr):
                    side, unum = pm2.group(1), int(pm2.group(2))
                    px, py, pvx, pvy, body = map(float, pm2.groups()[2:7])
                    players[side][unum] = (px, py, pvx, pvy, body)
                frames[cyc] = {"b": (bx, by, bvx, bvy), "l": players["l"], "r": players["r"]}
    return frames, playmodes

print("=== DETAILED KINEMATIC ANALYSIS OF 10 MATCHES VS FULL ===")
conceded_details = []
scored_details = []
foul_counts = {"ours": 0, "full": 0}
corner_counts = {"ours": 0, "full": 0}
kick_in_counts = {"ours": 0, "full": 0}
offside_counts = {"ours": 0, "full": 0}
backpass_counts = {"ours": 0, "full": 0}

for m in matches:
    mnum = m["match_num"]
    rcg_path = os.path.join(LOGS_DIR, m["replay"])
    our_side = "l" if m["left_team"] == "FINAL_IMPROV" else "r"
    full_side = "r" if our_side == "l" else "l"
    sign = 1.0 if our_side == "l" else -1.0  # normalize so our goal is always at x = -52.5, their goal at x = +52.5

    frames, pms = parse_rcg(rcg_path)
    for cyc, mode in pms:
        if "foul_charge_" in mode or "free_kick_fault_" in mode or "indirect_free_kick_" in mode or "free_kick_" in mode:
            if mode.endswith("_" + our_side):
                foul_counts["full"] += 1
            elif mode.endswith("_" + full_side):
                foul_counts["ours"] += 1
        if mode.startswith("corner_kick_"):
            if mode.endswith("_" + our_side):
                corner_counts["ours"] += 1
            else:
                corner_counts["full"] += 1
        if mode.startswith("kick_in_"):
            if mode.endswith("_" + our_side):
                kick_in_counts["ours"] += 1
            else:
                kick_in_counts["full"] += 1
        if mode.startswith("offside_"):
            if mode.endswith("_" + our_side):
                offside_counts["ours"] += 1
            else:
                offside_counts["full"] += 1
        if mode.startswith("back_pass_"):
            if mode.endswith("_" + our_side):
                backpass_counts["ours"] += 1
            else:
                backpass_counts["full"] += 1

    for g in m["goals"]:
        gcyc = g["cycle"]
        is_conceded = (g["team"] == "FULL")
        # Find the shot cycle (last cycle before gcyc where ball velocity jumped toward goal or opponent was within 1.2m of ball)
        shot_cyc = gcyc - 1
        for c in range(gcyc - 1, max(1, gcyc - 35), -1):
            if c not in frames:
                continue
            bx, by, bvx, bvy = frames[c]["b"]
            shooter_side = full_side if is_conceded else our_side
            dists = [math.hypot(px - bx, py - by) for u, (px, py, _, _, _) in frames[c][shooter_side].items()]
            if dists and min(dists) <= 1.35:
                shot_cyc = c
                break
        if shot_cyc not in frames:
            continue
        f_shot = frames[shot_cyc]
        bx, by, bvx, bvy = f_shot["b"]
        nbx, nby = bx * sign, by * sign
        our_p = {u: (px * sign, py * sign, pvx * sign, pvy * sign) for u, (px, py, pvx, pvy, _) in f_shot[our_side].items()}
        full_p = {u: (px * sign, py * sign, pvx * sign, pvy * sign) for u, (px, py, pvx, pvy, _) in f_shot[full_side].items()}

        # Also check 15 and 30 cycles before shot
        c15 = max(1, shot_cyc - 15)
        while c15 not in frames and c15 < shot_cyc:
            c15 += 1
        c30 = max(1, shot_cyc - 30)
        while c30 not in frames and c30 < shot_cyc:
            c30 += 1
        b15 = (frames[c15]["b"][0] * sign, frames[c15]["b"][1] * sign) if c15 in frames else (nbx, nby)
        b30 = (frames[c30]["b"][0] * sign, frames[c30]["b"][1] * sign) if c30 in frames else (nbx, nby)

        # Check who had ball in [shot_cyc - 40, shot_cyc - 5]
        we_had_ball = False
        we_had_x = None
        for c in range(max(1, shot_cyc - 45), shot_cyc - 2):
            if c not in frames:
                continue
            cbx, cby, _, _ = frames[c]["b"]
            our_d = min((math.hypot(px - cbx, py - cby) for u, (px, py, _, _, _) in frames[c][our_side].items() if u != 1), default=99)
            full_d = min((math.hypot(px - cbx, py - cby) for u, (px, py, _, _, _) in frames[c][full_side].items()), default=99)
            if our_d <= 1.15 and full_d > 1.3:
                we_had_ball = True
                we_had_x = cbx * sign

        if is_conceded:
            dgoal = math.hypot(-52.5 - nbx, nby)
            outfield_ours = [pos for u, pos in our_p.items() if u != 1]
            min_def_d = min((math.hypot(pos[0] - nbx, pos[1] - nby) for pos in outfield_ours), default=99)
            n_goalside = sum(1 for pos in outfield_ours if pos[0] < nbx - 0.5)
            gk_pos = our_p.get(1, (-52.5, 0, 0, 0))
            conceded_details.append({
                "match": mnum, "goal_cyc": gcyc, "shot_cyc": shot_cyc,
                "shot_pos": (round(nbx, 1), round(nby, 1)),
                "dgoal": round(dgoal, 1),
                "min_def_d": round(min_def_d, 2),
                "n_goalside": n_goalside,
                "gk_pos": (round(gk_pos[0], 1), round(gk_pos[1], 1)),
                "b15": (round(b15[0], 1), round(b15[1], 1)),
                "b30": (round(b30[0], 1), round(b30[1], 1)),
                "turnover_45c": we_had_ball,
                "turnover_x": round(we_had_x, 1) if we_had_x is not None else None,
                "kickoff_blitz": gcyc <= 135
            })
        else:
            dgoal = math.hypot(52.5 - nbx, nby)
            scored_details.append({
                "match": mnum, "goal_cyc": gcyc, "shot_cyc": shot_cyc,
                "shot_pos": (round(nbx, 1), round(nby, 1)),
                "dgoal": round(dgoal, 1),
                "b15": (round(b15[0], 1), round(b15[1], 1))
            })

print(f"\nSet Pieces / Playmodes across 10 matches:")
print(f"  Free kicks / Fouls committed by us: {foul_counts['ours']} | by FULL: {foul_counts['full']}")
print(f"  Corners for us: {corner_counts['ours']} | for FULL: {corner_counts['full']}")
print(f"  Kick-ins for us: {kick_in_counts['ours']} | for FULL: {kick_in_counts['full']}")
print(f"  Offsides by us: {offside_counts['ours']} | by FULL: {offside_counts['full']}")
print(f"  Backpass faults by us: {backpass_counts['ours']} | by FULL: {backpass_counts['full']}")

print(f"\n--- ALL {len(conceded_details)} CONCEDED GOALS ---")
for d in conceded_details:
    print(d)

print(f"\n--- ALL {len(scored_details)} SCORED GOALS ---")
for d in scored_details:
    print(d)
