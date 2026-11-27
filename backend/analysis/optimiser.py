"""
Phase 6: MILP squad optimiser.
Selects the best 15-man squad and starting XI given xP predictions,
budget, formation, and transfer constraints.

Uses scipy.optimize.milp (no external solver needed).

Usage:
    cd backend
    venv/Scripts/python -m analysis.optimiser
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from sqlalchemy.orm import Session

from app.db import engine
from app.models import Player, Team

BUDGET = 1000  # tenths of a million
SQUAD_SIZE = 15
STARTING_XI = 11
MAX_PER_TEAM = 3

POSITION_CONSTRAINTS = {
    1: (2, 2, 1, 1),     # GK
    2: (5, 5, 3, 5),     # DEF
    3: (5, 5, 2, 5),     # MID
    4: (3, 3, 1, 3),     # FWD
}


def optimise_squad(
    player_xps: dict[int, float],
    db: Session,
    budget: int = BUDGET,
) -> dict:
    """
    Select optimal 15-man squad + starting XI maximising total xP.

    Variables layout: [squad_0..squad_N-1, start_0..start_N-1]
    All binary. 2N variables total.
    """
    players_db = {p.id: p for p in db.query(Player).all()}
    pids = sorted([
        pid for pid in player_xps
        if pid in players_db and players_db[pid].status not in ("u", "s")
    ])
    n = len(pids)
    pid_idx = {pid: i for i, pid in enumerate(pids)}

    # Objective: maximise sum of start_i * xp_i
    # scipy minimises, so negate
    c = np.zeros(2 * n)
    for pid in pids:
        i = pid_idx[pid]
        c[n + i] = -player_xps[pid]  # start variables

    # All variables are binary
    integrality = np.ones(2 * n)
    bounds = Bounds(lb=np.zeros(2 * n), ub=np.ones(2 * n))

    constraints = []

    # 1. Squad size = 15
    A_squad = np.zeros(2 * n)
    A_squad[:n] = 1
    constraints.append(LinearConstraint(A_squad, SQUAD_SIZE, SQUAD_SIZE))

    # 2. Starting XI = 11
    A_start = np.zeros(2 * n)
    A_start[n:] = 1
    constraints.append(LinearConstraint(A_start, STARTING_XI, STARTING_XI))

    # 3. start_i <= squad_i (can only start if in squad)
    for i in range(n):
        A = np.zeros(2 * n)
        A[n + i] = 1   # start_i
        A[i] = -1       # -squad_i
        constraints.append(LinearConstraint(A, -np.inf, 0))

    # 4. Budget
    A_budget = np.zeros(2 * n)
    for pid in pids:
        A_budget[pid_idx[pid]] = players_db[pid].now_cost
    constraints.append(LinearConstraint(A_budget, -np.inf, budget))

    # 5. Position constraints (squad and starting)
    for etype, (sq_min, sq_max, pl_min, pl_max) in POSITION_CONSTRAINTS.items():
        pos_indices = [pid_idx[pid] for pid in pids if players_db[pid].element_type == etype]

        A_sq = np.zeros(2 * n)
        for i in pos_indices:
            A_sq[i] = 1
        constraints.append(LinearConstraint(A_sq, sq_min, sq_max))

        A_pl = np.zeros(2 * n)
        for i in pos_indices:
            A_pl[n + i] = 1
        constraints.append(LinearConstraint(A_pl, pl_min, pl_max))

    # 6. Max 3 per team
    team_ids = set(players_db[pid].team for pid in pids)
    for tid in team_ids:
        A_team = np.zeros(2 * n)
        for pid in pids:
            if players_db[pid].team == tid:
                A_team[pid_idx[pid]] = 1
        constraints.append(LinearConstraint(A_team, -np.inf, MAX_PER_TEAM))

    result = milp(c, integrality=integrality, bounds=bounds, constraints=constraints)

    if not result.success:
        return {"status": f"Failed: {result.message}", "squad": [], "starting": []}

    x = result.x
    teams_map = {t.id: t.short_name for t in db.query(Team).all()}
    pos_names = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}

    selected_squad = []
    for pid in pids:
        i = pid_idx[pid]
        if x[i] > 0.5:
            p = players_db[pid]
            selected_squad.append({
                "player_id": pid,
                "web_name": p.web_name,
                "position": pos_names[p.element_type],
                "element_type": p.element_type,
                "team": teams_map.get(p.team, str(p.team)),
                "cost": p.now_cost,
                "xp": round(player_xps[pid], 2),
                "starting": bool(x[n + i] > 0.5),
            })

    selected_squad.sort(key=lambda p: (p["element_type"], -p["xp"]))

    total_cost = sum(p["cost"] for p in selected_squad)
    starting_xp = sum(p["xp"] for p in selected_squad if p["starting"])
    bench_xp = sum(p["xp"] for p in selected_squad if not p["starting"])

    return {
        "status": "Optimal",
        "squad": selected_squad,
        "total_cost": total_cost,
        "budget_remaining": budget - total_cost,
        "starting_xp": round(starting_xp, 2),
        "bench_xp": round(bench_xp, 2),
    }


def print_squad(result: dict) -> None:
    if result["status"] != "Optimal":
        print(f"Optimisation failed: {result['status']}")
        return

    print(f"\n{'='*65}")
    print(f"OPTIMAL SQUAD")
    print(f"{'='*65}")
    print(f"Budget: {result['total_cost']/10:.1f}m / {BUDGET/10:.1f}m ({result['budget_remaining']/10:.1f}m remaining)")
    print(f"Starting XI xP: {result['starting_xp']}")
    print(f"Bench xP: {result['bench_xp']}")

    print(f"\n{'':>3} {'Player':<18} {'Pos':<4} {'Team':<5} {'Cost':>5} {'xP':>6} {'Role'}")
    print("-" * 55)
    for i, p in enumerate(result["squad"], 1):
        role = "START" if p["starting"] else "bench"
        print(f"{i:>3} {p['web_name']:<18} {p['position']:<4} {p['team']:<5} {p['cost']/10:>5.1f} {p['xp']:>6.2f} {role}")

    starters = [p for p in result["squad"] if p["starting"]]
    formation = f"{sum(1 for p in starters if p['element_type']==2)}-{sum(1 for p in starters if p['element_type']==3)}-{sum(1 for p in starters if p['element_type']==4)}"
    print(f"\nFormation: {formation}")
    print()


if __name__ == "__main__":
    db = Session(bind=engine)

    print("Generating xP predictions...")
    from analysis.component_models import build_feature_rows
    from analysis.scoring_rules import compute_expected_points

    rows = build_feature_rows(db)
    max_gw = max(r["event"] for r in rows)
    latest = [r for r in rows if r["event"] == max_gw]

    players = {p.id: p for p in db.query(Player).all()}
    player_xps = {}

    for r in latest:
        p = players.get(r["player_id"])
        if not p:
            continue

        xp = compute_expected_points(
            element_type=r["element_type"],
            expected_minutes=r["avg_minutes"],
            expected_goals=r["xg_per90"] * r["avg_minutes"] / 90,
            expected_assists=r["xa_per90"] * r["avg_minutes"] / 90,
            expected_cs_prob=r["cs_rate"],
            expected_goals_conceded=r["gc_per90"] * r["avg_minutes"] / 90,
            expected_saves=r["saves_per90"] * r["avg_minutes"] / 90,
            expected_bonus=r["bonus_per_app"],
            expected_yellow=r["yc_per_app"],
            expected_red=r["rc_per_app"],
            expected_own_goals=r["og_per_app"],
            expected_pen_save=r["pen_save_per_app"],
            expected_pen_miss=r["pen_miss_per_app"],
            expected_defcon_prob=r["defcon_rate"],
        )
        player_xps[r["player_id"]] = xp["total_xp"]

    print(f"Players with xP: {len(player_xps)}")

    result = optimise_squad(player_xps, db)
    print_squad(result)

    db.close()
