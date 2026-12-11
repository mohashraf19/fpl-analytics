"""
Phase 6: MILP squad + transfer optimiser with multi-GW horizon.

The core idea: a squad decision isn't about the next GW alone — you're stuck
with these players for the planning horizon. The optimiser maximises total
expected points across the horizon, discounted by uncertainty in later GWs.

Three modes:
  1. `optimise_squad` — single-GW optimal squad (backward-compat)
  2. `optimise_squad_horizon` — MILP over N GWs (wildcard / free hit)
  3. `optimise_transfers` — from current squad, best 1-N swaps over horizon

Uses scipy.optimize.milp (no external solver needed).
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from sqlalchemy.orm import Session

from app.db import engine
from app.models import Player, Team

BUDGET = 1000  # tenths of a million (£100m)
SQUAD_SIZE = 15
STARTING_XI = 11
MAX_PER_TEAM = 3
HIT_COST = 4  # points deducted per extra transfer

# How many GWs ahead to plan for each mode
TRANSFER_HORIZON = 5
WILDCARD_HORIZON = 8  # WC reshapes squad long-term
FREE_HIT_HORIZON = 1  # FH only matters for one week

# Discount: later GWs are less certain (players get injured, form changes,
# fixtures get rearranged). Each GW's weight = decay^(gw_offset).
# 0.92 means GW+5 is worth ~66% of GW+1.
HORIZON_DECAY = 0.92

POSITION_CONSTRAINTS = {
    # (squad_min, squad_max, start_min, start_max)
    1: (2, 2, 1, 1),     # GK
    2: (5, 5, 3, 5),     # DEF
    3: (5, 5, 2, 5),     # MID
    4: (3, 3, 1, 3),     # FWD
}

POS_NAMES = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}

# Formation minimums for a legal XI: 1 GK, 3 DEF, 2 MID, 1 FWD, then 4 flex
# from outfield players. Used to value a transfer by its effect on the best
# startable XI rather than on raw player xP — otherwise upgrading a player who
# stays benched (e.g. a backup keeper) shows a phantom gain he never scores.
_XI_MIN = {1: 1, 2: 3, 3: 2, 4: 1}


def _best_xi_xp(squad_ids, xp: dict, players_db: dict) -> float:
    """Max xP of a legal starting XI drawn from a 15-man squad."""
    by_pos = {1: [], 2: [], 3: [], 4: []}
    for pid in squad_ids:
        p = players_db.get(pid)
        if p and p.element_type in by_pos:
            by_pos[p.element_type].append(xp.get(pid, 0.0))
    for et in by_pos:
        by_pos[et].sort(reverse=True)
    total = 0.0
    used = 0
    flex = []
    for et, arr in by_pos.items():
        take = min(_XI_MIN[et], len(arr))
        total += sum(arr[:take])
        used += take
        if et != 1:  # only one GK ever starts; outfield surplus can flex in
            flex.extend(arr[take:])
    flex.sort(reverse=True)
    total += sum(flex[:max(0, STARTING_XI - used)])
    return total


# ---------------------------------------------------------------------------
# Horizon xP: per-player-per-event expected points
# ---------------------------------------------------------------------------

def build_horizon_xp(
    db: Session,
    horizon: int = TRANSFER_HORIZON,
    models: dict | None = None,
) -> dict:
    """Predict xP for each player for each of the next N GWs.

    Args:
        models: Pre-trained models dict. If None, trains from scratch.
                 Pass cached models from the router to avoid re-training.

    Returns:
        {
            "per_gw": {event: {player_id: xp, ...}, ...},
            "total":  {player_id: discounted_total_xp, ...},
            "events": [gw1, gw2, ...],  # ordered list of GW ids
        }
    """
    from analysis.component_models import (
        build_next_gw_features,
        train_live_models, predict_xp_with_models,
    )

    if models is None:
        models = train_live_models(db)
    if not models:
        return {"per_gw": {}, "total": {}, "events": []}

    # Build feature rows for the horizon
    next_rows = build_next_gw_features(db, horizon=horizon)
    if not next_rows:
        return {"per_gw": {}, "total": {}, "events": []}

    # Group rows by event
    events = sorted(set(r["event"] for r in next_rows))

    per_gw: dict[int, dict[int, float]] = {}
    for event in events:
        gw_rows = [r for r in next_rows if r["event"] == event]
        if not gw_rows:
            continue
        gw_xps, _ = predict_xp_with_models(models, gw_rows)
        per_gw[event] = gw_xps

    # Discounted totals across the horizon
    total: dict[int, float] = {}
    for i, event in enumerate(events):
        weight = HORIZON_DECAY ** i
        for pid, xp in per_gw.get(event, {}).items():
            total[pid] = total.get(pid, 0) + xp * weight

    return {"per_gw": per_gw, "total": total, "events": events}


# ---------------------------------------------------------------------------
# MILP: single-GW optimal squad (backward-compat)
# ---------------------------------------------------------------------------

def optimise_squad(
    player_xps: dict[int, float],
    db: Session,
    budget: int = BUDGET,
) -> dict:
    """
    Select optimal 15-man squad + starting XI maximising total xP.
    Single-GW mode (original behaviour).
    """
    return _solve_milp(player_xps, db, budget)


# ---------------------------------------------------------------------------
# MILP: horizon-aware optimal squad (wildcard / free hit)
# ---------------------------------------------------------------------------

def optimise_squad_horizon(
    horizon_data: dict,
    db: Session,
    budget: int = BUDGET,
    mode: str = "wildcard",
) -> dict:
    """
    Select optimal 15-man squad maximising total xP across the horizon.

    For wildcard: optimise over WILDCARD_HORIZON GWs (long-term value).
    For free_hit: optimise over just the next GW (short-term punt).

    Uses discounted total xP as the objective so the MILP picks players
    who are good across the planning window, not just next week.
    """
    if mode == "free_hit":
        # FH: just use next GW's xP
        events = horizon_data.get("events", [])
        if events:
            xps = horizon_data["per_gw"].get(events[0], {})
        else:
            xps = horizon_data.get("total", {})
    else:
        # WC: use discounted total across horizon
        xps = horizon_data.get("total", {})

    if not xps:
        return {"status": "No xP data", "squad": [], "horizon_gws": 0}

    result = _solve_milp(xps, db, budget)

    # Enrich with per-GW breakdown
    events = horizon_data.get("events", [])
    per_gw = horizon_data.get("per_gw", {})
    for player in result.get("squad", []):
        pid = player["player_id"]
        player["per_gw_xp"] = {
            str(ev): round(per_gw.get(ev, {}).get(pid, 0), 2) for ev in events
        }
        player["horizon_total"] = round(
            sum(per_gw.get(ev, {}).get(pid, 0) for ev in events), 2
        )

    result["horizon_gws"] = len(events)
    result["events"] = events
    result["mode"] = mode

    return result


# ---------------------------------------------------------------------------
# Transfer optimiser: from current squad over horizon
# ---------------------------------------------------------------------------

def optimise_transfers(
    current_squad: list[int],
    horizon_data: dict,
    db: Session,
    bank: int = 0,
    free_transfers: int = 1,
    max_transfers: int = 5,
) -> dict:
    """
    Find the best N transfers from current squad, maximising horizon xP gain
    minus hit cost. Greedy (tries all single swaps, picks best, repeats).

    Returns up to max_transfers suggestions, stopping when net gain <= 0.
    Each transfer's value is measured in HORIZON xP, not just next-GW xP,
    so it correctly values a player who has great fixtures for the next 5 GWs
    over one who only has a good next week.
    """
    players_db = {p.id: p for p in db.query(Player).all()}
    teams_map = {t.id: t.short_name for t in db.query(Team).all()}
    horizon_xp = horizon_data.get("total", {})
    per_gw = horizon_data.get("per_gw", {})
    events = horizon_data.get("events", [])

    if not horizon_xp:
        return {"transfers": [], "summary": "No xP data"}

    squad = set(current_squad)
    current_bank = bank
    team_counts: dict[int, int] = {}
    for pid in squad:
        p = players_db.get(pid)
        if p:
            team_counts[p.team] = team_counts.get(p.team, 0) + 1

    transfers = []
    used_out = set()
    used_in = set()

    for i in range(max_transfers):
        best_swap = None
        best_net = -999.0
        # Value swaps by the gain to the best startable XI, not raw player xP.
        # A transfer only earns its horizon xP if the incoming player actually
        # displaces a weaker starter; upgrading a permanent benchwarmer is worth 0.
        base_xi = _best_xi_xp(squad, horizon_xp, players_db)

        for out_pid in list(squad):
            if out_pid in used_out:
                continue
            out_p = players_db.get(out_pid)
            if not out_p:
                continue
            out_horizon_xp = horizon_xp.get(out_pid, 0)
            available_budget = out_p.now_cost + current_bank

            for in_pid, in_p in players_db.items():
                if in_pid in squad or in_pid in used_in:
                    continue
                if in_p.element_type != out_p.element_type:
                    continue
                if in_p.now_cost > available_budget:
                    continue
                if in_p.status in ("u", "s"):
                    continue
                if in_p.team != out_p.team and team_counts.get(in_p.team, 0) >= MAX_PER_TEAM:
                    continue

                in_horizon_xp = horizon_xp.get(in_pid, 0)
                new_squad = (squad - {out_pid}) | {in_pid}
                raw_uplift = _best_xi_xp(new_squad, horizon_xp, players_db) - base_xi
                hit = 0 if i < free_transfers else HIT_COST
                net = raw_uplift - hit

                if net > best_net:
                    # Build per-GW comparison
                    gw_comparison = []
                    for ev in events:
                        gw_comparison.append({
                            "event": ev,
                            "out_xp": round(per_gw.get(ev, {}).get(out_pid, 0), 2),
                            "in_xp": round(per_gw.get(ev, {}).get(in_pid, 0), 2),
                        })

                    best_net = net
                    best_swap = {
                        "out_id": out_pid,
                        "out_name": out_p.web_name,
                        "out_team": teams_map.get(out_p.team, "?"),
                        "out_pos": POS_NAMES.get(out_p.element_type, "?"),
                        "out_cost": out_p.now_cost,
                        "out_horizon_xp": round(out_horizon_xp, 2),
                        "in_id": in_pid,
                        "in_name": in_p.web_name,
                        "in_team": teams_map.get(in_p.team, "?"),
                        "in_cost": in_p.now_cost,
                        "in_horizon_xp": round(in_horizon_xp, 2),
                        "horizon_uplift": round(raw_uplift, 2),
                        "hit": hit,
                        "net_uplift": round(net, 2),
                        "is_free": i < free_transfers,
                        "per_gw": gw_comparison,
                    }

        if not best_swap or best_swap["net_uplift"] <= 0:
            break

        transfers.append(best_swap)
        used_out.add(best_swap["out_id"])
        used_in.add(best_swap["in_id"])

        out_p = players_db[best_swap["out_id"]]
        in_p = players_db[best_swap["in_id"]]
        squad.discard(best_swap["out_id"])
        squad.add(best_swap["in_id"])
        current_bank += out_p.now_cost - in_p.now_cost
        team_counts[out_p.team] = team_counts.get(out_p.team, 1) - 1
        team_counts[in_p.team] = team_counts.get(in_p.team, 0) + 1

    # Summary stats
    total_hit = sum(t["hit"] for t in transfers)
    total_uplift = sum(t["horizon_uplift"] for t in transfers)
    net_gain = total_uplift - total_hit

    # Squad after transfers — report best-XI horizon xP (what you actually field),
    # not the 15-man sum, consistent with how transfers are now valued.
    squad_horizon_xp = _best_xi_xp(set(squad), horizon_xp, players_db)
    original_horizon_xp = _best_xi_xp(set(current_squad), horizon_xp, players_db)

    return {
        "transfers": transfers,
        "total_hit": total_hit,
        "total_horizon_uplift": round(total_uplift, 2),
        "net_gain": round(net_gain, 2),
        "squad_before_xp": round(original_horizon_xp, 2),
        "squad_after_xp": round(squad_horizon_xp, 2),
        "free_transfers": free_transfers,
        "horizon_gws": len(events),
        "events": events,
        "summary": _transfer_summary(transfers, free_transfers),
    }


def _transfer_summary(transfers: list[dict], free_transfers: int) -> str:
    """Human-readable one-liner for the transfer recommendation."""
    if not transfers:
        return "Hold — no transfers improve your squad over the horizon."
    n = len(transfers)
    hits = sum(1 for t in transfers if not t["is_free"])
    net = sum(t["net_uplift"] for t in transfers)
    if hits == 0:
        return f"Make {n} free transfer{'s' if n > 1 else ''} for +{net:.1f} horizon xP."
    return (
        f"Make {n} transfer{'s' if n > 1 else ''} "
        f"({free_transfers} free, {hits} hit{'s' if hits > 1 else ''}) "
        f"for +{net:.1f} net horizon xP."
    )


# ---------------------------------------------------------------------------
# Wildcard planner: optimal squad + who to sell/buy
# ---------------------------------------------------------------------------

def plan_wildcard(
    current_squad: list[int],
    horizon_data: dict,
    db: Session,
    budget: int = BUDGET,
) -> dict:
    """
    Plan a wildcard: build the ideal squad from scratch over the WC horizon,
    then show which players to keep/sell/buy.

    Uses the full horizon MILP, then diffs against the current squad.
    """
    # Build the optimal WC squad
    optimal = optimise_squad_horizon(horizon_data, db, budget, mode="wildcard")
    if optimal.get("status") != "Optimal":
        return optimal

    optimal_pids = {p["player_id"] for p in optimal["squad"]}
    current_set = set(current_squad)
    players_db = {p.id: p for p in db.query(Player).all()}
    teams_map = {t.id: t.short_name for t in db.query(Team).all()}
    horizon_xp = horizon_data.get("total", {})

    keep = []
    sell = []
    buy = []

    for p in optimal["squad"]:
        pid = p["player_id"]
        if pid in current_set:
            keep.append(p)
        else:
            buy.append(p)

    for pid in current_set:
        if pid not in optimal_pids:
            pl = players_db.get(pid)
            if pl:
                sell.append({
                    "player_id": pid,
                    "web_name": pl.web_name,
                    "position": POS_NAMES.get(pl.element_type, "?"),
                    "team": teams_map.get(pl.team, "?"),
                    "cost": pl.now_cost,
                    "horizon_xp": round(horizon_xp.get(pid, 0), 2),
                })

    sell.sort(key=lambda p: p["horizon_xp"])
    buy.sort(key=lambda p: -p.get("horizon_total", 0))

    # How much better is the WC squad?
    current_total = sum(horizon_xp.get(pid, 0) for pid in current_squad)
    optimal_total = sum(horizon_xp.get(p["player_id"], 0) for p in optimal["squad"])

    return {
        **optimal,
        "keep": keep,
        "sell": sell,
        "buy": buy,
        "transfers_needed": len(buy),
        "current_squad_horizon_xp": round(current_total, 2),
        "optimal_squad_horizon_xp": round(optimal_total, 2),
        "horizon_uplift": round(optimal_total - current_total, 2),
        "recommendation": _wildcard_recommendation(
            len(buy), optimal_total - current_total, len(horizon_data.get("events", []))
        ),
    }


def _wildcard_recommendation(transfers_needed: int, uplift: float, horizon_gws: int) -> str:
    """Should the manager play their wildcard?"""
    per_gw_uplift = uplift / max(horizon_gws, 1)

    if transfers_needed <= 2:
        return f"Save WC — only {transfers_needed} changes needed, use free transfers."
    if transfers_needed <= 4 and per_gw_uplift < 2.0:
        return (
            f"Borderline — {transfers_needed} changes for +{per_gw_uplift:.1f} xP/GW. "
            f"Consider free transfers over 2-3 weeks instead."
        )
    if per_gw_uplift < 1.0:
        return (
            f"Save WC — only +{per_gw_uplift:.1f} xP/GW improvement. "
            f"Your squad is close to optimal."
        )
    return (
        f"Play WC — {transfers_needed} changes for +{per_gw_uplift:.1f} xP/GW "
        f"over the next {horizon_gws} GWs."
    )


# ---------------------------------------------------------------------------
# Internal: MILP solver
# ---------------------------------------------------------------------------

def _solve_milp(
    player_xps: dict[int, float],
    db: Session,
    budget: int = BUDGET,
) -> dict:
    """Core MILP: pick 15-man squad + starting XI maximising xP."""
    players_db = {p.id: p for p in db.query(Player).all()}
    teams_map = {t.id: t.short_name for t in db.query(Team).all()}

    pids = sorted([
        pid for pid in player_xps
        if pid in players_db and players_db[pid].status not in ("u", "s")
    ])
    n = len(pids)
    if n == 0:
        return {"status": "No eligible players", "squad": []}

    pid_idx = {pid: i for i, pid in enumerate(pids)}

    # Variables: [squad_0..squad_N-1, start_0..start_N-1], all binary
    # Objective: maximise sum of start_i * xp_i (scipy minimises, so negate)
    c = np.zeros(2 * n)
    for pid in pids:
        i = pid_idx[pid]
        c[n + i] = -player_xps[pid]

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

    # 3. start_i <= squad_i
    for i in range(n):
        A = np.zeros(2 * n)
        A[n + i] = 1
        A[i] = -1
        constraints.append(LinearConstraint(A, -np.inf, 0))

    # 4. Budget
    A_budget = np.zeros(2 * n)
    for pid in pids:
        A_budget[pid_idx[pid]] = players_db[pid].now_cost
    constraints.append(LinearConstraint(A_budget, -np.inf, budget))

    # 5. Position constraints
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
        return {"status": f"Failed: {result.message}", "squad": []}

    x = result.x

    selected_squad = []
    for pid in pids:
        i = pid_idx[pid]
        if x[i] > 0.5:
            p = players_db[pid]
            selected_squad.append({
                "player_id": pid,
                "web_name": p.web_name,
                "position": POS_NAMES[p.element_type],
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


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def print_squad(result: dict, label: str = "OPTIMAL SQUAD") -> None:
    if result["status"] != "Optimal":
        print(f"Optimisation failed: {result['status']}")
        return

    horizon = result.get("horizon_gws", 1)
    mode = result.get("mode", "single-gw")
    print(f"\n{'='*70}")
    print(f"{label}  ({mode}, {horizon} GW horizon)")
    print(f"{'='*70}")
    print(f"Budget: {result['total_cost']/10:.1f}m / {BUDGET/10:.1f}m "
          f"({result['budget_remaining']/10:.1f}m remaining)")
    print(f"Starting XI xP: {result['starting_xp']}")
    print(f"Bench xP: {result['bench_xp']}")

    h_total = "H.Total" if horizon > 1 else ""
    print(f"\n{'':>3} {'Player':<18} {'Pos':<4} {'Team':<5} {'Cost':>5} "
          f"{'xP':>7} {h_total:>8} {'Role'}")
    print("-" * 65)
    for i, p in enumerate(result["squad"], 1):
        role = "START" if p["starting"] else "bench"
        ht = f"{p['horizon_total']:>8.1f}" if "horizon_total" in p else ""
        print(f"{i:>3} {p['web_name']:<18} {p['position']:<4} {p['team']:<5} "
              f"{p['cost']/10:>5.1f} {p['xp']:>7.2f} {ht} {role}")

    starters = [p for p in result["squad"] if p["starting"]]
    formation = (
        f"{sum(1 for p in starters if p['element_type']==2)}-"
        f"{sum(1 for p in starters if p['element_type']==3)}-"
        f"{sum(1 for p in starters if p['element_type']==4)}"
    )
    print(f"\nFormation: {formation}")
    print()


def print_transfers(result: dict) -> None:
    print(f"\n{'='*70}")
    print(f"TRANSFER PLAN  ({result['horizon_gws']} GW horizon, "
          f"{result['free_transfers']} free)")
    print(f"{'='*70}")
    print(f"  {result['summary']}")
    print(f"  Squad xP: {result['squad_before_xp']:.1f} → {result['squad_after_xp']:.1f}")
    print()

    for i, t in enumerate(result["transfers"], 1):
        tag = "FREE" if t["is_free"] else f"-{t['hit']}pt hit"
        print(f"  {i}. {t['out_name']} ({t['out_team']}) → "
              f"{t['in_name']} ({t['in_team']})  [{tag}]")
        print(f"     Horizon xP: {t['out_horizon_xp']:.1f} → {t['in_horizon_xp']:.1f}  "
              f"(+{t['horizon_uplift']:.1f}, net +{t['net_uplift']:.1f})")
        if t.get("per_gw"):
            gw_str = "     Per GW:  " + "  ".join(
                f"GW{g['event']}:{g['in_xp']:.1f}vs{g['out_xp']:.1f}"
                for g in t["per_gw"][:5]
            )
            print(gw_str)
        print()


if __name__ == "__main__":
    db = Session(bind=engine)

    print("Building horizon xP predictions...")
    horizon = build_horizon_xp(db, horizon=TRANSFER_HORIZON)
    events = horizon["events"]
    print(f"  GWs covered: {events}")
    print(f"  Players with xP: {len(horizon['total'])}")

    if horizon["total"]:
        # Single-GW optimal squad
        next_gw_xp = horizon["per_gw"].get(events[0], {}) if events else {}
        if next_gw_xp:
            result = optimise_squad(next_gw_xp, db)
            print_squad(result, "NEXT-GW OPTIMAL SQUAD")

        # Horizon-aware wildcard squad
        result = optimise_squad_horizon(horizon, db, mode="wildcard")
        print_squad(result, "WILDCARD OPTIMAL SQUAD")

    db.close()
