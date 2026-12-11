"""
Captaincy model — identifies optimal captain picks using haul probability,
expected points, and ownership context.

Captain Value = 2×xP + haul_bonus × P(haul) + differential_bonus × (1 - ownership/100)

The differential_bonus rewards low-ownership picks: captaining a 5%-owned
player who hauls swings rank far more than captaining a 90%-owned player.
Ownership scales the bonus — template picks (high EO) get less, differentials get more.

Walk-forward backtest: for each GW from start of season, pick captain using
only prior data, compare against actual best captain.

Usage:
    cd backend
    venv/Scripts/python -m analysis.captaincy
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from sqlalchemy.orm import Session

from app.db import engine
from app.models import Player, Team

HAUL_THRESHOLD = 5
HAUL_BONUS = 3.0
# Captaincy is a pick-ONE decision where upside dominates: a doubled haul wins
# the week, a doubled blank is recoverable. So the distribution's ceiling (90th
# percentile return) is exactly the right lens — the experiment showed ranking
# by ceiling gave the best actual points for the single top pick. This weight
# tilts the captain value toward ceiling without discarding the mean.
CEILING_BONUS = 0.35
# Max bonus for a 0%-owned captain. Weakened 1.5 -> 0.75: at 1.5 the ownership
# swing (up to 1.5) could flip a clearly-better pick — e.g. a 3%-owned McBurnie
# outranking Haaland despite lower xP AND lower p_haul, purely on ownership. The
# model-merit gap between premium captains is ~1pt, so 0.75 lets ownership break
# near-ties and surface differentials just below, but not override a better pick.
DIFFERENTIAL_BONUS = 0.75
# Used in the walk-forward backtest, where no point-in-time ownership exists.
# Constant across candidates, so the differential term cancels and cannot
# flatter the result. Live scoring still passes real current ownership.
NEUTRAL_OWNERSHIP = 50.0
ATTACKING_BONUS = {1: -2.0, 2: -1.0, 3: 0.5, 4: 1.0}  # captaincy favours attackers

HAUL_FEATURES = [
    "xg_per90", "xa_per90", "goals_per90", "assists_per90",
    "avg_minutes", "start_rate", "bonus_per_app", "bps_per90",
    "is_home", "element_type",
    "opp_attack", "opp_defence", "own_attack",
    "opp_form", "relative_fatigue",
    "xg_x_opp_weakness", "goal_threat_home", "involvement_per90",
    "pts_per_app",
]


def _captain_value(xp: float, p_haul: float, ownership: float,
                   element_type: int = 3, goal_threat: float = 0.0,
                   ceiling: float = 0.0) -> float:
    """Score a captain pick. Favours attacking positions, goal threat, and
    upside (the distribution's 90th-percentile ceiling)."""
    diff_factor = 1.0 - min(ownership, 100.0) / 100.0
    pos_bonus = ATTACKING_BONUS.get(element_type, 0.0)
    attack_bonus = min(goal_threat, 1.0) * 2.0
    # Reward ceiling ABOVE the mean (the upside the mean can't see). Subtracting
    # xp avoids double-counting the level already in 2*xp.
    ceiling_bonus = CEILING_BONUS * max(ceiling - xp, 0.0)
    return (2 * xp + HAUL_BONUS * p_haul + DIFFERENTIAL_BONUS * diff_factor
            + pos_bonus + attack_bonus + ceiling_bonus)


def walk_forward_captain_backtest(feature_rows: list[dict], players: dict[int, object]) -> dict:
    """Walk-forward captain backtest across the whole season.

    For each GW:
    1. Train haul classifier + xP models on prior GWs
    2. Score every player's captain value
    3. Pick top captain
    4. Compare against actual best captain (highest actual 2×points)

    Returns per-GW results and aggregate stats.
    """
    from analysis.component_models import _blend_xp
    from analysis.scoring_rules import compute_expected_points, compute_points_distribution

    events = sorted(set(r["event"] for r in feature_rows))
    if len(events) < 3:
        return {"gw_results": [], "summary": {}}

    gw_results = []

    for gw in events[2:]:
        train = [r for r in feature_rows if r["event"] < gw]
        test = [r for r in feature_rows if r["event"] == gw]
        if not train or not test:
            continue

        # P(haul) is the native distributional probability (compute_points_distribution
        # below), not a separately-trained classifier. The classifier was retired after
        # an A/B showed identical captain picks every GW and the distributional p_haul
        # is calibrated + monotonic.

        # Score each player
        candidates = []
        for j, r in enumerate(test):
            pid = r["player_id"]
            p = players.get(pid)
            if not p:
                continue

            # Compute xP from the feature row (same as component_models pipeline)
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
            blended = _blend_xp(xp["total_xp"], r["pts_per_app"])

            dist = compute_points_distribution(
                element_type=r["element_type"],
                expected_minutes=r["avg_minutes"],
                expected_goals=r["xg_per90"] * r["avg_minutes"] / 90,
                expected_assists=r["xa_per90"] * r["avg_minutes"] / 90,
                expected_cs_prob=r["cs_rate"],
                expected_bonus=r["bonus_per_app"],
                expected_defcon_prob=r["defcon_rate"],
                expected_goals_conceded=r["gc_per90"] * r["avg_minutes"] / 90,
                expected_saves=r["saves_per90"] * r["avg_minutes"] / 90,
            )

            p_haul = dist["p_haul"]

            # LEAK: Player.selected_by_percent is CURRENT ownership with no
            # history (see models.py — only player_fixture.effective_ownership
            # could hold point-in-time values, and it is unpopulated). Using it
            # here fed the backtest information from the future: a player who
            # exploded in GW20 carries high ownership today, so a GW6 row would
            # "know" that. Held neutral until EO is actually captured per GW.
            ownership = NEUTRAL_OWNERSHIP

            goal_threat = r["xg_per90"] + r["goals_per90"]
            cv = _captain_value(blended, p_haul, ownership,
                               element_type=r["element_type"], goal_threat=goal_threat,
                               ceiling=dist["ceiling"])

            candidates.append({
                "player_id": pid,
                "web_name": p.web_name,
                "xp": blended,
                "p_haul": p_haul,
                "ownership": ownership,
                "captain_value": cv,
                "actual_points": r["actual_points"],
            })

        if not candidates:
            continue

        # Our pick: highest captain_value
        candidates.sort(key=lambda c: c["captain_value"], reverse=True)
        our_pick = candidates[0]

        # Naive pick: highest xP (no haul/ownership adjustment)
        naive_pick = max(candidates, key=lambda c: c["xp"])

        # Actual best captain: highest actual points
        actual_best = max(candidates, key=lambda c: c["actual_points"])

        # Top-3 picks for display
        top3 = candidates[:3]

        gw_results.append({
            "event": gw,
            "our_pick": our_pick["web_name"],
            "our_pick_actual": our_pick["actual_points"],
            "our_captain_pts": our_pick["actual_points"] * 2,
            "naive_pick": naive_pick["web_name"],
            "naive_pick_actual": naive_pick["actual_points"],
            "naive_captain_pts": naive_pick["actual_points"] * 2,
            "actual_best": actual_best["web_name"],
            "actual_best_pts": actual_best["actual_points"],
            "best_captain_pts": actual_best["actual_points"] * 2,
            "our_xp": round(our_pick["xp"], 2),
            "our_p_haul": round(our_pick["p_haul"], 3),
            "our_ownership": round(our_pick["ownership"], 1),
            "top3": [(c["web_name"], round(c["captain_value"], 1), c["actual_points"]) for c in top3],
            "n_candidates": len(candidates),
        })

    if not gw_results:
        return {"gw_results": [], "summary": {}}

    # Aggregate stats
    our_total = sum(g["our_captain_pts"] for g in gw_results)
    naive_total = sum(g["naive_captain_pts"] for g in gw_results)
    best_total = sum(g["best_captain_pts"] for g in gw_results)

    # How often was our pick the actual best?
    perfect_picks = sum(1 for g in gw_results if g["our_pick"] == g["actual_best"])
    # How often did our pick haul (5+)?
    haul_picks = sum(1 for g in gw_results if g["our_pick_actual"] >= HAUL_THRESHOLD)
    # How often did we beat naive xP-only pick?
    beat_naive = sum(1 for g in gw_results if g["our_captain_pts"] > g["naive_captain_pts"])
    tied_naive = sum(1 for g in gw_results if g["our_captain_pts"] == g["naive_captain_pts"])

    n_gws = len(gw_results)

    summary = {
        "total_gws": n_gws,
        "our_total_captain_pts": our_total,
        "naive_total_captain_pts": naive_total,
        "best_possible_captain_pts": best_total,
        "our_avg_captain_pts": round(our_total / n_gws, 2),
        "naive_avg_captain_pts": round(naive_total / n_gws, 2),
        "best_avg_captain_pts": round(best_total / n_gws, 2),
        "perfect_pick_rate": round(perfect_picks / n_gws, 3),
        "haul_pick_rate": round(haul_picks / n_gws, 3),
        "beat_naive_rate": round(beat_naive / n_gws, 3),
        "tied_naive_rate": round(tied_naive / n_gws, 3),
        "captain_efficiency": round(our_total / max(best_total, 1) * 100, 1),
    }

    return {"gw_results": gw_results, "summary": summary}


if __name__ == "__main__":
    from analysis.component_models import build_feature_rows

    db = Session(bind=engine)
    players = {p.id: p for p in db.query(Player).all()}

    print("Building features...")
    rows = build_feature_rows(db)
    print(f"Feature rows: {len(rows)}")

    print("Running walk-forward captain backtest...")
    result = walk_forward_captain_backtest(rows, players)
    gw_results = result["gw_results"]
    summary = result["summary"]

    print(f"\n{'='*80}")
    print(f"CAPTAINCY BACKTEST — walk-forward, every GW")
    print(f"{'='*80}")
    print(f"GWs tested:  {summary['total_gws']}")
    print()

    # Per-GW table
    print(f"{'GW':>3}  {'Our Pick':<16} {'Pts':>4} {'Naive Pick':<16} {'Pts':>4} {'Actual Best':<16} {'Pts':>4}")
    print("-" * 80)
    for g in gw_results:
        our_marker = " *" if g["our_pick"] == g["actual_best"] else ""
        print(f"GW{g['event']:>2}  {g['our_pick']:<16} {g['our_pick_actual']:>4} "
              f"{g['naive_pick']:<16} {g['naive_pick_actual']:>4} "
              f"{g['actual_best']:<16} {g['actual_best_pts']:>4}{our_marker}")

    print(f"\n{'='*80}")
    print(f"SUMMARY")
    print(f"{'='*80}")
    print(f"{'':>30} {'Our Model':>12} {'Naive (xP)':>12} {'Perfect':>12}")
    print(f"{'Total captain points':>30} {summary['our_total_captain_pts']:>12} {summary['naive_total_captain_pts']:>12} {summary['best_possible_captain_pts']:>12}")
    print(f"{'Avg captain pts/GW':>30} {summary['our_avg_captain_pts']:>12} {summary['naive_avg_captain_pts']:>12} {summary['best_avg_captain_pts']:>12}")
    print(f"{'Captain efficiency':>30} {summary['captain_efficiency']:>11.1f}%")
    print(f"{'Perfect pick rate':>30} {summary['perfect_pick_rate']*100:>11.1f}%")
    print(f"{'Haul pick rate (5+)':>30} {summary['haul_pick_rate']*100:>11.1f}%")
    print(f"{'Beat naive rate':>30} {summary['beat_naive_rate']*100:>11.1f}%")
    print(f"{'Tied with naive':>30} {summary['tied_naive_rate']*100:>11.1f}%")
    print()

    db.close()
