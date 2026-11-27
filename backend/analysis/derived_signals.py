"""
Phase 5: Derived signals — form-vs-luck, risers, team momentum.
All computed from existing player_fixtures and team data.

Usage:
    cd backend
    venv/Scripts/python -m analysis.derived_signals
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.db import engine
from app.models import PlayerFixture, Player, Fixture, Team, Event


FORM_WINDOW = 5
RISER_WINDOW = 4
MOMENTUM_WINDOW = 4


# ---------------------------------------------------------------------------
# 1. Form vs Luck
# ---------------------------------------------------------------------------

def compute_form_vs_luck(db: Session) -> list[dict]:
    """
    For each player with enough recent appearances, compare actual output
    to expected output over a rolling window.

    Positive overperformance = lucky / due regression.
    Negative overperformance = unlucky / due positive correction.
    """
    players = {p.id: p for p in db.query(Player).all()}

    max_gw = (
        db.query(Event.id)
        .filter(Event.finished == True, Event.data_checked == True)
        .order_by(Event.id.desc())
        .first()
    )
    if not max_gw:
        return []
    max_gw = max_gw[0]

    all_pf = (
        db.query(PlayerFixture)
        .filter(PlayerFixture.minutes > 0)
        .order_by(PlayerFixture.player_id, PlayerFixture.event)
        .all()
    )

    by_player: dict[int, list] = {}
    for row in all_pf:
        by_player.setdefault(row.player_id, []).append(row)

    results = []
    for pid, apps in by_player.items():
        apps.sort(key=lambda a: a.event)
        recent = apps[-FORM_WINDOW:]

        if len(recent) < 3:
            continue

        player = players.get(pid)
        if not player:
            continue

        total_mins = sum(a.minutes for a in recent)
        if total_mins == 0:
            continue

        actual_goals = sum(a.goals_scored for a in recent)
        actual_assists = sum(a.assists for a in recent)
        xg = sum(float(a.expected_goals or 0) for a in recent)
        xa = sum(float(a.expected_assists or 0) for a in recent)

        goals_over = actual_goals - xg
        assists_over = actual_assists - xa

        # Per 90 rates for comparability
        p90 = total_mins / 90.0
        goals_over_p90 = goals_over / p90 if p90 > 0 else 0
        assists_over_p90 = assists_over / p90 if p90 > 0 else 0

        # Combined overperformance index
        overperformance = goals_over_p90 + assists_over_p90

        results.append({
            "player_id": pid,
            "web_name": player.web_name,
            "element_type": player.element_type,
            "team": player.team,
            "window_apps": len(recent),
            "window_mins": total_mins,
            "actual_goals": actual_goals,
            "xg": round(xg, 2),
            "goals_overperformance": round(goals_over, 2),
            "actual_assists": actual_assists,
            "xa": round(xa, 2),
            "assists_overperformance": round(assists_over, 2),
            "overperformance_p90": round(overperformance, 3),
            "signal": "lucky" if overperformance > 0.3 else "unlucky" if overperformance < -0.3 else "fair",
        })

    return results


# ---------------------------------------------------------------------------
# 2. Risers — players gaining role prominence
# ---------------------------------------------------------------------------

def compute_risers(db: Session) -> list[dict]:
    """
    Compare a player's recent minutes share and shot involvement
    to their season baseline. Rising = gaining manager trust / bigger role.
    """
    players = {p.id: p for p in db.query(Player).all()}

    all_pf = (
        db.query(PlayerFixture)
        .order_by(PlayerFixture.player_id, PlayerFixture.event)
        .all()
    )

    by_player: dict[int, list] = {}
    for row in all_pf:
        by_player.setdefault(row.player_id, []).append(row)

    results = []
    for pid, apps in by_player.items():
        apps.sort(key=lambda a: a.event)

        if len(apps) < RISER_WINDOW + 2:
            continue

        player = players.get(pid)
        if not player:
            continue

        recent = apps[-RISER_WINDOW:]
        earlier = apps[:-RISER_WINDOW]

        if not earlier:
            continue

        # Minutes share: avg minutes in recent vs season baseline
        recent_avg_mins = np.mean([a.minutes for a in recent])
        baseline_avg_mins = np.mean([a.minutes for a in earlier])

        minutes_delta = recent_avg_mins - baseline_avg_mins

        # Start rate trend
        recent_start_rate = np.mean([1.0 if a.starts > 0 else 0.0 for a in recent])
        baseline_start_rate = np.mean([1.0 if a.starts > 0 else 0.0 for a in earlier])
        start_rate_delta = recent_start_rate - baseline_start_rate

        # xGI trend (shot/creative involvement)
        recent_xgi = np.mean([float(a.expected_goal_involvements or 0) for a in recent if a.minutes > 0]) if any(a.minutes > 0 for a in recent) else 0
        earlier_played = [a for a in earlier if a.minutes > 0]
        baseline_xgi = np.mean([float(a.expected_goal_involvements or 0) for a in earlier_played]) if earlier_played else 0
        xgi_delta = recent_xgi - baseline_xgi

        # Composite riser score
        riser_score = (
            (minutes_delta / 90.0) * 0.4
            + start_rate_delta * 0.3
            + xgi_delta * 0.3
        )

        results.append({
            "player_id": pid,
            "web_name": player.web_name,
            "element_type": player.element_type,
            "team": player.team,
            "recent_avg_mins": round(recent_avg_mins, 1),
            "baseline_avg_mins": round(baseline_avg_mins, 1),
            "minutes_delta": round(minutes_delta, 1),
            "recent_start_rate": round(recent_start_rate, 2),
            "baseline_start_rate": round(baseline_start_rate, 2),
            "start_rate_delta": round(start_rate_delta, 2),
            "recent_xgi": round(recent_xgi, 3),
            "baseline_xgi": round(baseline_xgi, 3),
            "xgi_delta": round(xgi_delta, 3),
            "riser_score": round(riser_score, 4),
            "signal": "rising" if riser_score > 0.1 else "falling" if riser_score < -0.1 else "stable",
        })

    return results


# ---------------------------------------------------------------------------
# 3. Team Momentum — short-window team form vs season average
# ---------------------------------------------------------------------------

def compute_team_momentum(db: Session) -> list[dict]:
    """
    Compare each team's recent xG for/against to their season average.
    Captures hot/cold spells the static team ratings don't reflect.
    """
    teams = {t.id: t for t in db.query(Team).all()}

    finished = (
        db.query(Fixture)
        .filter(Fixture.finished == True)
        .order_by(Fixture.event)
        .all()
    )

    # Aggregate team xG from player_fixtures
    home_xg = dict(
        db.query(
            PlayerFixture.fixture_id,
            func.sum(PlayerFixture.expected_goals),
        )
        .filter(PlayerFixture.was_home == True)
        .group_by(PlayerFixture.fixture_id)
        .all()
    )
    away_xg = dict(
        db.query(
            PlayerFixture.fixture_id,
            func.sum(PlayerFixture.expected_goals),
        )
        .filter(PlayerFixture.was_home == False)
        .group_by(PlayerFixture.fixture_id)
        .all()
    )

    # Build per-team match-by-match xG
    team_matches: dict[int, list] = {}
    for f in finished:
        hxg = home_xg.get(f.id)
        axg = away_xg.get(f.id)
        if hxg is None or axg is None:
            continue
        hxg, axg = float(hxg), float(axg)

        team_matches.setdefault(f.team_h, []).append({
            "event": f.event, "xg_for": hxg, "xg_against": axg,
        })
        team_matches.setdefault(f.team_a, []).append({
            "event": f.event, "xg_for": axg, "xg_against": hxg,
        })

    results = []
    for tid, matches in team_matches.items():
        matches.sort(key=lambda m: m["event"])
        team = teams.get(tid)
        if not team or len(matches) < MOMENTUM_WINDOW + 2:
            continue

        recent = matches[-MOMENTUM_WINDOW:]
        season = matches

        season_xgf = np.mean([m["xg_for"] for m in season])
        season_xga = np.mean([m["xg_against"] for m in season])
        recent_xgf = np.mean([m["xg_for"] for m in recent])
        recent_xga = np.mean([m["xg_against"] for m in recent])

        attack_momentum = recent_xgf - season_xgf
        defence_momentum = season_xga - recent_xga  # positive = conceding less = improving

        results.append({
            "team_id": tid,
            "team_name": team.short_name,
            "season_xgf": round(season_xgf, 3),
            "recent_xgf": round(recent_xgf, 3),
            "attack_momentum": round(attack_momentum, 3),
            "season_xga": round(season_xga, 3),
            "recent_xga": round(recent_xga, 3),
            "defence_momentum": round(defence_momentum, 3),
            "overall_momentum": round(attack_momentum + defence_momentum, 3),
            "signal": (
                "hot" if (attack_momentum + defence_momentum) > 0.3
                else "cold" if (attack_momentum + defence_momentum) < -0.3
                else "neutral"
            ),
        })

    return results


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def print_report(form: list[dict], risers: list[dict], momentum: list[dict]) -> None:
    pos_names = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}

    # Form vs luck — top overperformers and underperformers
    print(f"\n{'='*70}")
    print(f"FORM vs LUCK — {FORM_WINDOW}-match window, goals+assists overperformance per 90")
    print(f"{'='*70}")

    outfield = [r for r in form if r["element_type"] in (2, 3, 4)]
    outfield.sort(key=lambda r: r["overperformance_p90"], reverse=True)

    print(f"\nMost LUCKY (due regression — overperforming xG+xA):")
    print(f"{'Player':<18} {'Pos':<4} {'Goals':>5} {'xG':>6} {'Ast':>4} {'xA':>6} {'Over/90':>8}")
    print("-" * 55)
    for r in outfield[:10]:
        print(f"{r['web_name']:<18} {pos_names[r['element_type']]:<4} {r['actual_goals']:>5} {r['xg']:>6} {r['actual_assists']:>4} {r['xa']:>6} {r['overperformance_p90']:>+8.3f}")

    print(f"\nMost UNLUCKY (due positive correction — underperforming xG+xA):")
    for r in outfield[-10:]:
        print(f"{r['web_name']:<18} {pos_names[r['element_type']]:<4} {r['actual_goals']:>5} {r['xg']:>6} {r['actual_assists']:>4} {r['xa']:>6} {r['overperformance_p90']:>+8.3f}")

    # Risers
    print(f"\n{'='*70}")
    print(f"RISERS — {RISER_WINDOW}-match window vs season baseline")
    print(f"{'='*70}")

    risers.sort(key=lambda r: r["riser_score"], reverse=True)
    print(f"\nFastest RISING:")
    print(f"{'Player':<18} {'Pos':<4} {'Mins delta':>10} {'Start delta':>12} {'xGI delta':>10} {'Score':>8}")
    print("-" * 66)
    for r in risers[:15]:
        print(f"{r['web_name']:<18} {pos_names[r['element_type']]:<4} {r['minutes_delta']:>+10.1f} {r['start_rate_delta']:>+12.2f} {r['xgi_delta']:>+10.3f} {r['riser_score']:>+8.4f}")

    print(f"\nFastest FALLING:")
    for r in risers[-10:]:
        print(f"{r['web_name']:<18} {pos_names[r['element_type']]:<4} {r['minutes_delta']:>+10.1f} {r['start_rate_delta']:>+12.2f} {r['xgi_delta']:>+10.3f} {r['riser_score']:>+8.4f}")

    # Team momentum
    print(f"\n{'='*70}")
    print(f"TEAM MOMENTUM — {MOMENTUM_WINDOW}-match window vs season xG averages")
    print(f"{'='*70}")

    momentum.sort(key=lambda m: m["overall_momentum"], reverse=True)
    print(f"\n{'Team':<8} {'Szn xGF':>8} {'Rec xGF':>8} {'Atk mom':>8} {'Szn xGA':>8} {'Rec xGA':>8} {'Def mom':>8} {'Overall':>8} {'Signal'}")
    print("-" * 78)
    for m in momentum:
        print(f"{m['team_name']:<8} {m['season_xgf']:>8.2f} {m['recent_xgf']:>8.2f} {m['attack_momentum']:>+8.3f} {m['season_xga']:>8.2f} {m['recent_xga']:>8.2f} {m['defence_momentum']:>+8.3f} {m['overall_momentum']:>+8.3f}  {m['signal']}")

    # Summary counts
    print(f"\n--- Summary ---")
    lucky = sum(1 for r in form if r["signal"] == "lucky")
    unlucky = sum(1 for r in form if r["signal"] == "unlucky")
    rising = sum(1 for r in risers if r["signal"] == "rising")
    falling = sum(1 for r in risers if r["signal"] == "falling")
    hot = sum(1 for m in momentum if m["signal"] == "hot")
    cold = sum(1 for m in momentum if m["signal"] == "cold")
    print(f"Form:     {lucky} lucky, {unlucky} unlucky, {len(form) - lucky - unlucky} fair")
    print(f"Risers:   {rising} rising, {falling} falling, {len(risers) - rising - falling} stable")
    print(f"Momentum: {hot} hot, {cold} cold, {len(momentum) - hot - cold} neutral")
    print()


if __name__ == "__main__":
    db = Session(bind=engine)

    print("Computing form vs luck...")
    form = compute_form_vs_luck(db)

    print("Computing risers...")
    risers = compute_risers(db)

    print("Computing team momentum...")
    momentum = compute_team_momentum(db)

    print_report(form, risers, momentum)
    db.close()
