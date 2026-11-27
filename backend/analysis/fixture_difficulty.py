"""
Custom Fixture Difficulty Rating (FDR) 1-5, recalculated every 5 GWs.

Combines:
  - Team strength (Dixon-Coles attack + defence) — 55% weight
  - Recent form (last 5 matches xG momentum) — 25% weight
  - Relative fatigue (PL fixture spacing vs opponent) — 20% weight

All variables are relative: fatigue is computed as the difference between
opponent rest days and your rest days, so a fatigued team facing a rested
one gets penalised harder than a fatigued team facing another fatigued team.

Usage:
    cd backend
    venv/Scripts/python -m analysis.fixture_difficulty
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from datetime import datetime, timedelta
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.db import engine
from app.models import Team, Fixture, PlayerFixture, Event, NonPLFixture

W_STRENGTH = 0.55
W_FORM = 0.25
W_FATIGUE = 0.20

FORM_WINDOW = 5
RECALC_INTERVAL = 5


def _get_team_xg_history(db: Session) -> dict[int, list[dict]]:
    """Per-team match-by-match xG from player_fixtures."""
    finished = (
        db.query(Fixture)
        .filter(Fixture.finished == True)
        .order_by(Fixture.event)
        .all()
    )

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

    team_history: dict[int, list[dict]] = {}
    for f in finished:
        hxg = home_xg.get(f.id)
        axg = away_xg.get(f.id)
        if hxg is None or axg is None:
            continue
        hxg, axg = float(hxg), float(axg)

        team_history.setdefault(f.team_h, []).append({
            "event": f.event, "xg_for": hxg, "xg_against": axg,
            "kickoff": f.kickoff_time,
        })
        team_history.setdefault(f.team_a, []).append({
            "event": f.event, "xg_for": axg, "xg_against": hxg,
            "kickoff": f.kickoff_time,
        })

    for tid in team_history:
        team_history[tid].sort(key=lambda m: m["event"])

    return team_history


def _strength_score(team: Team) -> float:
    """Combined team strength from Dixon-Coles ratings.
    Higher = harder to face. Attack and defence both contribute —
    a team with strong attack AND strong defence is the hardest opponent."""
    attack = team.attack_rating if team.attack_rating else 1.0
    defence = team.defence_rating if team.defence_rating else 1.0
    # Attack: higher = more dangerous to face (harder)
    # Defence: LOWER = harder to score against (harder to face)
    # Invert defence so higher = harder to face
    return attack * 0.5 + (1.0 / max(defence, 0.1)) * 0.5


def _form_score(matches: list[dict]) -> float:
    """Recent form over last FORM_WINDOW matches.
    Returns a momentum score: positive = improving, negative = declining.
    Normalised to roughly [-1, 1] range."""
    if len(matches) < FORM_WINDOW + 2:
        return 0.0

    recent = matches[-FORM_WINDOW:]
    season = matches

    season_xgf = np.mean([m["xg_for"] for m in season])
    season_xga = np.mean([m["xg_against"] for m in season])
    recent_xgf = np.mean([m["xg_for"] for m in recent])
    recent_xga = np.mean([m["xg_against"] for m in recent])

    attack_momentum = recent_xgf - season_xgf
    defence_momentum = season_xga - recent_xga  # positive = conceding less

    return attack_momentum + defence_momentum


def _get_all_kickoffs(db: Session) -> dict[int, list[datetime]]:
    """All match kickoffs per team across ALL competitions (PL + European + cups)."""
    kickoffs: dict[int, list] = {}

    # PL fixtures
    pl_fixtures = db.query(Fixture).filter(Fixture.finished == True).all()
    for f in pl_fixtures:
        if f.kickoff_time is not None:
            kickoffs.setdefault(f.team_h, []).append(f.kickoff_time)
            kickoffs.setdefault(f.team_a, []).append(f.kickoff_time)

    # Non-PL fixtures
    try:
        non_pl = db.query(NonPLFixture).all()
        for npf in non_pl:
            if npf.kickoff_time is not None:
                kickoffs.setdefault(npf.team_id, []).append(npf.kickoff_time)
    except Exception:
        pass

    for tid in kickoffs:
        kickoffs[tid].sort()

    return kickoffs


def _days_since_last_match(all_kickoffs: list[datetime], reference_time: datetime | None = None) -> float | None:
    """Days since the team's most recent match (any competition)."""
    if not all_kickoffs:
        return None

    if reference_time is None:
        reference_time = datetime.utcnow()

    from datetime import timezone
    if hasattr(reference_time, 'tzinfo') and reference_time.tzinfo is None:
        reference_time = reference_time.replace(tzinfo=timezone.utc)

    prior = []
    for ko in all_kickoffs:
        ko_aware = ko
        if hasattr(ko, 'tzinfo') and ko.tzinfo is None:
            ko_aware = ko.replace(tzinfo=timezone.utc)
        if ko_aware <= reference_time:
            prior.append(ko_aware)

    if not prior:
        return None

    last_ko = max(prior)
    return (reference_time - last_ko).total_seconds() / 86400.0


def compute_fdr(db: Session) -> list[dict]:
    """
    Compute FDR 1-5 for all upcoming (unfinished) fixtures.

    Fatigue is relative: for each fixture, compute the rest-day difference
    between the two sides. A team with fewer rest days than their opponent
    gets a fatigue penalty; the opponent gets a fatigue bonus (easier fixture).
    """
    teams = {t.id: t for t in db.query(Team).all()}
    team_history = _get_team_xg_history(db)
    all_kickoffs = _get_all_kickoffs(db)

    upcoming = (
        db.query(Fixture)
        .filter(Fixture.finished == False)
        .order_by(Fixture.event, Fixture.kickoff_time)
        .all()
    )

    if not upcoming:
        return []

    # Pre-compute static scores per team
    strength_scores = {}
    form_scores = {}
    for tid, team in teams.items():
        strength_scores[tid] = _strength_score(team)
        history = team_history.get(tid, [])
        form_scores[tid] = _form_score(history)

    # For each upcoming fixture, compute relative FDR for both sides
    raw_scores = []  # (fixture_id, team_id, opponent_id, raw_score, side)

    for f in upcoming:
        ko = f.kickoff_time

        # Rest days using ALL competitions (PL + European + cups)
        h_rest = _days_since_last_match(all_kickoffs.get(f.team_h, []), ko)
        a_rest = _days_since_last_match(all_kickoffs.get(f.team_a, []), ko)

        # Relative fatigue: positive = opponent is more rested (bad for you)
        # Normalise by typical PL gap (~7 days)
        if h_rest is not None and a_rest is not None:
            h_fatigue_rel = (a_rest - h_rest) / 7.0  # positive = home more tired
            a_fatigue_rel = (h_rest - a_rest) / 7.0  # positive = away more tired
        else:
            h_fatigue_rel = 0.0
            a_fatigue_rel = 0.0

        # Clamp to reasonable range
        h_fatigue_rel = np.clip(h_fatigue_rel, -1.0, 1.0)
        a_fatigue_rel = np.clip(a_fatigue_rel, -1.0, 1.0)

        # FDR for home team = how hard is it to face away team
        # Opponent strength + opponent form + your relative fatigue
        opp_strength_h = strength_scores.get(f.team_a, 1.0)
        opp_form_h = form_scores.get(f.team_a, 0.0)

        opp_strength_a = strength_scores.get(f.team_h, 1.0)
        opp_form_a = form_scores.get(f.team_h, 0.0)

        raw_h = (
            W_STRENGTH * opp_strength_h
            + W_FORM * opp_form_h
            + W_FATIGUE * h_fatigue_rel
        )
        raw_a = (
            W_STRENGTH * opp_strength_a
            + W_FORM * opp_form_a
            + W_FATIGUE * a_fatigue_rel
        )

        raw_scores.append((f.id, f.team_h, f.team_a, raw_h, "home"))
        raw_scores.append((f.id, f.team_a, f.team_h, raw_a, "away"))

    # Percentile binning across all fixture-sides into 1-5
    all_raw = [s[3] for s in raw_scores]
    percentiles = np.percentile(all_raw, [20, 40, 60, 80])

    def to_fdr(raw: float) -> int:
        if raw <= percentiles[0]:
            return 1
        elif raw <= percentiles[1]:
            return 2
        elif raw <= percentiles[2]:
            return 3
        elif raw <= percentiles[3]:
            return 4
        return 5

    # Build results grouped by fixture
    fixture_fdr: dict[int, dict] = {}
    for fid, tid, opp_id, raw, side in raw_scores:
        if fid not in fixture_fdr:
            fixture_fdr[fid] = {}
        key = "fdr_home" if side == "home" else "fdr_away"
        raw_key = "raw_home" if side == "home" else "raw_away"
        fixture_fdr[fid][key] = to_fdr(raw)
        fixture_fdr[fid][raw_key] = round(raw, 4)

    results = []
    for f in upcoming:
        fdr = fixture_fdr.get(f.id, {})
        team_h = teams.get(f.team_h)
        team_a = teams.get(f.team_a)

        h_rest = _days_since_last_match(all_kickoffs.get(f.team_h, []), f.kickoff_time)
        a_rest = _days_since_last_match(all_kickoffs.get(f.team_a, []), f.kickoff_time)

        results.append({
            "fixture_id": f.id,
            "event": f.event,
            "kickoff_time": f.kickoff_time.isoformat() if f.kickoff_time else None,
            "team_h_id": f.team_h,
            "team_h_name": team_h.short_name if team_h else "?",
            "team_a_id": f.team_a,
            "team_a_name": team_a.short_name if team_a else "?",
            "fdr_home": fdr.get("fdr_home", 3),
            "fdr_away": fdr.get("fdr_away", 3),
            "raw_home": fdr.get("raw_home", 0),
            "raw_away": fdr.get("raw_away", 0),
            "home_rest_days": round(h_rest, 1) if h_rest is not None else None,
            "away_rest_days": round(a_rest, 1) if a_rest is not None else None,
        })

    return results


def save_fdr_to_fixtures(db: Session, results: list[dict]) -> int:
    """Persist FDR values onto fixture rows."""
    count = 0
    for r in results:
        f = db.query(Fixture).filter(Fixture.id == r["fixture_id"]).first()
        if f:
            f.fdr_home = r["fdr_home"]
            f.fdr_away = r["fdr_away"]
            count += 1
    db.commit()
    return count


def get_team_rankings(db: Session) -> list[dict]:
    """
    Return all teams ranked by combined strength, with their
    attack/defence ratings and current form.
    """
    teams = {t.id: t for t in db.query(Team).all()}
    team_history = _get_team_xg_history(db)

    rankings = []
    for tid, team in teams.items():
        strength = _strength_score(team)
        history = team_history.get(tid, [])
        form = _form_score(history)

        rankings.append({
            "team_id": tid,
            "team_name": team.name,
            "short_name": team.short_name,
            "attack_rating": round(team.attack_rating, 3) if team.attack_rating else None,
            "defence_rating": round(team.defence_rating, 3) if team.defence_rating else None,
            "strength_score": round(strength, 3),
            "form_score": round(form, 3),
            "matches_played": len(history),
        })

    rankings.sort(key=lambda r: r["strength_score"], reverse=True)
    for i, r in enumerate(rankings):
        r["rank"] = i + 1

    return rankings


def print_report(results: list[dict], rankings: list[dict]) -> None:
    print(f"\n{'='*70}")
    print(f"TEAM RANKINGS — Combined strength (attack + defence)")
    print(f"{'='*70}")
    print(f"{'#':>2} {'Team':<20} {'Atk':>6} {'Def':>6} {'Strength':>9} {'Form':>7}")
    print("-" * 55)
    for r in rankings:
        print(
            f"{r['rank']:>2} {r['short_name']:<20} "
            f"{r['attack_rating'] or 0:>6.3f} {r['defence_rating'] or 0:>6.3f} "
            f"{r['strength_score']:>9.3f} {r['form_score']:>+7.3f}"
        )

    # Group upcoming by event
    by_event: dict[int, list] = {}
    for r in results:
        by_event.setdefault(r["event"], []).append(r)

    for event in sorted(by_event.keys())[:3]:
        fixtures = by_event[event]
        print(f"\n{'='*70}")
        print(f"GW {event} — Fixture Difficulty Ratings")
        print(f"{'='*70}")
        print(f"{'Home':<8} {'FDR':>4}  vs  {'FDR':<4} {'Away':<8} {'H rest':>7} {'A rest':>7}")
        print("-" * 50)
        for f in fixtures:
            h_rest = f"{f['home_rest_days']:.0f}d" if f["home_rest_days"] is not None else "?"
            a_rest = f"{f['away_rest_days']:.0f}d" if f["away_rest_days"] is not None else "?"
            print(
                f"{f['team_h_name']:<8} {f['fdr_home']:>4}  vs  {f['fdr_away']:<4} "
                f"{f['team_a_name']:<8} {h_rest:>7} {a_rest:>7}"
            )

    print()


if __name__ == "__main__":
    db = Session(bind=engine)

    print("Computing team rankings...")
    rankings = get_team_rankings(db)

    print("Computing fixture difficulty ratings...")
    results = compute_fdr(db)

    print_report(results, rankings)

    count = save_fdr_to_fixtures(db, results)
    print(f"Saved FDR to {count} fixtures.")

    db.close()
