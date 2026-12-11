"""
Dixon-Coles team strength model fitted on xG with exponential time decay.
Estimates per-team attack and defence ratings + home advantage.

Usage:
    cd backend
    venv/Scripts/python -m analysis.team_strength
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from scipy.optimize import minimize
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.db import engine
from app.models import Team, Fixture, PlayerFixture


def get_match_xg(db: Session) -> list[dict]:
    """Aggregate player-level xG into team-level xG per finished fixture."""
    finished_fixtures = (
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

    matches = []
    for f in finished_fixtures:
        hxg = home_xg.get(f.id)
        axg = away_xg.get(f.id)
        if hxg is None or axg is None:
            continue
        matches.append({
            "fixture_id": f.id,
            "event": f.event,
            "team_h": f.team_h,
            "team_a": f.team_a,
            "xg_h": float(hxg),
            "xg_a": float(axg),
        })
    return matches


def fit_ratings(
    matches: list[dict],
    team_ids: list[int],
    half_life: float = 8.0,
) -> dict:
    """
    Fit Dixon-Coles style attack/defence ratings via MLE on xG
    with exponential time decay.

    Parameters are packed as:
        [attack_1, ..., attack_N, defence_1, ..., defence_N, home_advantage]
    """
    n_teams = len(team_ids)
    team_idx = {tid: i for i, tid in enumerate(team_ids)}
    max_event = max(m["event"] for m in matches)

    weights = np.array([
        0.5 ** ((max_event - m["event"]) / half_life) for m in matches
    ])

    def neg_log_likelihood(params):
        attacks = params[:n_teams]
        defences = params[n_teams:2 * n_teams]
        home_adv = params[2 * n_teams]

        nll = 0.0
        for i, m in enumerate(matches):
            hi = team_idx[m["team_h"]]
            ai = team_idx[m["team_a"]]

            mu_h = attacks[hi] * defences[ai] * home_adv
            mu_a = attacks[ai] * defences[hi]

            mu_h = max(mu_h, 0.01)
            mu_a = max(mu_a, 0.01)

            # Poisson log-likelihood (ignoring constant factorial term)
            ll_h = m["xg_h"] * np.log(mu_h) - mu_h
            ll_a = m["xg_a"] * np.log(mu_a) - mu_a
            nll -= weights[i] * (ll_h + ll_a)

        # Soft constraint: mean attack ≈ 1.0, mean defence ≈ 1.0
        nll += 50.0 * (np.mean(attacks) - 1.0) ** 2
        nll += 50.0 * (np.mean(defences) - 1.0) ** 2

        return nll

    x0 = np.ones(2 * n_teams + 1)
    x0[2 * n_teams] = 1.15  # typical home advantage

    bounds = [(0.1, 3.0)] * n_teams + [(0.1, 3.0)] * n_teams + [(0.5, 2.0)]

    result = minimize(neg_log_likelihood, x0, method="L-BFGS-B", bounds=bounds)

    attacks = result.x[:n_teams]
    defences = result.x[n_teams:2 * n_teams]
    home_adv = result.x[2 * n_teams]

    ratings = {}
    for tid, i in team_idx.items():
        ratings[tid] = {
            "attack": round(float(attacks[i]), 4),
            "defence": round(float(defences[i]), 4),
        }

    return {
        "ratings": ratings,
        "home_advantage": round(float(home_adv), 4),
        "converged": result.success,
        "matches_used": len(matches),
    }


def save_ratings(db: Session, ratings: dict[int, dict]) -> None:
    for tid, r in ratings.items():
        team = db.query(Team).filter(Team.id == tid).first()
        if team:
            team.attack_rating = r["attack"]
            team.defence_rating = r["defence"]
    db.commit()


def predict_fixture(
    team_h_attack: float,
    team_h_defence: float,
    team_a_attack: float,
    team_a_defence: float,
    home_advantage: float,
) -> dict:
    """Expected goals for an upcoming fixture."""
    return {
        "xg_h": round(team_h_attack * team_a_defence * home_advantage, 3),
        "xg_a": round(team_a_attack * team_h_defence, 3),
    }


def predict_team_xg(
    is_home: bool,
    own_attack: float,
    own_defence: float,
    opp_attack: float,
    opp_defence: float,
    home_advantage: float,
) -> tuple[float, float]:
    """(own team's expected goals for, expected goals against) for one fixture.

    Composes attack x defence x home advantage into the single number the
    attacking/defensive component models should actually condition on, instead
    of leaving a gradient-boosted model to rediscover the multiplicative
    interaction from opp_attack/own_attack/opp_defence/own_defence taken
    separately — which `team_strength.predict_fixture` already computes and
    which previously went unused as a feature."""
    if is_home:
        pred = predict_fixture(own_attack, own_defence, opp_attack, opp_defence, home_advantage)
        return pred["xg_h"], pred["xg_a"]
    pred = predict_fixture(opp_attack, opp_defence, own_attack, own_defence, home_advantage)
    return pred["xg_a"], pred["xg_h"]


def print_report(result: dict, teams: dict[int, str]) -> None:
    print(f"\n{'='*60}")
    print(f"TEAM STRENGTH — Dixon-Coles on xG (decay half-life: 8 GWs)")
    print(f"{'='*60}")
    print(f"Matches used:   {result['matches_used']}")
    print(f"Converged:      {result['converged']}")
    print(f"Home advantage: {result['home_advantage']}")

    sorted_attack = sorted(result["ratings"].items(), key=lambda x: x[1]["attack"], reverse=True)
    sorted_defence = sorted(result["ratings"].items(), key=lambda x: x[1]["defence"])

    print(f"\n{'Team':<20} {'Attack':>8} {'Defence':>8} {'Notes'}")
    print("-" * 52)
    for tid, r in sorted_attack:
        notes = ""
        if r["attack"] >= 1.3:
            notes = "strong attack"
        if r["defence"] <= 0.75:
            notes += (", " if notes else "") + "strong defence"
        if r["defence"] >= 1.3:
            notes += (", " if notes else "") + "leaky"
        print(f"{teams.get(tid, str(tid)):<20} {r['attack']:>8.3f} {r['defence']:>8.3f}  {notes}")


if __name__ == "__main__":
    db = Session(bind=engine)

    matches = get_match_xg(db)
    team_ids = list({m["team_h"] for m in matches} | {m["team_a"] for m in matches})
    team_ids.sort()

    result = fit_ratings(matches, team_ids, half_life=8.0)

    teams_map = {t.id: t.short_name for t in db.query(Team).all()}
    print_report(result, teams_map)

    save_ratings(db, result["ratings"])
    print(f"\nRatings saved to teams table.")

    # Preview: predict next fixture for the top-attack team
    top_tid = max(result["ratings"], key=lambda t: result["ratings"][t]["attack"])
    print(f"\nSample prediction — {teams_map[top_tid]} at home vs league average:")
    pred = predict_fixture(
        result["ratings"][top_tid]["attack"],
        result["ratings"][top_tid]["defence"],
        1.0, 1.0,
        result["home_advantage"],
    )
    print(f"  {teams_map[top_tid]} xG: {pred['xg_h']}, opponent xG: {pred['xg_a']}")

    db.close()
