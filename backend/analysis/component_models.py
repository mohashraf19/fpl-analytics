"""
Phase 4: Component models for each scoring element.
Each model predicts per-fixture expectations, composed into xP via scoring rules.

Walk-forward — for GW N, train on data from GWs < N only.

Usage:
    cd backend
    venv/Scripts/python -m analysis.component_models
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from datetime import timezone
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import Ridge
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.db import engine
from app.models import PlayerFixture, Player, Event, Fixture, Team, NonPLFixture

from analysis.scoring_rules import (
    compute_expected_points, compute_points_distribution,
    DEFENSIVE_CONTRIBUTION_THRESHOLD,
)
from analysis.fixture_difficulty import W_STRENGTH, W_FORM, W_FATIGUE, _strength_score
from analysis.team_strength import fit_ratings, predict_team_xg

ROLLING_WINDOW = 5       # availability/form signals (minutes, starts, CS, cards)
ROLLING_WINDOW_LONG = 10  # rare events (goals, assists, bonus, xG, xA, saves)
SIGNAL_RISER_WINDOW = 4  # window for riser score (recent vs baseline)
SIGNAL_MOMENTUM_WINDOW = 4  # window for team momentum

# --- Per-90 rate shrinkage (empirical Bayes) --------------------------------
# Raw per-90 rates are garbage for low-minute players: a goal in a 10-min cameo
# reads as 9 xG/90. In training, cameo rows dominate the high-xg_per90 region
# (66% of rows with xg_per90>=0.5 are <45-min cameos scoring ~0), so a tree
# learns "high xg_per90 -> ~0 goals" and drags nailed elites (Haaland: 0.665
# xG/90, 0.85 g/90) down into the same leaf. Shrink each rate toward its
# position prior with minutes as the sample size: cameos collapse to the prior,
# high-minute players keep their rate. prior90 values are the minutes-weighted
# population per-90 by position, measured from PlayerFixture.
SHRINK_K = 360  # pseudo-minutes of prior; ~4 full matches. Tune via walk-forward.
_RATE_PRIORS90 = {
    "goals":   {1: 0.00, 2: 0.041, 3: 0.157, 4: 0.396},
    "xg":      {1: 0.00, 2: 0.060, 3: 0.168, 4: 0.440},
    "assists": {1: 0.004, 2: 0.066, 3: 0.164, 4: 0.175},
    "xa":      {1: 0.002, 2: 0.057, 3: 0.128, 4: 0.062},
}


def _shrink_rate90(stat_sum: float, mins_sum: float, prior90: float,
                   k: float = SHRINK_K) -> float:
    """Empirical-Bayes per-90 rate: pull the observed rate toward prior90 with
    weight set by minutes. k pseudo-minutes carry the prior; real minutes carry
    the observation. mins_sum=0 -> exactly the prior."""
    return (stat_sum + k * prior90 / 90.0) * 90.0 / (mins_sum + k)


def _build_walkforward_team_ratings(match_xg: list[dict], team_ids: list[int],
                                     max_event: int) -> dict[int, dict]:
    """Pre-compute team ratings at each GW using only prior data.
    Returns {event: {"teams": {team_id: {"attack", "defence"}}, "home_advantage": float}}."""
    ratings_cache = {}
    events = sorted(set(m["event"] for m in match_xg))

    for ev in events:
        if ev < 2:
            continue
        prior_matches = [m for m in match_xg if m["event"] < ev]
        if len(prior_matches) < 10:
            continue
        prior_tids = list(set(m["team_h"] for m in prior_matches) | set(m["team_a"] for m in prior_matches))
        result = fit_ratings(prior_matches, prior_tids, half_life=8.0)
        ratings_cache[ev] = {"teams": result["ratings"], "home_advantage": result["home_advantage"]}

    return ratings_cache


def _build_team_match_history(db: Session, fixtures: dict[int, Fixture]) -> dict[int, list[dict]]:
    """Build per-team chronological match history from player_fixtures (for form/fatigue)."""
    from sqlalchemy import func as sqlfunc

    home_xg = dict(
        db.query(PlayerFixture.fixture_id, sqlfunc.sum(PlayerFixture.expected_goals))
        .filter(PlayerFixture.was_home == True)
        .group_by(PlayerFixture.fixture_id)
        .all()
    )
    away_xg = dict(
        db.query(PlayerFixture.fixture_id, sqlfunc.sum(PlayerFixture.expected_goals))
        .filter(PlayerFixture.was_home == False)
        .group_by(PlayerFixture.fixture_id)
        .all()
    )

    team_history: dict[int, list[dict]] = {}
    for fid, f in fixtures.items():
        if not f.finished:
            continue
        hxg = home_xg.get(fid)
        axg = away_xg.get(fid)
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


def _opp_form_at_event(history: list[dict], event: int, window: int = 5) -> float:
    """Opponent form score using only matches before `event` (walk-forward safe)."""
    prior = [m for m in history if m["event"] < event]
    if len(prior) < window + 2:
        return 0.0
    recent = prior[-window:]
    season_xgf = np.mean([m["xg_for"] for m in prior])
    season_xga = np.mean([m["xg_against"] for m in prior])
    recent_xgf = np.mean([m["xg_for"] for m in recent])
    recent_xga = np.mean([m["xg_against"] for m in recent])
    return (recent_xgf - season_xgf) + (season_xga - recent_xga)


def _team_momentum_at_event(history: list[dict], event: int,
                             window: int = SIGNAL_MOMENTUM_WINDOW) -> dict:
    """Team attack/defence momentum using only matches before `event`."""
    prior = [m for m in history if m["event"] < event]
    if len(prior) < window + 2:
        return {"attack_momentum": 0.0, "defence_momentum": 0.0}
    recent = prior[-window:]
    season_xgf = np.mean([m["xg_for"] for m in prior])
    season_xga = np.mean([m["xg_against"] for m in prior])
    recent_xgf = np.mean([m["xg_for"] for m in recent])
    recent_xga = np.mean([m["xg_against"] for m in recent])
    return {
        "attack_momentum": recent_xgf - season_xgf,
        "defence_momentum": season_xga - recent_xga,  # positive = conceding less
    }


def _player_overperformance(played_apps: list) -> float:
    """Goals+assists vs xG+xA per 90, from played appearances only."""
    if not played_apps:
        return 0.0
    total_mins = sum(a.minutes for a in played_apps)
    if total_mins == 0:
        return 0.0
    p90 = total_mins / 90.0
    actual_g = sum(a.goals_scored for a in played_apps)
    actual_a = sum(a.assists for a in played_apps)
    xg = sum(float(a.expected_goals or 0) for a in played_apps)
    xa = sum(float(a.expected_assists or 0) for a in played_apps)
    return ((actual_g - xg) + (actual_a - xa)) / p90


def _player_riser_score(prior: list, window: int = SIGNAL_RISER_WINDOW) -> float:
    """Composite riser score: minutes + starts + xGI trend vs baseline."""
    if len(prior) < window + 2:
        return 0.0
    recent = prior[-window:]
    earlier = prior[:-window]
    if not earlier:
        return 0.0
    minutes_delta = np.mean([a.minutes for a in recent]) - np.mean([a.minutes for a in earlier])
    recent_sr = np.mean([1.0 if a.starts > 0 else 0.0 for a in recent])
    baseline_sr = np.mean([1.0 if a.starts > 0 else 0.0 for a in earlier])
    recent_played = [a for a in recent if a.minutes > 0]
    earlier_played = [a for a in earlier if a.minutes > 0]
    recent_xgi = np.mean([float(a.expected_goal_involvements or 0) for a in recent_played]) if recent_played else 0.0
    baseline_xgi = np.mean([float(a.expected_goal_involvements or 0) for a in earlier_played]) if earlier_played else 0.0
    return (minutes_delta / 90.0) * 0.4 + (recent_sr - baseline_sr) * 0.3 + (recent_xgi - baseline_xgi) * 0.3


def _build_all_kickoffs(db: Session, fixtures: dict[int, Fixture]) -> dict[int, list]:
    """Build per-team chronological list of ALL match kickoffs (PL + European + cups).
    Returns {team_id: [datetime, ...]} sorted ascending."""
    kickoffs: dict[int, list] = {}

    # PL fixtures
    for f in fixtures.values():
        if f.kickoff_time is None:
            continue
        kickoffs.setdefault(f.team_h, []).append(f.kickoff_time)
        kickoffs.setdefault(f.team_a, []).append(f.kickoff_time)

    # Non-PL fixtures (European + cups)
    try:
        non_pl = db.query(NonPLFixture).all()
        for npf in non_pl:
            if npf.kickoff_time is not None:
                kickoffs.setdefault(npf.team_id, []).append(npf.kickoff_time)
    except Exception:
        pass  # table may not exist yet

    for tid in kickoffs:
        kickoffs[tid].sort()

    return kickoffs


def _relative_fatigue_at_fixture(
    own_kickoffs: list, opp_kickoffs: list,
    kickoff
) -> float:
    """Rest-day differential using ALL competitions (PL + European + cups).
    Walk-forward safe — only uses kickoffs strictly before this fixture."""
    if kickoff is None:
        return 0.0

    from datetime import timezone
    if hasattr(kickoff, 'tzinfo') and kickoff.tzinfo:
        ref = kickoff
    else:
        ref = kickoff.replace(tzinfo=timezone.utc) if kickoff else None

    def _last_before(kos, ref_time):
        prior = []
        for ko in kos:
            ko_aware = ko
            if hasattr(ko, 'tzinfo') and ko.tzinfo is None:
                ko_aware = ko.replace(tzinfo=timezone.utc)
            if ko_aware < ref_time:
                prior.append(ko_aware)
        return max(prior) if prior else None

    own_last = _last_before(own_kickoffs, ref)
    opp_last = _last_before(opp_kickoffs, ref)

    if own_last is None or opp_last is None:
        return 0.0

    own_rest = (ref - own_last).total_seconds() / 86400.0
    opp_rest = (ref - opp_last).total_seconds() / 86400.0
    return np.clip((opp_rest - own_rest) / 7.0, -1.0, 1.0)


def _congestion_at_fixture(team_kickoffs: list, fixture_kickoff) -> dict:
    """Days since last match and matches in last 14 days, walk-forward safe."""
    from datetime import timedelta
    if fixture_kickoff is None or not team_kickoffs:
        return {"days_since_last": 7.0, "matches_14d": 2.0, "is_midweek": 0.0}

    if hasattr(fixture_kickoff, 'tzinfo') and fixture_kickoff.tzinfo is None:
        fixture_kickoff = fixture_kickoff.replace(tzinfo=timezone.utc)

    prior = []
    for ko in team_kickoffs:
        ko_aware = ko.replace(tzinfo=timezone.utc) if hasattr(ko, 'tzinfo') and ko.tzinfo is None else ko
        if ko_aware < fixture_kickoff:
            prior.append(ko_aware)

    if not prior:
        return {"days_since_last": 7.0, "matches_14d": 2.0, "is_midweek": 0.0}

    days_since = (fixture_kickoff - max(prior)).total_seconds() / 86400.0
    cutoff_14d = fixture_kickoff - timedelta(days=14)
    matches_14d = sum(1 for ko in prior if ko >= cutoff_14d)
    is_midweek = 1.0 if fixture_kickoff.weekday() < 5 else 0.0

    return {
        "days_since_last": min(days_since, 21.0),
        "matches_14d": float(matches_14d),
        "is_midweek": is_midweek,
    }


def _rotation_at_fixture(
    player, team_players: list, player_appearances: dict[int, list], current_event: int,
) -> dict:
    """Competition pressure at this player's position."""
    pos = player.element_type
    competitors = [p for p in team_players if p.element_type == pos and p.id != player.id]

    if not competitors:
        return {"pos_competitors": 0.0, "competitor_avg_mins": 0.0, "mins_share": 1.0}

    competitor_mins = []
    for comp in competitors:
        comp_apps = player_appearances.get(comp.id, [])
        recent = [a for a in comp_apps if a.event < current_event][-ROLLING_WINDOW:]
        if recent:
            competitor_mins.append(np.mean([a.minutes for a in recent]))

    own_apps = player_appearances.get(player.id, [])
    own_recent = [a for a in own_apps if a.event < current_event][-ROLLING_WINDOW:]
    player_recent_mins = np.mean([a.minutes for a in own_recent]) if own_recent else 0.0

    total_mins = player_recent_mins + sum(competitor_mins)
    mins_share = player_recent_mins / max(total_mins, 1.0)

    return {
        "pos_competitors": float(len(competitors)),
        "competitor_avg_mins": np.mean(competitor_mins) if competitor_mins else 0.0,
        "mins_share": mins_share,
    }


def build_feature_rows(db: Session) -> list[dict]:
    """Build per-player-per-fixture feature rows with walk-forward rolling stats."""
    all_pf = (
        db.query(PlayerFixture)
        .order_by(PlayerFixture.player_id, PlayerFixture.event)
        .all()
    )
    players = {p.id: p for p in db.query(Player).all()}
    teams = {t.id: t for t in db.query(Team).all()}
    fixtures = {f.id: f for f in db.query(Fixture).all()}
    team_history = _build_team_match_history(db, fixtures)

    # Walk-forward team strength ratings
    from analysis.team_strength import get_match_xg
    match_xg = get_match_xg(db)
    all_team_ids = list(set(m["team_h"] for m in match_xg) | set(m["team_a"] for m in match_xg))
    max_ev = max((m["event"] for m in match_xg), default=1)
    wf_ratings = _build_walkforward_team_ratings(match_xg, all_team_ids, max_ev)
    all_kickoffs = _build_all_kickoffs(db, fixtures)

    # Group players by team for rotation features
    team_players: dict[int, list] = {}
    for p in players.values():
        team_players.setdefault(p.team, []).append(p)

    max_gw = (
        db.query(Event.id)
        .filter(Event.finished == True, Event.data_checked == True)
        .order_by(Event.id.desc())
        .first()
    )
    if not max_gw:
        return []
    max_gw = max_gw[0]

    by_player: dict[int, list] = {}
    for row in all_pf:
        by_player.setdefault(row.player_id, []).append(row)

    rows = []
    for pid, appearances in by_player.items():
        appearances.sort(key=lambda a: a.event)
        player = players.get(pid)
        if not player:
            continue

        for i, app in enumerate(appearances):
            if app.event < 2 or app.event > max_gw:
                continue

            prior = [a for a in appearances[:i] if a.event < app.event]
            if not prior:
                continue

            recent = prior[-ROLLING_WINDOW:]
            recent_long = prior[-ROLLING_WINDOW_LONG:]
            played = [a for a in recent if a.minutes > 0]
            played_long = [a for a in recent_long if a.minutes > 0]

            fixture = fixtures.get(app.fixture_id)
            if not fixture:
                continue

            opp_team_id = fixture.team_a if app.was_home else fixture.team_h
            own_team_id = fixture.team_h if app.was_home else fixture.team_a
            opp_team = teams.get(opp_team_id)
            own_team = teams.get(own_team_id)

            # Walk-forward team ratings (use only data before this GW).
            # Fall back to a NEUTRAL 1.0, never to Team.*_rating — those are a
            # full-season fit and would leak end-of-season info into early GWs.
            gw_ratings = wf_ratings.get(app.event, {})
            gw_teams = gw_ratings.get("teams", {})
            home_adv = gw_ratings.get("home_advantage", 1.15)
            opp_r = gw_teams.get(opp_team_id, {})
            own_r = gw_teams.get(own_team_id, {})
            opp_attack = opp_r.get("attack", 1.0)
            opp_defence = opp_r.get("defence", 1.0)
            own_attack = own_r.get("attack", 1.0)
            own_defence = own_r.get("defence", 1.0)
            team_xgf, team_xga = predict_team_xg(
                bool(app.was_home), own_attack, own_defence, opp_attack, opp_defence, home_adv
            )

            opp_hist = team_history.get(opp_team_id, [])
            own_hist = team_history.get(own_team_id, [])
            opp_form = _opp_form_at_event(opp_hist, app.event)
            rel_fatigue = _relative_fatigue_at_fixture(
                all_kickoffs.get(own_team_id, []),
                all_kickoffs.get(opp_team_id, []),
                fixture.kickoff_time,
            )
            opp_strength = _strength_score(opp_team) if opp_team else 1.0
            fdr_raw = (
                W_STRENGTH * opp_strength
                + W_FORM * opp_form
                + W_FATIGUE * rel_fatigue
            )

            # Derived signals (walk-forward safe — only prior data)
            own_mom = _team_momentum_at_event(own_hist, app.event)
            opp_mom = _team_momentum_at_event(opp_hist, app.event)
            overperf = _player_overperformance(played_long)
            riser = _player_riser_score(prior)

            # Long window for rare events (goals, assists, xG, xA, bonus, saves)
            mins_long = [a.minutes for a in played_long]
            per90_long = lambda vals: np.sum(vals) / max(np.sum(mins_long), 1) * 90
            # Short window for availability/form signals
            mins_short = [a.minutes for a in played]
            per90_short = lambda vals: np.sum(vals) / max(np.sum(mins_short), 1) * 90
            # Minutes-shrunk attacking rates (see _shrink_rate90). Used for the
            # per90 features AND the derived interaction terms, so both train and
            # serve see the same cameo-robust rate.
            _et = player.element_type
            _ml = np.sum(mins_long)
            _shr = lambda vals, key: _shrink_rate90(np.sum(vals), _ml, _RATE_PRIORS90[key].get(_et, 0.0))
            g90_s = _shr([a.goals_scored for a in played_long], "goals")
            a90_s = _shr([a.assists for a in played_long], "assists")
            xg90_s = _shr([float(a.expected_goals or 0) for a in played_long], "xg")
            xa90_s = _shr([float(a.expected_assists or 0) for a in played_long], "xa")

            # Congestion features
            congestion = _congestion_at_fixture(
                all_kickoffs.get(own_team_id, []), fixture.kickoff_time
            )
            # Rotation features
            rotation = _rotation_at_fixture(
                player, team_players.get(player.team, []), by_player, app.event
            )
            # Sub rate and minutes consistency
            sub_rate = np.mean([
                1.0 if a.minutes > 0 and a.starts == 0 else 0.0 for a in recent
            ])
            mins_std = float(np.std([a.minutes for a in recent])) if len(recent) > 1 else 0.0

            # Two-stage minutes features
            cop = player.chance_of_playing_next_round
            cop_feature = float(cop) if cop is not None else 100.0
            status_map = {"a": 1.0, "d": 0.5, "n": 0.25, "i": 0.0, "s": 0.0, "u": 0.0}
            status_feature = status_map.get(player.status, 0.5)
            played_rate = np.mean([1.0 if a.minutes > 0 else 0.0 for a in recent])
            n_prior_feat = min(len(prior), ROLLING_WINDOW)
            if len(recent) >= 3:
                minutes_trend = float(np.polyfit(
                    np.arange(len(recent)), np.array([a.minutes for a in recent]), 1
                )[0])
            else:
                minutes_trend = 0.0

            # Classification target
            if app.minutes == 0:
                minutes_class = 0
            elif app.starts > 0:
                minutes_class = 2
            else:
                minutes_class = 1

            _sm = lambda vals, default=0.0: float(np.mean(vals)) if vals else default

            row = {
                "player_id": pid,
                "event": app.event,
                "fixture_id": app.fixture_id,
                "element_type": player.element_type,
                "is_home": 1.0 if app.was_home else 0.0,
                # Long window: rare/attacking stats
                "goals_per90": g90_s,
                "assists_per90": a90_s,
                "xg_per90": xg90_s,
                "xa_per90": xa90_s,
                "saves_per90": per90_long([a.saves for a in played_long]),
                "threat_per90": per90_long([float(a.threat or 0) for a in played_long]),
                "creativity_per90": per90_long([float(a.creativity or 0) for a in played_long]),
                "influence_per90": per90_long([float(a.influence or 0) for a in played_long]),
                "bonus_per_app": _sm([a.bonus for a in played_long]),
                "bps_per90": per90_long([a.bps for a in played_long]),
                "og_per_app": _sm([a.own_goals for a in played_long]),
                "pen_save_per_app": _sm([a.penalties_saved for a in played_long]),
                "pen_miss_per_app": _sm([a.penalties_missed for a in played_long]),
                "pts_per_app": _sm([a.total_points for a in played_long]),
                # Short window: availability/defensive/form signals
                "cs_rate": _sm([1.0 if a.clean_sheets > 0 else 0.0 for a in played]),
                "gc_per90": per90_short([a.goals_conceded for a in played]),
                "yc_per_app": _sm([a.yellow_cards for a in played]),
                "rc_per_app": _sm([a.red_cards for a in played]),
                "defcon_rate": _sm([
                    1.0 if a.defensive_contribution >= DEFENSIVE_CONTRIBUTION_THRESHOLD[player.element_type] else 0.0
                    for a in played
                ]),
                "avg_minutes": np.mean([a.minutes for a in recent]),
                "start_rate": np.mean([1.0 if a.starts > 0 else 0.0 for a in recent]),
                # Two-stage minutes model features
                "cop": cop_feature,
                "status": status_feature,
                "played_rate": played_rate,
                "n_prior": float(n_prior_feat),
                "minutes_trend": minutes_trend,
                # Team strength context
                "opp_attack": opp_attack,
                "opp_defence": opp_defence,
                "own_attack": own_attack,
                "own_defence": own_defence,
                # Composed Dixon-Coles expectation for THIS fixture (attack x
                # defence x home advantage) — the number the attacking/defensive
                # models should condition on directly, rather than re-deriving
                # the interaction from the four raw ratings above.
                "team_xgf": team_xgf,
                "team_xga": team_xga,
                # FDR context (form + fatigue + composite)
                "opp_form": opp_form,
                "relative_fatigue": rel_fatigue,
                "fdr_raw": fdr_raw,
                "n_played": len(played),
                # Minutes model features
                "sub_rate": sub_rate,
                "mins_std": mins_std,
                "days_since_last": congestion["days_since_last"],
                "matches_14d": congestion["matches_14d"],
                "is_midweek": congestion["is_midweek"],
                "pos_competitors": rotation["pos_competitors"],
                "competitor_avg_mins": rotation["competitor_avg_mins"],
                "mins_share": rotation["mins_share"],
                # Interaction features (hauler signal) — shrunk attacking rates
                "xg_x_opp_weakness": xg90_s * (1.0 / max(opp_defence, 0.3)),
                "xa_x_own_attack": xa90_s * own_attack,
                "goal_threat_home": (g90_s + xg90_s) * (1.0 if app.was_home else 0.0),
                "involvement_per90": xg90_s + xa90_s,
                "cs_x_opp_weakness": _sm([1.0 if a.clean_sheets > 0 else 0.0 for a in played]) * (1.0 / max(opp_attack, 0.3)),
                "defence_home": own_defence * (1.0 if app.was_home else 0.0),
                "opp_attack_form": opp_attack * opp_form,
                "bonus_x_bps": _sm([a.bonus for a in played_long]) * per90_long([a.bps for a in played_long]),
                # Set-piece features
                "is_pen_taker": 1.0 if player.penalties_order and player.penalties_order <= 2 else 0.0,
                "is_set_piece_taker": 1.0 if (player.direct_freekicks_order and player.direct_freekicks_order <= 2) or (player.corners_and_indirect_freekicks_order and player.corners_and_indirect_freekicks_order <= 2) else 0.0,
                # Derived signals (Phase 5)
                "own_attack_momentum": own_mom["attack_momentum"],
                "own_defence_momentum": own_mom["defence_momentum"],
                "opp_attack_momentum": opp_mom["attack_momentum"],
                "opp_defence_momentum": opp_mom["defence_momentum"],
                "overperformance_p90": overperf,
                "riser_score": riser,
                # Actuals (targets)
                "minutes_class": minutes_class,
                "actual_minutes": app.minutes,
                "actual_goals": app.goals_scored,
                "actual_assists": app.assists,
                "actual_cs": 1 if app.clean_sheets > 0 else 0,
                "actual_gc": app.goals_conceded,
                "actual_saves": app.saves,
                "actual_bonus": app.bonus,
                "actual_yc": app.yellow_cards,
                "actual_rc": app.red_cards,
                "actual_og": app.own_goals,
                "actual_pen_save": app.penalties_saved,
                "actual_pen_miss": app.penalties_missed,
                "actual_defcon": 1 if app.defensive_contribution >= DEFENSIVE_CONTRIBUTION_THRESHOLD[player.element_type] else 0,
                "actual_points": app.total_points,
            }
            rows.append(row)

    return rows


def build_next_gw_features(db: Session, horizon: int = 1) -> list[dict]:
    """Build feature rows for upcoming GW(s), using rolling stats from
    completed matches but opponent/fixture context from the upcoming fixture(s).
    horizon=1 is next GW only, horizon=N gives next N GWs."""
    all_pf = (
        db.query(PlayerFixture)
        .order_by(PlayerFixture.player_id, PlayerFixture.event)
        .all()
    )
    players = {p.id: p for p in db.query(Player).all()}
    teams = {t.id: t for t in db.query(Team).all()}
    fixtures = {f.id: f for f in db.query(Fixture).all()}
    team_history = _build_team_match_history(db, fixtures)
    all_kickoffs = _build_all_kickoffs(db, fixtures)

    # Compute latest team ratings from all finished data
    from analysis.team_strength import get_match_xg, fit_ratings
    match_xg = get_match_xg(db)
    if match_xg:
        all_team_ids = list(set(m["team_h"] for m in match_xg) | set(m["team_a"] for m in match_xg))
        latest_result = fit_ratings(match_xg, all_team_ids, half_life=8.0)
        latest_ratings = latest_result["ratings"]
        latest_home_advantage = latest_result["home_advantage"]
    else:
        latest_ratings = {}
        latest_home_advantage = 1.15

    team_players_map: dict[int, list] = {}
    for p in players.values():
        team_players_map.setdefault(p.team, []).append(p)

    max_gw_row = (
        db.query(Event.id)
        .filter(Event.finished == True, Event.data_checked == True)
        .order_by(Event.id.desc())
        .first()
    )
    if not max_gw_row:
        return []
    max_gw = max_gw_row[0]
    next_gw = max_gw + 1

    # Find upcoming fixtures across the horizon
    gw_range = list(range(next_gw, next_gw + horizon))
    upcoming = [f for f in fixtures.values() if f.event in gw_range and not f.finished]
    if not upcoming:
        upcoming = [f for f in fixtures.values() if f.event == max_gw and not f.finished]
        if not upcoming:
            return []
        next_gw = max_gw
        gw_range = [max_gw]

    # Map: team_id -> list of upcoming fixtures with GW (handles DGWs + multi-GW)
    team_fixtures: dict[int, list] = {}
    for f in upcoming:
        team_fixtures.setdefault(f.team_h, []).append((f, True))
        team_fixtures.setdefault(f.team_a, []).append((f, False))

    # Build rolling stats per player from completed matches
    by_player: dict[int, list] = {}
    for row in all_pf:
        by_player.setdefault(row.player_id, []).append(row)

    rows = []
    for pid, appearances in by_player.items():
        appearances.sort(key=lambda a: a.event)
        player = players.get(pid)
        if not player:
            continue

        # Only players with recent data
        prior = [a for a in appearances if a.event <= max_gw]
        if not prior:
            continue

        recent = prior[-ROLLING_WINDOW:]
        recent_long = prior[-ROLLING_WINDOW_LONG:]
        played = [a for a in recent if a.minutes > 0]
        played_long = [a for a in recent_long if a.minutes > 0]

        # Player's team — get upcoming fixtures for this team
        player_team = player.team
        player_fixtures = team_fixtures.get(player_team, [])
        if not player_fixtures:
            continue

        mins_long = [a.minutes for a in played_long]
        per90_long = lambda vals: np.sum(vals) / max(np.sum(mins_long), 1) * 90
        mins_short = [a.minutes for a in played]
        per90_short = lambda vals: np.sum(vals) / max(np.sum(mins_short), 1) * 90
        _sm = lambda vals, default=0.0: float(np.mean(vals)) if vals else default
        # Minutes-shrunk attacking rates — must match build_feature_rows exactly.
        _et = player.element_type
        _ml = np.sum(mins_long)
        _shr = lambda vals, key: _shrink_rate90(np.sum(vals), _ml, _RATE_PRIORS90[key].get(_et, 0.0))
        g90_s = _shr([a.goals_scored for a in played_long], "goals")
        a90_s = _shr([a.assists for a in played_long], "assists")
        xg90_s = _shr([float(a.expected_goals or 0) for a in played_long], "xg")
        xa90_s = _shr([float(a.expected_assists or 0) for a in played_long], "xa")

        # Two-stage minutes features
        cop = player.chance_of_playing_next_round
        cop_feature = float(cop) if cop is not None else 100.0
        status_map = {"a": 1.0, "d": 0.5, "n": 0.25, "i": 0.0, "s": 0.0, "u": 0.0}
        status_feature = status_map.get(player.status, 0.5)
        played_rate = np.mean([1.0 if a.minutes > 0 else 0.0 for a in recent])
        n_prior_feat = min(len(prior), ROLLING_WINDOW)
        if len(recent) >= 3:
            minutes_trend = float(np.polyfit(
                np.arange(len(recent)), np.array([a.minutes for a in recent]), 1
            )[0])
        else:
            minutes_trend = 0.0

        # Rolling stats (same for all upcoming fixtures)
        rolling = {
            # Long window: rare/attacking stats (minutes-shrunk)
            "goals_per90": g90_s,
            "assists_per90": a90_s,
            "xg_per90": xg90_s,
            "xa_per90": xa90_s,
            "saves_per90": per90_long([a.saves for a in played_long]),
            "threat_per90": per90_long([float(a.threat or 0) for a in played_long]),
            "creativity_per90": per90_long([float(a.creativity or 0) for a in played_long]),
            "influence_per90": per90_long([float(a.influence or 0) for a in played_long]),
            "bonus_per_app": _sm([a.bonus for a in played_long]),
            "bps_per90": per90_long([a.bps for a in played_long]),
            "og_per_app": _sm([a.own_goals for a in played_long]),
            "pen_save_per_app": _sm([a.penalties_saved for a in played_long]),
            "pen_miss_per_app": _sm([a.penalties_missed for a in played_long]),
            "pts_per_app": _sm([a.total_points for a in played_long]),
            # Short window: availability/defensive/form signals
            "cs_rate": _sm([1.0 if a.clean_sheets > 0 else 0.0 for a in played]),
            "gc_per90": per90_short([a.goals_conceded for a in played]),
            "yc_per_app": _sm([a.yellow_cards for a in played]),
            "rc_per_app": _sm([a.red_cards for a in played]),
            "defcon_rate": _sm([
                1.0 if a.defensive_contribution >= DEFENSIVE_CONTRIBUTION_THRESHOLD[player.element_type] else 0.0
                for a in played
            ]),
            "avg_minutes": np.mean([a.minutes for a in recent]),
            "start_rate": np.mean([1.0 if a.starts > 0 else 0.0 for a in recent]),
            "n_played": len(played),
            # Two-stage minutes model features
            "cop": cop_feature,
            "status": status_feature,
            "played_rate": played_rate,
            "n_prior": float(n_prior_feat),
            "minutes_trend": minutes_trend,
            # Minutes model features (fixture-independent)
            "sub_rate": np.mean([
                1.0 if a.minutes > 0 and a.starts == 0 else 0.0 for a in recent
            ]),
            "mins_std": float(np.std([a.minutes for a in recent])) if len(recent) > 1 else 0.0,
            # Derived signals (player-level, fixture-independent)
            "overperformance_p90": _player_overperformance(played_long),
            "riser_score": _player_riser_score(prior),
        }

        # Rotation features (same for all fixtures)
        rotation = _rotation_at_fixture(
            player, team_players_map.get(player.team, []), by_player, next_gw
        )
        rolling["pos_competitors"] = rotation["pos_competitors"]
        rolling["competitor_avg_mins"] = rotation["competitor_avg_mins"]
        rolling["mins_share"] = rotation["mins_share"]

        for fixture, is_home in player_fixtures:
            opp_team_id = fixture.team_a if is_home else fixture.team_h
            own_team_id = fixture.team_h if is_home else fixture.team_a
            opp_team = teams.get(opp_team_id)
            own_team = teams.get(own_team_id)

            opp_r = latest_ratings.get(opp_team_id, {})
            own_r = latest_ratings.get(own_team_id, {})
            opp_attack = opp_r.get("attack", opp_team.attack_rating if opp_team and opp_team.attack_rating else 1.0)
            opp_defence = opp_r.get("defence", opp_team.defence_rating if opp_team and opp_team.defence_rating else 1.0)
            own_attack = own_r.get("attack", own_team.attack_rating if own_team and own_team.attack_rating else 1.0)
            own_defence = own_r.get("defence", own_team.defence_rating if own_team and own_team.defence_rating else 1.0)
            team_xgf, team_xga = predict_team_xg(
                is_home, own_attack, own_defence, opp_attack, opp_defence, latest_home_advantage
            )

            opp_hist = team_history.get(opp_team_id, [])
            own_hist = team_history.get(own_team_id, [])
            opp_form = _opp_form_at_event(opp_hist, fixture.event or next_gw)
            rel_fatigue = _relative_fatigue_at_fixture(
                all_kickoffs.get(own_team_id, []),
                all_kickoffs.get(opp_team_id, []),
                fixture.kickoff_time,
            )
            opp_strength = _strength_score(opp_team) if opp_team else 1.0
            fdr_raw = (
                W_STRENGTH * opp_strength
                + W_FORM * opp_form
                + W_FATIGUE * rel_fatigue
            )

            # Derived signals (team-level, fixture-specific)
            own_mom = _team_momentum_at_event(own_hist, fixture.event or next_gw)
            opp_mom = _team_momentum_at_event(opp_hist, fixture.event or next_gw)

            # Congestion features (fixture-specific)
            congestion = _congestion_at_fixture(
                all_kickoffs.get(own_team_id, []), fixture.kickoff_time
            )

            xg90 = rolling["xg_per90"]
            xa90 = rolling["xa_per90"]
            g90 = rolling["goals_per90"]
            cs = rolling["cs_rate"]
            bonus = rolling["bonus_per_app"]
            bps90 = rolling["bps_per90"]

            row = {
                "player_id": pid,
                "event": fixture.event,
                "fixture_id": fixture.id,
                "element_type": player.element_type,
                "is_home": 1.0 if is_home else 0.0,
                **rolling,
                "opp_attack": opp_attack,
                "opp_defence": opp_defence,
                "own_attack": own_attack,
                "own_defence": own_defence,
                "team_xgf": team_xgf,
                "team_xga": team_xga,
                "opp_form": opp_form,
                "relative_fatigue": rel_fatigue,
                "fdr_raw": fdr_raw,
                "days_since_last": congestion["days_since_last"],
                "matches_14d": congestion["matches_14d"],
                "is_midweek": congestion["is_midweek"],
                # Interaction features
                "xg_x_opp_weakness": xg90 * (1.0 / max(opp_defence, 0.3)),
                "xa_x_own_attack": xa90 * own_attack,
                "goal_threat_home": (g90 + xg90) * (1.0 if is_home else 0.0),
                "involvement_per90": xg90 + xa90,
                "cs_x_opp_weakness": cs * (1.0 / max(opp_attack, 0.3)),
                "defence_home": own_defence * (1.0 if is_home else 0.0),
                "opp_attack_form": opp_attack * opp_form,
                "bonus_x_bps": bonus * bps90,
                # Set-piece features
                "is_pen_taker": 1.0 if player.penalties_order and player.penalties_order <= 2 else 0.0,
                "is_set_piece_taker": 1.0 if (player.direct_freekicks_order and player.direct_freekicks_order <= 2) or (player.corners_and_indirect_freekicks_order and player.corners_and_indirect_freekicks_order <= 2) else 0.0,
                # Derived signals (Phase 5)
                "own_attack_momentum": own_mom["attack_momentum"],
                "own_defence_momentum": own_mom["defence_momentum"],
                "opp_attack_momentum": opp_mom["attack_momentum"],
                "opp_defence_momentum": opp_mom["defence_momentum"],
                # overperformance_p90 and riser_score come from **rolling
                # Opponent info for display
                "opponent": opp_team.short_name if opp_team else "?",
                "opponent_id": opp_team_id,
            }
            rows.append(row)

    return rows


# Feature sets per component — different components use different signals
# LEAK NOTE: `cop`, `status`, `is_pen_taker` and `is_set_piece_taker` are all
# read from the CURRENT Player row and stamped onto every historical feature row.
# There is no point-in-time history for them in the DB, so including them in any
# training feature list leaks present-day state backwards (a player injured today
# gets status=0.0 on a GW3 row where he played 90 minutes).
#
# They remain in the row dict because build_next_gw_features() produces genuinely
# current values for UPCOMING fixtures. Availability is applied there as an
# explicit post-hoc multiplier (see apply_availability) rather than learned —
# which is also what CLAUDE.md asks for: xP must stay correctable when we hold
# information the model lacks (confirmed suspension, press-conference hint).
#
# To use them as features properly, snapshot them per-GW at sync time.

MINUTES_FEATURES = [
    "avg_minutes", "start_rate", "element_type", "is_home",
    "sub_rate", "mins_std", "days_since_last", "matches_14d", "is_midweek",
    "pos_competitors", "competitor_avg_mins", "mins_share",
    "played_rate", "n_prior", "minutes_trend",
    "riser_score",
]

GOALS_FEATURES = [
    "xg_per90", "goals_per90", "avg_minutes", "opp_defence",
    "own_attack", "team_xgf", "is_home", "element_type",
    "opp_form", "relative_fatigue",
    "xg_x_opp_weakness", "goal_threat_home", "involvement_per90",
    "own_attack_momentum", "opp_defence_momentum",
    # overperformance_p90 removed (v7): goals-above-xG is finishing variance,
    # not predictive this early in the season. It only inflated overperformers
    # (McBurnie) without helping RMSE/Spearman. Lean on xg_per90 instead.
    "threat_per90",  # Opta shot/goal threat — within-starter quality signal
]

ASSISTS_FEATURES = [
    "xa_per90", "assists_per90", "avg_minutes", "opp_defence",
    "own_attack", "team_xgf", "is_home", "element_type",
    "opp_form", "relative_fatigue",
    "xa_x_own_attack", "involvement_per90",
    "own_attack_momentum", "opp_defence_momentum",  # overperformance_p90 removed v7 (see GOALS_FEATURES)
    "creativity_per90",  # Opta chance creation — within-starter quality signal
]

CS_FEATURES = [
    "cs_rate", "gc_per90", "own_defence", "opp_attack", "team_xga",
    "is_home", "element_type",
    "opp_form", "relative_fatigue",
    "cs_x_opp_weakness",
    "defence_home", "opp_attack_form",
    "own_defence_momentum", "opp_attack_momentum",
]

GC_FEATURES = [
    "gc_per90", "own_defence", "opp_attack", "team_xga", "is_home", "element_type",
    "opp_form", "relative_fatigue",
    "own_defence_momentum", "opp_attack_momentum",
]

SAVES_FEATURES = [
    "saves_per90", "opp_attack", "team_xga", "is_home",
    "opp_form", "relative_fatigue",
    "opp_attack_momentum",
]

BONUS_FEATURES = [
    "bonus_per_app", "bps_per90", "xg_per90", "xa_per90",
    "cs_rate", "element_type", "is_home",
    "bonus_x_bps", "involvement_per90",
    "overperformance_p90", "riser_score",
    "influence_per90",  # Opta match impact — drives BPS/bonus
]


HAUL_FEATURES = [
    "xg_per90", "xa_per90", "goals_per90", "assists_per90",
    "avg_minutes", "start_rate", "bonus_per_app", "bps_per90",
    "is_home", "element_type",
    "opp_attack", "opp_defence", "own_attack", "own_defence",
    "team_xgf", "team_xga",
    "opp_form", "relative_fatigue",
    "xg_x_opp_weakness", "goal_threat_home", "involvement_per90",
    "cs_x_opp_weakness",
    "pts_per_app",
    "own_attack_momentum", "opp_defence_momentum",
    "overperformance_p90", "riser_score",
    "threat_per90", "creativity_per90", "influence_per90",
]

# (Retired) HAUL_THRESHOLD / HAUL_UPLIFT_SCALE / HAUL_MIN_XP powered a mean-inflation
# hack in season_sim. Removed — upside now lives in the distribution, not the mean.


def _extract_X(rows: list[dict], features: list[str]) -> np.ndarray:
    return np.array([[r[f] for f in features] for r in rows])


def availability_factor(cop: float | None, status: float = 1.0) -> float:
    """0-1 news-based availability for the next fixture.

    `cop` (chance_of_playing_next_round) and `status` are forward-looking facts.
    They are deliberately excluded from MINUTES_FEATURES because no point-in-time
    history exists for them, so training on them leaks. Applied at prediction
    time only, where the value is genuinely current — and passed into
    compute_expected_points as a multiplier on EVERY component, since a player
    who does not play scores nothing. See the LEAK NOTE above the feature lists.

    cop and status describe the SAME news (a doubtful player has both a reduced
    cop and a non-available status), so multiplying them penalises the flag
    twice. cop is the authoritative probability when FPL supplies one; the status
    map is only a fallback for when cop is null (most fit players).
    """
    if cop is not None:
        return min(max(cop / 100.0, 0.0), 1.0)
    return min(max(status, 0.0), 1.0)


def _blend_xp(model_xp: float, baseline_pts: float) -> float:
    """Conditional blend: only nudge up when both model and baseline agree the player
    is performing well. Avoids hurting zeros where baseline is high but model correctly
    predicts low (injury, rotation)."""
    if baseline_pts < 4.0 or model_xp < 2.5:
        return model_xp
    gap = baseline_pts - model_xp
    if gap <= 0:
        return model_xp
    if baseline_pts >= 6.0:
        return model_xp + gap * 0.50
    elif baseline_pts >= 5.0:
        return model_xp + gap * 0.40
    else:
        return model_xp + gap * 0.25


def _served_xp(element_type: int, model_xp: float, baseline_pts: float, dist_mean: float) -> float:
    """v10 position-aware served xP — powers the displayed number, ranking, and the
    optimiser objective.

    MID/FWD (3,4): the UNBLENDED distributional mean. `_blend_xp` nudges toward last-5
    `pts_per_app` — essentially the baseline the model already beats — which for
    attackers raised RMSE and pulled the top of the board DOWN. Walk-forward MID/FWD:
    dist_mean beat the blend on RMSE (played 3.051 vs 3.098), Spearman (0.279 vs 0.267)
    and top-k (played mA@5 4.42 vs 4.20).

    GK/DEF (1,2): keep the blend. It lifts the top-5 defender picks materially
    (all-rows mA@5 4.05 vs 3.16 unblended) — last-5 points captures defender returns
    (CS + defcon) that the composed distribution under-weights at the very top.
    """
    if element_type in (3, 4):
        return dist_mean
    return _blend_xp(model_xp, baseline_pts)


def _train_two_stage_minutes(X_train, y_class, y_mins):
    """Train classifier + per-class regressors for the two-stage minutes model."""
    models = {}
    clf = GradientBoostingClassifier(
        n_estimators=100, max_depth=4, learning_rate=0.1, random_state=42,
    )
    clf.fit(X_train, y_class)
    models["minutes_clf"] = clf

    start_mask = y_class == 2
    sub_mask = y_class == 1

    if np.sum(start_mask) >= 10:
        reg = GradientBoostingRegressor(
            n_estimators=80, max_depth=3, learning_rate=0.1, random_state=42,
        )
        reg.fit(X_train[start_mask], y_mins[start_mask])
        models["minutes_start"] = reg

    if np.sum(sub_mask) >= 10:
        reg = GradientBoostingRegressor(
            n_estimators=60, max_depth=3, learning_rate=0.1, random_state=42,
        )
        reg.fit(X_train[sub_mask], y_mins[sub_mask])
        models["minutes_sub"] = reg

    # Empirical P(60+ mins | started) and P(60+ mins | came off bench), measured
    # on the training fold rather than assumed. Starting is not the same as
    # lasting 60 minutes, and clean-sheet points hinge on the difference.
    models["p60_given_start"] = (
        float(np.mean(y_mins[start_mask] >= 60)) if np.sum(start_mask) else 0.0
    )
    models["p60_given_sub"] = (
        float(np.mean(y_mins[sub_mask] >= 60)) if np.sum(sub_mask) else 0.0
    )

    return models


def _predict_two_stage_minutes(models, X_test):
    """Predict (E[minutes], P(60+ minutes)) from classifier + per-class regressors."""
    clf = models["minutes_clf"]
    class_probs = clf.predict_proba(X_test)
    class_labels = list(clf.classes_)

    start_mins = np.full(len(X_test), 80.0)
    sub_mins = np.full(len(X_test), 20.0)

    if "minutes_start" in models:
        start_mins = np.clip(models["minutes_start"].predict(X_test), 45, 90)
    if "minutes_sub" in models:
        sub_mins = np.clip(models["minutes_sub"].predict(X_test), 1, 45)

    # Callers that assemble `models` by hand may not carry the calibration
    # constants. Return None rather than zeros so compute_expected_points falls
    # back to its heuristic instead of silently zeroing every clean sheet.
    has_calibration = "p60_given_start" in models
    p60_start = models.get("p60_given_start", 0.0)
    p60_sub = models.get("p60_given_sub", 0.0)

    mins_pred = np.zeros(len(X_test))
    p60_pred = np.zeros(len(X_test)) if has_calibration else None
    for j in range(len(X_test)):
        p_start = class_probs[j][class_labels.index(2)] if 2 in class_labels else 0.0
        p_sub = class_probs[j][class_labels.index(1)] if 1 in class_labels else 0.0
        mins_pred[j] = np.clip(p_start * start_mins[j] + p_sub * sub_mins[j], 0, 90)
        if has_calibration:
            p60_pred[j] = np.clip(p_start * p60_start + p_sub * p60_sub, 0.0, 1.0)

    return mins_pred, p60_pred


def walk_forward_xp(rows: list[dict], historical_rows: list[dict] | None = None) -> list[dict]:
    """
    Walk-forward prediction: for each GW, train component models on prior GWs,
    predict each component, compose into xP, then blend with baseline.

    `historical_rows` (past completed seasons) are pooled into the
    scoring-rule-independent component models at every GW. They are always prior
    to the current season, so pooling them leaks no future information. Defaults
    to the module historical cache when pooling is enabled; pass [] to disable.
    """
    events = sorted(set(r["event"] for r in rows))
    if len(events) < 3:
        return []

    if historical_rows is None:
        historical_rows = _get_historical_rows() if USE_HISTORICAL_POOLING else []

    predictions = []

    for gw in events[2:]:
        train = [r for r in rows if r["event"] < gw]
        test = [r for r in rows if r["event"] == gw]
        if not train or not test:
            continue

        # --- Train component models (historical pooled into rule-independent ones) ---
        models = _train_components(train, historical_rows)

        # --- Predict each component for test GW ---
        mins_pred, p60_pred = _predict_two_stage_minutes(models, _extract_X(test, MINUTES_FEATURES))

        # Goals, assists, bonus: use the raw component means. The former P(haul)-
        # weighted Q75 blend was measured inert-to-harmful (goals_q75 ~0 for every
        # player, so it only dragged predictions down, hardest on elites). Removing
        # it improved RMSE on every population, Spearman everywhere, and lifted
        # P(haul) in the top-1 from 40%->60%. See git history / evaluate A/B.
        goals_pred = np.clip(models["goals"].predict(_extract_X(test, GOALS_FEATURES)), 0, None)
        assists_pred = np.clip(models["assists"].predict(_extract_X(test, ASSISTS_FEATURES)), 0, None)
        bonus_pred = np.clip(models["bonus"].predict(_extract_X(test, BONUS_FEATURES)), 0, 3)
        goals_mean, assists_mean, bonus_mean = goals_pred, assists_pred, bonus_pred

        # Hybrid A/B arm: goals/assists trained on current-season rows only.
        goals_hyb = assists_hyb = None
        if _AB_HYBRID_GOALS and historical_rows:
            gm_cur = _count_estimator().fit(
                _extract_X(train, GOALS_FEATURES),
                np.array([r["actual_goals"] for r in train]))
            am_cur = _count_estimator().fit(
                _extract_X(train, ASSISTS_FEATURES),
                np.array([r["actual_assists"] for r in train]))
            goals_hyb = np.clip(gm_cur.predict(_extract_X(test, GOALS_FEATURES)), 0, None)
            assists_hyb = np.clip(am_cur.predict(_extract_X(test, ASSISTS_FEATURES)), 0, None)

        cs_proba = models["cs"].predict_proba(_extract_X(test, CS_FEATURES))
        cs_idx = list(models["cs"].classes_).index(1) if 1 in models["cs"].classes_ else -1
        cs_sigmoid = cs_proba[:, cs_idx] if cs_idx >= 0 else np.zeros(len(test))
        cs_baseline = np.array([r["cs_rate"] for r in test])
        cs_pred = 0.8 * cs_sigmoid + 0.2 * cs_baseline
        gc_pred = np.clip(models["gc"].predict(_extract_X(test, GC_FEATURES)), 0, None)

        saves_pred = np.zeros(len(test))
        if "saves" in models:
            gk_indices = [i for i, r in enumerate(test) if r["element_type"] == 1]
            if gk_indices:
                gk_test = [test[i] for i in gk_indices]
                gk_saves = np.clip(models["saves"].predict(_extract_X(gk_test, SAVES_FEATURES)), 0, None)
                for j, idx in enumerate(gk_indices):
                    saves_pred[idx] = gk_saves[j]

        for i, r in enumerate(test):
            # No availability correction in the backtest: cop/status have no
            # point-in-time history, so historically we cannot know who was fit.
            # Live predictions do apply it (see predict_xp_with_models), which
            # means the backtest understates live quality rather than flatters it.
            xp = compute_expected_points(
                element_type=r["element_type"],
                p_60=float(p60_pred[i]),
                expected_minutes=float(mins_pred[i]),
                expected_goals=float(goals_pred[i]),
                expected_assists=float(assists_pred[i]),
                expected_cs_prob=float(cs_pred[i]),
                expected_goals_conceded=float(gc_pred[i]),
                expected_saves=float(saves_pred[i]),
                expected_bonus=float(bonus_pred[i]),
                expected_yellow=r["yc_per_app"],
                expected_red=r["rc_per_app"],
                expected_own_goals=r["og_per_app"],
                expected_pen_save=r["pen_save_per_app"],
                expected_pen_miss=r["pen_miss_per_app"],
                expected_defcon_prob=r["defcon_rate"],
            )

            # Served xP is position-aware (see _served_xp) and set after the
            # distribution is computed below. blend_val is the GK/DEF served value and
            # the eval-only hybrid arm's baseline.
            blend_val = _blend_xp(xp["total_xp"], r["pts_per_app"])

            # Hybrid arm: recompose with current-only goals/assists.
            predicted_points_hybrid = blend_val
            goals_h = float(goals_pred[i])
            if goals_hyb is not None:
                goals_h = float(goals_hyb[i])
                xp_h = compute_expected_points(
                    element_type=r["element_type"], p_60=float(p60_pred[i]),
                    expected_minutes=float(mins_pred[i]),
                    expected_goals=float(goals_hyb[i]),
                    expected_assists=float(assists_hyb[i]),
                    expected_cs_prob=float(cs_pred[i]),
                    expected_goals_conceded=float(gc_pred[i]),
                    expected_saves=float(saves_pred[i]),
                    expected_bonus=float(bonus_pred[i]),
                    expected_yellow=r["yc_per_app"], expected_red=r["rc_per_app"],
                    expected_own_goals=r["og_per_app"],
                    expected_pen_save=r["pen_save_per_app"],
                    expected_pen_miss=r["pen_miss_per_app"],
                    expected_defcon_prob=r["defcon_rate"],
                )
                predicted_points_hybrid = _blend_xp(xp_h["total_xp"], r["pts_per_app"])

            # Distributional outputs: native P(haul), ceiling, variance. These
            # carry the upside signal the mean lacks and are what ranking and
            # captaincy actually need. (See scoring_rules.compute_points_distribution.)
            dist = compute_points_distribution(
                element_type=r["element_type"],
                expected_minutes=float(mins_pred[i]),
                expected_goals=float(goals_mean[i]),
                expected_assists=float(assists_mean[i]),
                expected_cs_prob=float(cs_pred[i]),
                expected_bonus=float(bonus_mean[i]),
                expected_defcon_prob=r["defcon_rate"],
                expected_goals_conceded=float(gc_pred[i]),
                expected_saves=float(saves_pred[i]),
                p_60=float(p60_pred[i]),
            )

            # v10 position-aware served value: MID/FWD -> unblended dist mean,
            # GK/DEF -> blend. See _served_xp.
            predicted_points = _served_xp(
                r["element_type"], xp["total_xp"], r["pts_per_app"], dist["mean"])

            predictions.append({
                "player_id": r["player_id"],
                "event": r["event"],
                "fixture_id": r["fixture_id"],
                "element_type": r["element_type"],
                "predicted_points": predicted_points,
                "predicted_points_hybrid": predicted_points_hybrid,
                "pred_goals_hybrid": round(goals_h, 4),
                "model_xp": xp["total_xp"],
                "baseline_pts": r["pts_per_app"],
                "actual_points": r["actual_points"],
                "actual_minutes": r["actual_minutes"],
                "breakdown": xp,
                # Distributional outputs
                "dist_mean": dist["mean"],
                "mean_if_played": dist["mean_if_played"],
                "p_haul": dist["p_haul"],
                "ceiling": dist["ceiling"],
                "floor": dist["floor"],
                "pred_std": dist["std"],
                # Component predictions for debugging
                "pred_minutes": round(float(mins_pred[i]), 1),
                "pred_goals": round(float(goals_pred[i]), 4),
                "pred_assists": round(float(assists_pred[i]), 4),
                "pred_cs": round(float(cs_pred[i]), 4),
                "pred_gc": round(float(gc_pred[i]), 4),
                "pred_saves": round(float(saves_pred[i]), 4),
                "pred_bonus": round(float(bonus_pred[i]), 4),
            })

    return predictions


# Historical rows are pooled into the scoring-rule-INDEPENDENT component models
# only (goals/assists/CS/GC/saves/bonus/minutes). The haul label and any
# points target stay current-season-only because total_points pre-2025-26 used
# a different scoring book (no defensive contributions). Historical data is
# always from past seasons, so pooling it never leaks future info into any GW.
_HISTORICAL_ROWS_CACHE: list[dict] | None = None
USE_HISTORICAL_POOLING = True


def _get_historical_rows() -> list[dict]:
    """Load + cache pooled historical feature rows (past completed seasons)."""
    global _HISTORICAL_ROWS_CACHE
    if _HISTORICAL_ROWS_CACHE is None:
        try:
            from analysis.historical_data import build_all_historical_rows
            _HISTORICAL_ROWS_CACHE = build_all_historical_rows()
        except Exception as e:
            print(f"[historical] pooling disabled — load failed: {e}")
            _HISTORICAL_ROWS_CACHE = []
    return _HISTORICAL_ROWS_CACHE


# Goals/assists estimator. A/B tested Poisson loss vs squared-error GBR: Poisson
# did NOT fix elite shrinkage (Haaland stayed ~0.40 goals despite 0.665 xG/90) and
# amplified small-sample noise (Gboho 0.149 xG/90 -> 0.66 predicted). Kept GBR.
# The real fix is a rate-anchored model (xg_per90 x minutes x fixture), tracked
# separately. Flag retained for reference / re-testing.
USE_POISSON_GOALS = False

# A/B: when True, walk_forward_xp also emits a "hybrid" arm where goals/assists
# are trained CURRENT-SEASON-ONLY (not pooled), while every other component stays
# pooled. Tests whether historical pooling flattens the current-season elite
# attacking signal (Haaland 6.95 unpooled vs 5.61 pooled). Eval-only; off in prod.
_AB_HYBRID_GOALS = False

# CS/GC unification was evaluated (team-Poisson CS = exp(-team_xga), both full
# unification and CS-only with Ridge GC kept) and REJECTED 2026-12-07: neither
# beat the current classifier-CS + Ridge-GC on the started population (CS-only
# tied RMSE 3.202 vs 3.201 but lost Spearman 0.110 vs 0.125). The better CS
# calibration didn't survive composition. Kept current.

# v6 PRODUCTION DEFAULT: hybrid pooling. Historical pooling (81k rows, ~10:1 vs
# current) regularizes the current-season elite attacking signal — it flattened
# Haaland from 6.95 (unpooled) to 5.61 (pooled), dropping premiums below cheap
# clean-sheet defenders and producing unrealistic optimal squads / wildcards.
# Pooling still helps the noisy components (minutes/CS/GC) by adding data, so we
# keep it everywhere EXCEPT goals and assists, which train current-season-only.
HYBRID_ATTACK_CURRENT_ONLY = True


def _count_estimator():
    if USE_POISSON_GOALS:
        return HistGradientBoostingRegressor(
            loss="poisson", max_iter=200, max_depth=3,
            learning_rate=0.08, random_state=42,
        )
    return GradientBoostingRegressor(
        n_estimators=80, max_depth=3, learning_rate=0.1, random_state=42,
    )


def _train_components(rows: list[dict], hist: list[dict]) -> dict:
    """Train every component model. `rows` is the current-season training set;
    `hist` is pooled in for scoring-rule-independent targets only."""
    models = {}
    pooled = rows + hist  # goals/assists/CS/GC/saves/bonus/minutes may use history

    X_mins = _extract_X(pooled, MINUTES_FEATURES)
    y_class = np.array([r["minutes_class"] for r in pooled])
    y_mins = np.array([r["actual_minutes"] for r in pooled])
    models.update(_train_two_stage_minutes(X_mins, y_class, y_mins))

    # Goals/assists: train on current season only (hybrid) to preserve the elite
    # attacking signal that 10:1 historical pooling flattens. Every other
    # component below still pools `hist`. Q75 blend removed (was inert/harmful).
    attack_rows = rows if HYBRID_ATTACK_CURRENT_ONLY else pooled
    X = _extract_X(attack_rows, GOALS_FEATURES)
    y = np.array([r["actual_goals"] for r in attack_rows])
    models["goals"] = _count_estimator().fit(X, y)

    X = _extract_X(attack_rows, ASSISTS_FEATURES)
    y = np.array([r["actual_assists"] for r in attack_rows])
    models["assists"] = _count_estimator().fit(X, y)

    X = _extract_X(pooled, CS_FEATURES)
    y = np.array([r["actual_cs"] for r in pooled])
    base_cs = GradientBoostingClassifier(n_estimators=120, max_depth=3, learning_rate=0.08, random_state=42)
    m = CalibratedClassifierCV(base_cs, cv=3, method="sigmoid")
    m.fit(X, y); models["cs"] = m

    X = _extract_X(pooled, GC_FEATURES)
    y = np.array([r["actual_gc"] for r in pooled])
    m = Ridge(alpha=1.0); m.fit(X, y); models["gc"] = m

    gk_rows = [r for r in pooled if r["element_type"] == 1]
    if gk_rows:
        X = _extract_X(gk_rows, SAVES_FEATURES)
        y = np.array([r["actual_saves"] for r in gk_rows])
        m = Ridge(alpha=1.0); m.fit(X, y); models["saves"] = m

    X = _extract_X(pooled, BONUS_FEATURES)
    y = np.array([r["actual_bonus"] for r in pooled])
    m = GradientBoostingRegressor(n_estimators=80, max_depth=3, learning_rate=0.1, random_state=42)
    m.fit(X, y); models["bonus"] = m

    # (Retired) A haul classifier was trained here but never read — P(haul) now
    # comes natively from compute_points_distribution. Removed to save training time.

    return models


def train_live_models(db: Session, use_historical: bool | None = None) -> dict:
    """Train all component models on completed data for live predictions.
    Pools past-season data into the scoring-rule-independent components."""
    rows = build_feature_rows(db)
    if not rows:
        return {}
    pool = USE_HISTORICAL_POOLING if use_historical is None else use_historical
    hist = _get_historical_rows() if pool else []
    return _train_components(rows, hist)


def predict_xp_with_models(
    models: dict, test_rows: list[dict], collect_pmfs: bool = False
):
    """Score feature rows using trained models. Returns (player_xps, breakdowns).

    With collect_pmfs=True, returns a third element for the Monte Carlo rank engine:
    {"pmfs": {pid: [per-fixture points pmf, ...]}, "shift": {pid: float}, "points":
    grid}. A DGW player has one pmf per fixture (draw each and sum — sampling the
    convolution). `shift[pid]` = served xP − Σ(raw dist means): it is ~0 for MID/FWD
    (served == unblended dist mean) and the v10 GK/DEF blend adjustment otherwise, so
    MC means equal the served xP the rest of the app shows (Fork 4). The pmfs come
    from the SAME compute_points_distribution call that feeds served xP — they cannot
    drift from it."""
    if not models or not test_rows:
        return ({}, {}, {"pmfs": {}, "shift": {}, "points": None}) if collect_pmfs else ({}, {})

    n = len(test_rows)
    mins_pred, p60_pred = _predict_two_stage_minutes(models, _extract_X(test_rows, MINUTES_FEATURES))

    # Raw component means — the Q75 blend was removed (inert/harmful; see
    # walk_forward_xp and the evaluate A/B). goals_mean/etc. are the λ used both
    # for the point estimate and the distribution.
    goals_pred = np.clip(models["goals"].predict(_extract_X(test_rows, GOALS_FEATURES)), 0, None)
    assists_pred = np.clip(models["assists"].predict(_extract_X(test_rows, ASSISTS_FEATURES)), 0, None)
    bonus_pred = np.clip(models["bonus"].predict(_extract_X(test_rows, BONUS_FEATURES)), 0, 3)
    goals_mean, assists_mean, bonus_mean = goals_pred, assists_pred, bonus_pred

    cs_proba = models["cs"].predict_proba(_extract_X(test_rows, CS_FEATURES))
    cs_idx = list(models["cs"].classes_).index(1) if 1 in models["cs"].classes_ else -1
    cs_sigmoid = cs_proba[:, cs_idx] if cs_idx >= 0 else np.zeros(n)
    cs_baseline = np.array([r["cs_rate"] for r in test_rows])
    cs_pred = 0.8 * cs_sigmoid + 0.2 * cs_baseline

    gc_pred = np.clip(models["gc"].predict(_extract_X(test_rows, GC_FEATURES)), 0, None)

    saves_pred = np.zeros(n)
    if "saves" in models:
        gk_indices = [i for i, r in enumerate(test_rows) if r["element_type"] == 1]
        if gk_indices:
            gk_test = [test_rows[i] for i in gk_indices]
            gk_saves = np.clip(models["saves"].predict(_extract_X(gk_test, SAVES_FEATURES)), 0, None)
            for j, idx in enumerate(gk_indices):
                saves_pred[idx] = gk_saves[j]

    player_xps: dict[int, float] = {}
    player_breakdowns: dict[int, dict] = {}
    player_pmfs: dict[int, list] = {}      # {pid: [per-fixture pmf]} when collect_pmfs
    player_pmf_mean: dict[int, float] = {}  # {pid: Σ raw dist means} when collect_pmfs
    points_grid = None
    for i, r in enumerate(test_rows):
        avail = availability_factor(r.get("cop"), r.get("status", 1.0))
        xp = compute_expected_points(
            element_type=r["element_type"],
            availability=avail,
            p_60=float(p60_pred[i]) if p60_pred is not None else None,
            expected_minutes=float(mins_pred[i]),
            expected_goals=float(goals_pred[i]),
            expected_assists=float(assists_pred[i]),
            expected_cs_prob=float(cs_pred[i]),
            expected_goals_conceded=float(gc_pred[i]),
            expected_saves=float(saves_pred[i]),
            expected_bonus=float(bonus_pred[i]),
            expected_yellow=r["yc_per_app"],
            expected_red=r["rc_per_app"],
            expected_own_goals=r["og_per_app"],
            expected_pen_save=r["pen_save_per_app"],
            expected_pen_miss=r["pen_miss_per_app"],
            expected_defcon_prob=r["defcon_rate"],
        )
        # Distribution per fixture: powers both the v10 position-aware served value
        # (MID/FWD rank on the unblended dist mean) and the captaincy/differential
        # upside outputs. Computed for every row because served xP is per-fixture
        # (DGW players accumulate across fixtures).
        dist = compute_points_distribution(
            element_type=r["element_type"],
            expected_minutes=float(mins_pred[i]),
            expected_goals=float(goals_mean[i]),
            expected_assists=float(assists_mean[i]),
            expected_cs_prob=float(cs_pred[i]),
            expected_bonus=float(bonus_mean[i]),
            expected_defcon_prob=r["defcon_rate"],
            expected_goals_conceded=float(gc_pred[i]),
            expected_saves=float(saves_pred[i]),
            p_60=float(p60_pred[i]) if p60_pred is not None else None,
            availability=avail,
            return_pmf=collect_pmfs,
        )
        pid = r["player_id"]
        player_xps[pid] = player_xps.get(pid, 0) + _served_xp(
            r["element_type"], xp["total_xp"], r["pts_per_app"], dist["mean"])
        if collect_pmfs:
            player_pmfs.setdefault(pid, []).append(dist["pmf"])
            player_pmf_mean[pid] = player_pmf_mean.get(pid, 0.0) + dist["mean"]
            if points_grid is None:
                points_grid = dist["points"]
        if pid not in player_breakdowns:
            # Attach distributional outputs (native P(haul), ceiling, variance)
            # so captaincy/differential endpoints can rank on upside.
            xp = {**xp, "p_haul": dist["p_haul"], "ceiling": dist["ceiling"],
                  "floor": dist["floor"], "pred_std": dist["std"],
                  "dist_mean": dist["mean"]}
            player_breakdowns[pid] = xp

    if collect_pmfs:
        # shift[pid] aligns the player's summed pmf mean to the served xP (Fork 4):
        # 0 for MID/FWD, the GK/DEF blend adjustment otherwise.
        shift = {pid: player_xps[pid] - player_pmf_mean.get(pid, 0.0) for pid in player_pmfs}
        return player_xps, player_breakdowns, {
            "pmfs": player_pmfs, "shift": shift, "points": points_grid,
        }
    return player_xps, player_breakdowns


def print_report(predictions: list[dict], db: Session) -> None:
    """Delegate to the shared harness so model and baseline are always scored
    on identical rows. Baseline numbers were previously hardcoded constants
    measured on a 60+-minute-only population while the model was measured on
    every row — see analysis/evaluate.py for why that comparison was invalid.
    """
    from analysis.evaluate import build_baseline_lookup, compare, print_comparison

    baseline_lookup = build_baseline_lookup(db)
    results = compare(predictions, baseline_lookup, db)
    print_comparison(results)


if __name__ == "__main__":
    db = Session(bind=engine)
    print("Building features...")
    rows = build_feature_rows(db)
    print(f"Feature rows: {len(rows)}")

    print("Running walk-forward xP evaluation...")
    predictions = walk_forward_xp(rows)
    print(f"Predictions: {len(predictions)}")

    print_report(predictions, db)
    db.close()
