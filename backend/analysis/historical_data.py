"""
Historical season loader for component-model training.

Pulls completed-season player-match data from the vaastav FPL mirror and builds
feature rows in the SAME shape as component_models.build_feature_rows, so they
can be POOLED with the current season to train the component regressors on ~6x
the data.

Critical design decision (see CLAUDE.md remaining-improvements + session notes):
we train only the SCORING-RULE-INDEPENDENT component models on this data —
goals, assists, clean sheets, minutes, saves, bonus. We do NOT use it for:
  - the defensive-contribution model (defcon didn't exist pre-2025-26, so the
    stat is absent from these files), or
  - the haul label / points target (total_points pre-2025-26 is on different
    scoring rules — pooling it would compare across incompatible scorebooks).
A goal is a goal in any season; a points total is not. We predict real-world
events from history, then compose points via CURRENT rules.

No cross-season player-ID mapping is needed: each historical row is a
self-contained (features -> event) example, with rolling windows computed
strictly within its own season.

Data is cached to backend/data/historical/ (gitignored); dev never re-hits
the network after the first pull.
"""

import os
import csv
import io
import urllib.request
from types import SimpleNamespace

import numpy as np

# Reuse the exact feature helpers so historical rows match current rows bit for
# bit. These are all pure (operate on duck-typed objects / list-of-dicts).
from analysis.component_models import (
    _build_walkforward_team_ratings,
    _opp_form_at_event,
    _team_momentum_at_event,
    _player_overperformance,
    _player_riser_score,
    _relative_fatigue_at_fixture,
    _congestion_at_fixture,
    _rotation_at_fixture,
    predict_team_xg,
    _shrink_rate90,
    _RATE_PRIORS90,
    ROLLING_WINDOW,
    ROLLING_WINDOW_LONG,
    W_STRENGTH, W_FORM, W_FATIGUE,
)
from analysis.scoring_rules import DEFENSIVE_CONTRIBUTION_THRESHOLD

SEASONS = ["2022-23", "2023-24", "2024-25"]
_BASE = "https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data"
_CACHE_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "historical")

# AM (attacking mid) appears in later files; fold into MID.
_POS_TO_ETYPE = {"GK": 1, "GKP": 1, "DEF": 2, "MID": 3, "AM": 3, "FWD": 4}

# These component models may be trained on historical data (targets are real
# events, independent of the scoring book). Everything else stays current-only.
HISTORICAL_TRAINABLE = {"minutes", "goals", "assists", "cs", "gc", "saves", "bonus"}


def _cache_path(season: str) -> str:
    return os.path.join(_CACHE_DIR, f"{season}_merged_gw.csv")


def fetch_season_csv(season: str, force: bool = False) -> str:
    """Download merged_gw.csv for a season and cache it. Returns the file path."""
    os.makedirs(_CACHE_DIR, exist_ok=True)
    path = _cache_path(season)
    if os.path.exists(path) and not force and os.path.getsize(path) > 0:
        return path
    url = f"{_BASE}/{season}/gws/merged_gw.csv"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    data = urllib.request.urlopen(req, timeout=60).read()
    with open(path, "wb") as f:
        f.write(data)
    return path


def _parse_kickoff(s: str):
    from datetime import datetime, timezone
    if not s:
        return None
    try:
        # e.g. 2024-08-17T14:00:00Z
        dt = datetime.strptime(s.replace("Z", "+0000"), "%Y-%m-%dT%H:%M:%S%z")
        return dt.astimezone(timezone.utc)
    except Exception:
        return None


def _f(v, default=0.0) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _i(v, default=0) -> int:
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return default


def load_season(season: str) -> dict:
    """Parse a season CSV into the structures the feature builder needs.

    Returns dict with:
      by_player: {player_id: [appearance namespace, ...]} sorted by event
      players:   {player_id: namespace(id, element_type, team)}
      team_players: {team_id: [player namespace, ...]}
      match_xg:  [{event, team_h, team_a, xg_h, xg_a}, ...]  (for ratings)
      team_history: {team_id: [{event, xg_for, xg_against, kickoff}, ...]}
      kickoffs:  {team_id: [datetime, ...]}
      max_event: int
    """
    path = fetch_season_csv(season)
    with open(path, "r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    # Team name -> id. opponent_team is an alphabetical 1..20 id; the home/away
    # team name sorts into the same scheme. Build the map from unique names.
    names = sorted(set(r["team"] for r in rows))
    name_to_id = {n: i + 1 for i, n in enumerate(names)}

    by_player: dict[int, list] = {}
    players: dict[int, SimpleNamespace] = {}
    # fixture_id -> accumulation of home/away xG and the two team ids
    fixtures: dict[int, dict] = {}

    for r in rows:
        pid = _i(r["element"])
        etype = _POS_TO_ETYPE.get(r["position"].upper())
        if etype is None:
            continue
        team_id = name_to_id.get(r["team"])
        opp_id = _i(r["opponent_team"])
        was_home = str(r["was_home"]).lower() == "true"
        event = _i(r["round"])
        fid = _i(r["fixture"])
        kickoff = _parse_kickoff(r.get("kickoff_time", ""))

        app = SimpleNamespace(
            player_id=pid,
            event=event,
            fixture_id=fid,
            was_home=was_home,
            minutes=_i(r["minutes"]),
            starts=_i(r.get("starts", 0)),
            goals_scored=_i(r["goals_scored"]),
            assists=_i(r["assists"]),
            expected_goals=_f(r.get("expected_goals")),
            expected_assists=_f(r.get("expected_assists")),
            expected_goal_involvements=_f(r.get("expected_goal_involvements")),
            influence=_f(r.get("influence")),
            creativity=_f(r.get("creativity")),
            threat=_f(r.get("threat")),
            ict_index=_f(r.get("ict_index")),
            clean_sheets=_i(r["clean_sheets"]),
            goals_conceded=_i(r["goals_conceded"]),
            saves=_i(r["saves"]),
            bonus=_i(r["bonus"]),
            bps=_i(r["bps"]),
            own_goals=_i(r["own_goals"]),
            penalties_saved=_i(r["penalties_saved"]),
            penalties_missed=_i(r["penalties_missed"]),
            yellow_cards=_i(r["yellow_cards"]),
            red_cards=_i(r["red_cards"]),
            total_points=_i(r["total_points"]),
            # defcon did not exist in these seasons
            defensive_contribution=0,
            team_id=team_id,
            opp_id=opp_id,
            kickoff=kickoff,
        )
        by_player.setdefault(pid, []).append(app)
        # Player identity: element_type/team can change; take the latest seen.
        players[pid] = SimpleNamespace(id=pid, element_type=etype, team=team_id)

        # Accumulate team xG per fixture
        fx = fixtures.setdefault(fid, {"event": event, "xg_h": 0.0, "xg_a": 0.0,
                                       "team_h": None, "team_a": None, "kickoff": kickoff})
        if was_home:
            fx["xg_h"] += app.expected_goals
            fx["team_h"] = team_id
            fx["team_a"] = opp_id
        else:
            fx["xg_a"] += app.expected_goals
            fx["team_a"] = team_id
            fx["team_h"] = opp_id

    for pid in by_player:
        by_player[pid].sort(key=lambda a: a.event)

    team_players: dict[int, list] = {}
    for p in players.values():
        team_players.setdefault(p.team, []).append(p)

    # match_xg for Dixon-Coles ratings
    match_xg = []
    team_history: dict[int, list] = {}
    kickoffs: dict[int, list] = {}
    for fid, fx in fixtures.items():
        if fx["team_h"] is None or fx["team_a"] is None:
            continue
        match_xg.append({
            "event": fx["event"], "team_h": fx["team_h"], "team_a": fx["team_a"],
            "xg_h": fx["xg_h"], "xg_a": fx["xg_a"],
        })
        team_history.setdefault(fx["team_h"], []).append({
            "event": fx["event"], "xg_for": fx["xg_h"], "xg_against": fx["xg_a"],
            "kickoff": fx["kickoff"],
        })
        team_history.setdefault(fx["team_a"], []).append({
            "event": fx["event"], "xg_for": fx["xg_a"], "xg_against": fx["xg_h"],
            "kickoff": fx["kickoff"],
        })
        if fx["kickoff"]:
            kickoffs.setdefault(fx["team_h"], []).append(fx["kickoff"])
            kickoffs.setdefault(fx["team_a"], []).append(fx["kickoff"])

    for tid in team_history:
        team_history[tid].sort(key=lambda m: m["event"])
    for tid in kickoffs:
        kickoffs[tid].sort()

    max_event = max((a.event for apps in by_player.values() for a in apps), default=1)

    return {
        "by_player": by_player,
        "players": players,
        "team_players": team_players,
        "match_xg": match_xg,
        "team_history": team_history,
        "kickoffs": kickoffs,
        "max_event": max_event,
    }


def build_historical_feature_rows(season: str) -> list[dict]:
    """Build feature rows for one historical season, mirroring
    component_models.build_feature_rows. Rolling windows stay within the season.

    Rows carry a `_historical` flag and a `_season` tag. defcon-related fields
    are present but zeroed (and must not be used as a training target)."""
    data = load_season(season)
    by_player = data["by_player"]
    players = data["players"]
    team_players = data["team_players"]
    match_xg = data["match_xg"]
    team_history = data["team_history"]
    kickoffs = data["kickoffs"]
    max_event = data["max_event"]

    all_team_ids = list(set(m["team_h"] for m in match_xg) | set(m["team_a"] for m in match_xg))
    wf_ratings = _build_walkforward_team_ratings(match_xg, all_team_ids, max_event)

    _sm = lambda vals, default=0.0: float(np.mean(vals)) if vals else default
    rows = []

    for pid, appearances in by_player.items():
        player = players.get(pid)
        if not player:
            continue

        for i, app in enumerate(appearances):
            if app.event < 2 or app.event > max_event:
                continue
            prior = [a for a in appearances[:i] if a.event < app.event]
            if not prior:
                continue

            recent = prior[-ROLLING_WINDOW:]
            recent_long = prior[-ROLLING_WINDOW_LONG:]
            played = [a for a in recent if a.minutes > 0]
            played_long = [a for a in recent_long if a.minutes > 0]

            opp_team_id = app.opp_id
            own_team_id = app.team_id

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
                kickoffs.get(own_team_id, []), kickoffs.get(opp_team_id, []), app.kickoff
            )
            # opp_strength uses the Team ORM in the live builder; historical has
            # no such row, so use a neutral 1.0 (fdr_raw isn't a training feature).
            fdr_raw = W_STRENGTH * 1.0 + W_FORM * opp_form + W_FATIGUE * rel_fatigue

            own_mom = _team_momentum_at_event(own_hist, app.event)
            opp_mom = _team_momentum_at_event(opp_hist, app.event)
            overperf = _player_overperformance(played_long)
            riser = _player_riser_score(prior)

            mins_long = [a.minutes for a in played_long]
            per90_long = lambda vals: np.sum(vals) / max(np.sum(mins_long), 1) * 90
            mins_short = [a.minutes for a in played]
            per90_short = lambda vals: np.sum(vals) / max(np.sum(mins_short), 1) * 90

            congestion = _congestion_at_fixture(kickoffs.get(own_team_id, []), app.kickoff)
            rotation = _rotation_at_fixture(player, team_players.get(player.team, []), by_player, app.event)
            sub_rate = np.mean([1.0 if a.minutes > 0 and a.starts == 0 else 0.0 for a in recent])
            mins_std = float(np.std([a.minutes for a in recent])) if len(recent) > 1 else 0.0
            played_rate = np.mean([1.0 if a.minutes > 0 else 0.0 for a in recent])
            n_prior_feat = min(len(prior), ROLLING_WINDOW)
            if len(recent) >= 3:
                minutes_trend = float(np.polyfit(np.arange(len(recent)),
                                                  np.array([a.minutes for a in recent]), 1)[0])
            else:
                minutes_trend = 0.0

            if app.minutes == 0:
                minutes_class = 0
            elif app.starts > 0:
                minutes_class = 2
            else:
                minutes_class = 1

            # Minutes-shrunk attacking rates — must match component_models builders.
            _et = player.element_type
            _ml = np.sum(mins_long)
            _shr = lambda vals, key: _shrink_rate90(np.sum(vals), _ml, _RATE_PRIORS90[key].get(_et, 0.0))
            xg90 = _shr([a.expected_goals for a in played_long], "xg")
            xa90 = _shr([a.expected_assists for a in played_long], "xa")
            g90 = _shr([a.goals_scored for a in played_long], "goals")
            a90 = _shr([a.assists for a in played_long], "assists")
            cs_rate = _sm([1.0 if a.clean_sheets > 0 else 0.0 for a in played])

            row = {
                "player_id": pid,
                "event": app.event,
                "fixture_id": app.fixture_id,
                "element_type": player.element_type,
                "is_home": 1.0 if app.was_home else 0.0,
                "goals_per90": g90,
                "assists_per90": a90,
                "xg_per90": xg90,
                "xa_per90": xa90,
                "saves_per90": per90_long([a.saves for a in played_long]),
                "threat_per90": per90_long([a.threat for a in played_long]),
                "creativity_per90": per90_long([a.creativity for a in played_long]),
                "influence_per90": per90_long([a.influence for a in played_long]),
                "bonus_per_app": _sm([a.bonus for a in played_long]),
                "bps_per90": per90_long([a.bps for a in played_long]),
                "og_per_app": _sm([a.own_goals for a in played_long]),
                "pen_save_per_app": _sm([a.penalties_saved for a in played_long]),
                "pen_miss_per_app": _sm([a.penalties_missed for a in played_long]),
                "pts_per_app": _sm([a.total_points for a in played_long]),
                "cs_rate": cs_rate,
                "gc_per90": per90_short([a.goals_conceded for a in played]),
                "yc_per_app": _sm([a.yellow_cards for a in played]),
                "rc_per_app": _sm([a.red_cards for a in played]),
                # defcon absent in history: zero, and NOT a valid target here.
                "defcon_rate": 0.0,
                "avg_minutes": np.mean([a.minutes for a in recent]),
                "start_rate": np.mean([1.0 if a.starts > 0 else 0.0 for a in recent]),
                "cop": 100.0,
                "status": 1.0,
                "played_rate": played_rate,
                "n_prior": float(n_prior_feat),
                "minutes_trend": minutes_trend,
                "opp_attack": opp_attack,
                "opp_defence": opp_defence,
                "own_attack": own_attack,
                "own_defence": own_defence,
                "team_xgf": team_xgf,
                "team_xga": team_xga,
                "opp_form": opp_form,
                "relative_fatigue": rel_fatigue,
                "fdr_raw": fdr_raw,
                "n_played": len(played),
                "sub_rate": sub_rate,
                "mins_std": mins_std,
                "days_since_last": congestion["days_since_last"],
                "matches_14d": congestion["matches_14d"],
                "is_midweek": congestion["is_midweek"],
                "pos_competitors": rotation["pos_competitors"],
                "competitor_avg_mins": rotation["competitor_avg_mins"],
                "mins_share": rotation["mins_share"],
                "xg_x_opp_weakness": xg90 * (1.0 / max(opp_defence, 0.3)),
                "xa_x_own_attack": xa90 * own_attack,
                "goal_threat_home": (g90 + xg90) * (1.0 if app.was_home else 0.0),
                "involvement_per90": xg90 + xa90,
                "cs_x_opp_weakness": cs_rate * (1.0 / max(opp_attack, 0.3)),
                "defence_home": own_defence * (1.0 if app.was_home else 0.0),
                "opp_attack_form": opp_attack * opp_form,
                "bonus_x_bps": _sm([a.bonus for a in played_long]) * per90_long([a.bps for a in played_long]),
                "is_pen_taker": 0.0,
                "is_set_piece_taker": 0.0,
                "own_attack_momentum": own_mom["attack_momentum"],
                "own_defence_momentum": own_mom["defence_momentum"],
                "opp_attack_momentum": opp_mom["attack_momentum"],
                "opp_defence_momentum": opp_mom["defence_momentum"],
                "overperformance_p90": overperf,
                "riser_score": riser,
                # Targets (scoring-rule-independent ones are valid; defcon/points are NOT)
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
                "actual_defcon": 0,          # invalid target — never train defcon on this
                "actual_points": app.total_points,  # invalid target — different scoring book
                "_historical": True,
                "_season": season,
            }
            rows.append(row)

    return rows


# Bump when the historical feature logic changes, to invalidate the pickle cache.
FEATURE_VERSION = 3  # v3: minutes-shrunk attacking per90 rates (empirical Bayes)


def _rows_cache_path() -> str:
    return os.path.join(_CACHE_DIR, f"feature_rows_v{FEATURE_VERSION}.pkl")


def build_all_historical_rows(seasons: list[str] | None = None,
                              use_pickle: bool = True) -> list[dict]:
    """Pool feature rows across all historical seasons.

    Building these rows takes ~2 min (rotation/congestion/momentum per row).
    The data is from completed past seasons and never changes, so the result is
    pickled to disk keyed on FEATURE_VERSION. Subsequent loads are <1s. Bump
    FEATURE_VERSION whenever the feature logic changes."""
    import pickle
    seasons = seasons or SEASONS
    cache = _rows_cache_path()

    if use_pickle and os.path.exists(cache):
        try:
            with open(cache, "rb") as f:
                cached = pickle.load(f)
            if cached.get("seasons") == seasons:
                return cached["rows"]
        except Exception as e:
            print(f"[historical] pickle load failed, rebuilding: {e}")

    out = []
    for s in seasons:
        try:
            out.extend(build_historical_feature_rows(s))
        except Exception as e:
            print(f"[historical] season {s} failed: {e}")

    if use_pickle and out:
        try:
            os.makedirs(_CACHE_DIR, exist_ok=True)
            with open(cache, "wb") as f:
                pickle.dump({"seasons": seasons, "rows": out}, f)
        except Exception as e:
            print(f"[historical] pickle save failed: {e}")

    return out


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    for s in SEASONS:
        rows = build_historical_feature_rows(s)
        played = [r for r in rows if r["actual_minutes"] > 0]
        print(f"{s}: {len(rows):5d} rows  ({len(played)} played)  "
              f"events {min(r['event'] for r in rows)}-{max(r['event'] for r in rows)}")
