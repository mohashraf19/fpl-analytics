"""API endpoints for analysis outputs — xP, signals, optimiser, FDR."""

import math
import sys
import os
from datetime import datetime, timezone

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from typing import Optional
from fastapi import APIRouter, Depends, Query, Body
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.db import get_db
from app.models import Player, Team, Fixture, PlayerFixture, Event, ManualTransfer as ManualTransferModel
from app.services.fpl_client import get_manager_picks, get_manager_info, get_manager_history, get_manager_transfers, get_live_gw_data, compute_effective_ownership, sample_manager_teams, get_bootstrap
from analysis.component_models import (
    build_feature_rows, build_next_gw_features,
    train_live_models, predict_xp_with_models, walk_forward_xp,
    _extract_X, CS_FEATURES, GOALS_FEATURES,
)
from analysis.evaluate import (
    build_baseline_lookup, compare, POPULATIONS as EVAL_POPULATIONS,
)
from analysis.scoring_rules import compute_expected_points
from analysis.derived_signals import compute_form_vs_luck, compute_risers, compute_team_momentum
from analysis.optimiser import (
    optimise_squad, optimise_squad_horizon, optimise_transfers,
    plan_wildcard, build_horizon_xp,
    TRANSFER_HORIZON, WILDCARD_HORIZON, FREE_HIT_HORIZON,
)
from analysis.fixture_difficulty import compute_fdr, get_team_rankings
from analysis.captaincy import _captain_value
from analysis.effective_ownership import (
    aggregate_eo, your_multipliers, rank_swing,
    relative_score_moments, chase_protect_utils, Z_QUANTILE,
    simulate_player_scores, field_score_matrix, rank_stats,
)

router = APIRouter(prefix="/api/analytics")

POS_NAMES = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}
HIT_COST = 4


def _prob_beats(mu_a: float, sd_a: float, mu_b: float, sd_b: float) -> float:
    """P(A outscores B) for two independent returns, normal approximation.

    Uses the per-player mean and std from the points distribution. The exact
    pmf would be better, but over a single fixture the normal approx is plenty
    for a confidence read ("how sure is this the right pick") and avoids passing
    full pmfs around. Returns 0.5 when both are degenerate."""
    var = sd_a ** 2 + sd_b ** 2
    if var <= 1e-9:
        return 1.0 if mu_a > mu_b else (0.0 if mu_a < mu_b else 0.5)
    z = (mu_a - mu_b) / math.sqrt(var)
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _confidence_label(p: float) -> str:
    """Human read on a head-to-head probability."""
    if p >= 0.80:
        return "strong"
    if p >= 0.65:
        return "clear"
    if p >= 0.55:
        return "lean"
    return "coin-flip"



def _build_transfer_package(
    n_transfers: int,
    squad_ids: set[int],
    players_db: dict,
    player_xps: dict[int, float],
    teams_map: dict[int, str],
    bank: int,
    free_transfers: int,
) -> list[dict]:
    """Greedily pick the best N transfers, updating budget/team counts after each."""
    current_squad = set(squad_ids)
    current_bank = bank
    team_counts: dict[int, int] = {}
    for pid in current_squad:
        p = players_db.get(pid)
        if p:
            team_counts[p.team] = team_counts.get(p.team, 0) + 1

    package = []
    used_out = set()
    used_in = set()

    for i in range(n_transfers):
        best_swap = None
        best_uplift = -999

        for out_pid in current_squad:
            if out_pid in used_out:
                continue
            out_p = players_db.get(out_pid)
            if not out_p:
                continue
            out_xp = player_xps.get(out_pid, 0)
            budget = out_p.now_cost + current_bank

            for in_pid, in_p in players_db.items():
                if in_pid in current_squad or in_pid in used_in:
                    continue
                if in_p.element_type != out_p.element_type:
                    continue
                if in_p.now_cost > budget:
                    continue
                if in_p.status in ("u", "s"):
                    continue
                if in_p.team != out_p.team and team_counts.get(in_p.team, 0) >= 3:
                    continue

                in_xp = player_xps.get(in_pid, 0)
                uplift = in_xp - out_xp
                hit = 0 if i < free_transfers else HIT_COST
                net = uplift - hit

                if net > best_uplift:
                    best_uplift = net
                    best_swap = {
                        "out_id": out_pid,
                        "out_name": out_p.web_name,
                        "out_team": teams_map.get(out_p.team, "?"),
                        "out_pos": POS_NAMES.get(out_p.element_type, "?"),
                        "out_cost": out_p.now_cost,
                        "out_xp": round(out_xp, 2),
                        "in_id": in_pid,
                        "in_name": in_p.web_name,
                        "in_team": teams_map.get(in_p.team, "?"),
                        "in_cost": in_p.now_cost,
                        "in_xp": round(in_xp, 2),
                        "xp_uplift": round(uplift, 2),
                        "hit": hit,
                        "net_uplift": round(net, 2),
                        "is_free": i < free_transfers,
                    }

        if not best_swap or best_swap["net_uplift"] <= 0:
            break

        package.append(best_swap)
        used_out.add(best_swap["out_id"])
        used_in.add(best_swap["in_id"])

        out_p = players_db[best_swap["out_id"]]
        in_p = players_db[best_swap["in_id"]]
        current_squad.discard(best_swap["out_id"])
        current_squad.add(best_swap["in_id"])
        current_bank += out_p.now_cost - in_p.now_cost
        team_counts[out_p.team] = team_counts.get(out_p.team, 1) - 1
        team_counts[in_p.team] = team_counts.get(in_p.team, 0) + 1

    return package


TEAM_COLORS = {
    "ARS": "#EF0107", "AVL": "#670E36", "BOU": "#DA291C", "BRE": "#e30613",
    "BHA": "#0057B8", "CHE": "#034694", "CRY": "#1B458F", "EVE": "#003399",
    "FUL": "#000000", "IPS": "#0044AA", "LEE": "#FFCD00", "LEI": "#003090",
    "LIV": "#C8102E", "MCI": "#6CABDD", "MUN": "#DA291C", "NEW": "#241F20",
    "NFO": "#E53233", "SOU": "#D71920", "TOT": "#132257", "WHU": "#7A263A",
    "WOL": "#FDB913", "BUR": "#6C1D45", "LUT": "#F78F1E", "SHU": "#EE2737",
    "COV": "#00A3E0", "SUN": "#EB172B", "HUL": "#F5A623", "MID": "#E11B22",
    "NOR": "#00A650",
}

_cached_models: dict | None = None
_cached_models_gw: int | None = None
_cached_accuracy: dict | None = None
_cached_accuracy_gw: int | None = None
_cached_horizon: dict[int, dict] = {}  # {horizon_len: horizon_data}
_cached_horizon_gw: int | None = None
# build_feature_rows is ~15s on the 8k-row set; _compute_all_xp another ~3s.
# Both are deterministic given (models, db) for a GW, yet were recomputed on
# every analytics request on a single sync worker — the source of the stalls.
_cached_feature_rows: list | None = None
_cached_feature_rows_gw: int | None = None
_cached_all_xp: tuple | None = None
_cached_all_xp_gw: int | None = None
_cached_pmf_data: dict | None = None   # per-fixture pmfs for the MC rank engine
_cached_pmf_data_gw = None


def _current_finished_gw(db: Session) -> int:
    from app.models import Event
    row = (
        db.query(Event.id)
        .filter(Event.finished == True, Event.data_checked == True)
        .order_by(Event.id.desc())
        .first()
    )
    return row[0] if row else 0


def _availability_fingerprint(db: Session) -> int:
    """Hash of every player's live availability (status + chance_of_playing).

    The next-GW xP reads these live (availability_factor), and the 10-min
    auto-sync refreshes them without a GW change. Keying the xP cache on this
    fingerprint means a flagged/ruled-out player invalidates the cache on the
    next sync — so mid-week injury news still moves projections — while an
    unchanged squad keeps serving from cache. One cheap ~700-row query."""
    rows = db.query(
        Player.id, Player.status, Player.chance_of_playing_next_round
    ).all()
    return hash(tuple(rows))


def _get_cached_feature_rows(db: Session) -> list:
    """Cache build_feature_rows per GW — the ~15s cost was paid per request."""
    global _cached_feature_rows, _cached_feature_rows_gw
    gw = _current_finished_gw(db)
    if _cached_feature_rows is not None and _cached_feature_rows_gw == gw:
        return _cached_feature_rows
    _cached_feature_rows = build_feature_rows(db)
    _cached_feature_rows_gw = gw
    return _cached_feature_rows


async def _get_current_squad(manager_id: int, db: Session = None) -> tuple[dict, list[dict]]:
    """Get the manager's actual current squad for the upcoming GW.

    Takes the is_current GW picks as the base. If Free Hit was active,
    reverts to the pre-FH squad. Then applies any API transfers for future
    GWs plus any manual transfers stored in the DB.

    Returns (manager_info, picks_list).
    """
    info = await get_manager_info(manager_id)
    bootstrap = await get_bootstrap()
    events = bootstrap.get("events", [])

    current_ev = next((e for e in events if e["is_current"]), None)
    picks_gw = current_ev["id"] if current_ev else info.get("current_event", 1)
    picks_data = await get_manager_picks(manager_id, picks_gw)

    # If Free Hit was active, the squad reverts — use the GW before it
    if picks_data.get("active_chip") == "freehit" and picks_gw > 1:
        picks_data = await get_manager_picks(manager_id, picks_gw - 1)

    base_picks = picks_data["picks"]

    # Apply any transfers made for GWs after the base picks
    transfers = await get_manager_transfers(manager_id)
    pending = [t for t in transfers if t["event"] > picks_gw]

    # Combine API transfers + manual transfers from DB
    manual = []
    if db:
        rows = db.query(ManualTransferModel).filter(ManualTransferModel.manager_id == manager_id).all()
        manual = [{"element_out": r.out_player_id, "element_in": r.in_player_id} for r in rows]
    all_pending = pending + manual

    if not all_pending:
        return info, base_picks

    squad = {p["element"] for p in base_picks}
    for t in all_pending:
        squad.discard(t["element_out"])
        squad.add(t["element_in"])

    # Rebuild picks list — keep position/captain from base where possible
    picks = []
    for p in base_picks:
        if p["element"] in squad:
            picks.append(p)
            squad.discard(p["element"])
    pos = len(picks) + 1
    for pid in squad:
        picks.append({
            "element": pid,
            "position": pos,
            "is_captain": False,
            "is_vice_captain": False,
            "multiplier": 1 if pos <= 11 else 0,
        })
        pos += 1

    return info, picks


async def _fetch_eo(db: Session, around_rank: int | None = None) -> tuple[int, dict[int, float]]:
    """Compute bracket EO by sampling real manager teams (see
    services.fpl_client.compute_effective_ownership). around_rank=None -> elite
    (top-k) bracket. Returns (gw, {player_id: eo_percentage}), empty if unavailable."""
    latest_gw = (
        db.query(Event.id)
        .filter(Event.finished == True, Event.data_checked == True)
        .order_by(Event.id.desc())
        .first()
    )
    if not latest_gw:
        return 0, {}
    for try_gw in [latest_gw[0] + 1, latest_gw[0]]:
        try:
            eo_data, n = await compute_effective_ownership(try_gw, k=100, around_rank=around_rank)
            if eo_data and n > 0:
                return try_gw, eo_data
        except Exception:
            pass
    return latest_gw[0] + 1, {}


# Bump when training logic / features change, to invalidate the on-disk models.
MODEL_VERSION = 10  # v10: position-aware served xP (MID/FWD unblended dist mean, GK/DEF keep blend) — _blend_xp dragged attackers toward the baseline
_MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "models")


def _models_cache_path(gw: int) -> str:
    return os.path.join(_MODELS_DIR, f"models_v{MODEL_VERSION}_gw{gw}.pkl")


def _get_live_models(db: Session) -> dict:
    """Train models once per GW. Cache in-process AND on disk, so a server
    restart (frequent with --reload) doesn't re-pay the ~2-3 min training on the
    historical-pooled 88k-row set. Training runs only when the GW advances or a
    sync invalidates the cache."""
    global _cached_models, _cached_models_gw
    import pickle
    from app.models import Event
    latest_gw = (
        db.query(Event.id)
        .filter(Event.finished == True, Event.data_checked == True)
        .order_by(Event.id.desc())
        .first()
    )
    current_gw = latest_gw[0] if latest_gw else 0

    if _cached_models is not None and _cached_models_gw == current_gw:
        return _cached_models

    # Disk cache (survives restarts)
    path = _models_cache_path(current_gw)
    if os.path.exists(path):
        try:
            with open(path, "rb") as f:
                _cached_models = pickle.load(f)
            _cached_models_gw = current_gw
            return _cached_models
        except Exception:
            pass  # fall through to retrain

    _cached_models = train_live_models(db)
    _cached_models_gw = current_gw
    try:
        os.makedirs(_MODELS_DIR, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(_cached_models, f)
    except Exception:
        pass
    return _cached_models


def _get_cached_horizon(db: Session, horizon: int) -> dict:
    """Cache horizon xP keyed on (GW, availability). build_horizon_xp scores
    with live status/chance_of_playing, so GW-only keying would freeze injury
    news here too — invalidate when availability changes (e.g. a sync)."""
    global _cached_horizon, _cached_horizon_gw
    key = (_current_finished_gw(db), _availability_fingerprint(db))

    if _cached_horizon_gw == key and horizon in _cached_horizon:
        return _cached_horizon[horizon]

    # Key changed — clear all cached horizons
    if _cached_horizon_gw != key:
        _cached_horizon = {}
        _cached_horizon_gw = key

    # Pass cached models to avoid re-training
    models = _get_live_models(db)
    result = build_horizon_xp(db, horizon=horizon, models=models)
    _cached_horizon[horizon] = result
    return result


def _compute_all_xp(db: Session) -> tuple[list[dict], dict[int, float], dict[int, dict]]:
    """Build next-GW feature rows, score with trained models.
    Returns (rows, {player_id: xp}, {player_id: breakdown}).

    Memoized per GW: every analytics endpoint calls this, and it was being
    recomputed (~3s, plus a 15s fallback) on each request against one sync
    worker. Invalidated by _invalidate_model_cache on sync."""
    global _cached_all_xp, _cached_all_xp_gw
    # Key on availability too: next-GW xP reads live status/chance_of_playing,
    # which sync refreshes between GWs. GW-only keying froze injury news.
    key = (_current_finished_gw(db), _availability_fingerprint(db))
    if _cached_all_xp is not None and _cached_all_xp_gw == key:
        return _cached_all_xp

    models = _get_live_models(db)
    next_rows = build_next_gw_features(db)

    if next_rows and models:
        player_xps, breakdowns = predict_xp_with_models(models, next_rows)
        result = (next_rows, player_xps, breakdowns)
    else:
        # Fallback: use last completed GW
        rows = _get_cached_feature_rows(db)
        if not rows:
            result = ([], {}, {})
        else:
            max_gw = max(r["event"] for r in rows)
            latest = [r for r in rows if r["event"] == max_gw]
            if models:
                player_xps, breakdowns = predict_xp_with_models(models, latest)
                result = (latest, player_xps, breakdowns)
            else:
                result = (latest, {}, {})

    _cached_all_xp = result
    _cached_all_xp_gw = key
    return result


def _get_pmf_data(db: Session) -> dict:
    """Per-fixture points pmfs + per-player served-xP shift for the Monte Carlo rank
    engine ({"pmfs", "shift", "points"}). Heavy — reruns prediction with
    collect_pmfs — so memoized on the same key as _compute_all_xp and cleared
    alongside it by _invalidate_feature_cache."""
    global _cached_pmf_data, _cached_pmf_data_gw
    key = (_current_finished_gw(db), _availability_fingerprint(db))
    if _cached_pmf_data is not None and _cached_pmf_data_gw == key:
        return _cached_pmf_data
    xp_rows = _compute_all_xp(db)[0]
    models = _get_live_models(db)
    if models and xp_rows:
        _, _, pmf_data = predict_xp_with_models(models, xp_rows, collect_pmfs=True)
    else:
        pmf_data = {"pmfs": {}, "shift": {}, "points": None}
    _cached_pmf_data = pmf_data
    _cached_pmf_data_gw = key
    return pmf_data


class PlayerXP(BaseModel):
    player_id: int
    web_name: str
    position: str
    team: str
    now_cost: int
    ownership: float
    xp: float
    differential_value: float = 0.0
    breakdown: dict
    opponent: str = ""
    is_home: bool = False
    event: int = 0

    model_config = {"from_attributes": True}


@router.get("/xp", response_model=list[PlayerXP])
def get_xp(db: Session = Depends(get_db)):
    latest, player_xps, breakdowns = _compute_all_xp(db)
    if not latest:
        return []

    players = {p.id: p for p in db.query(Player).all()}
    teams = {t.id: t.short_name for t in db.query(Team).all()}

    seen = set()
    results = []
    for r in latest:
        pid = r["player_id"]
        p = players.get(pid)
        if not p:
            continue
        if pid in seen:
            continue
        seen.add(pid)

        xp_breakdown = breakdowns.get(pid, {})
        xp_val = player_xps.get(pid, 0)

        opp = r.get("opponent", "")
        is_home = r.get("is_home", 0) > 0.5

        ownership = float(p.selected_by_percent or 0)
        diff_val = xp_val * (1 - ownership / 100)

        results.append(PlayerXP(
            player_id=pid,
            web_name=p.web_name,
            position=POS_NAMES[p.element_type],
            team=teams.get(p.team, "?"),
            now_cost=p.now_cost,
            ownership=ownership,
            xp=xp_val,
            differential_value=round(diff_val, 2),
            breakdown=xp_breakdown,
            opponent=opp,
            is_home=is_home,
            event=r.get("event", 0),
        ))

    results.sort(key=lambda r: r.xp, reverse=True)
    return results


def _filter_signals(
    data: list[dict],
    db: Session,
    min_ownership: float,
    min_start_rate: float,
    min_appearances: int,
) -> list[dict]:
    """Filter signal results to relevant players only."""
    players = {p.id: p for p in db.query(Player).all()}

    # Pre-compute start rates and appearance counts from player_fixtures
    from sqlalchemy import func as sqlfunc
    stats = (
        db.query(
            PlayerFixture.player_id,
            sqlfunc.count(PlayerFixture.fixture_id).label("appearances"),
            sqlfunc.avg(PlayerFixture.starts).label("start_rate"),
        )
        .filter(PlayerFixture.minutes > 0)
        .group_by(PlayerFixture.player_id)
        .all()
    )
    player_stats = {s.player_id: {"appearances": s.appearances, "start_rate": float(s.start_rate or 0)} for s in stats}

    filtered = []
    for row in data:
        pid = row["player_id"]
        player = players.get(pid)
        if not player:
            continue

        ownership = float(player.selected_by_percent or 0)
        if ownership < min_ownership:
            continue

        ps = player_stats.get(pid, {"appearances": 0, "start_rate": 0})
        if ps["appearances"] < min_appearances:
            continue
        if ps["start_rate"] < min_start_rate:
            continue

        filtered.append(row)

    return filtered


def _compute_player_signals(db: Session, player_xps: dict) -> dict[int, dict]:
    """Single priority signal per player for badge display.
    Returns {player_id: {"signal": str, "detail": str}}."""
    players = {p.id: p for p in db.query(Player).all()}

    xp_vals = [v for v in player_xps.values() if v > 0]
    xp_median = sorted(xp_vals)[len(xp_vals) // 2] if xp_vals else 2.0

    luck_data = compute_form_vs_luck(db)
    luck_map: dict[int, dict] = {}
    for row in luck_data:
        pid = row["player_id"]
        xp = player_xps.get(pid, 0)
        over = row["overperformance_p90"]
        if over < -0.3 and xp >= xp_median:
            luck_map[pid] = {"signal": "unlucky_buy", "detail": f"xG underperforming by {abs(over):.2f}/90"}
        elif over > 0.3 and xp < xp_median:
            luck_map[pid] = {"signal": "lucky_sell", "detail": f"xG overperforming by {over:.2f}/90"}
        elif over < -0.3:
            luck_map[pid] = {"signal": "unlucky", "detail": f"xG underperforming by {abs(over):.2f}/90"}
        elif over > 0.3:
            luck_map[pid] = {"signal": "lucky", "detail": f"xG overperforming by {over:.2f}/90"}

    riser_data = compute_risers(db)
    riser_map: dict[int, dict] = {}
    for row in riser_data:
        if row["signal"] == "rising":
            riser_map[row["player_id"]] = {"signal": "rising", "detail": f"mins +{row['minutes_delta']:.0f}, starts +{row['start_rate_delta']:.0%}"}
        elif row["signal"] == "falling":
            riser_map[row["player_id"]] = {"signal": "falling", "detail": f"mins {row['minutes_delta']:.0f}, starts {row['start_rate_delta']:.0%}"}

    signals: dict[int, dict] = {}
    for pid, p in players.items():
        if p.status == "s":
            signals[pid] = {"signal": "suspended", "detail": p.news or "Suspended"}
            continue
        if p.status == "d":
            signals[pid] = {"signal": "doubtful", "detail": p.news or "Doubtful"}
            continue
        if p.status == "i":
            chance = p.chance_of_playing_next_round
            if chance is not None and chance < 75:
                signals[pid] = {"signal": "injured", "detail": p.news or f"{chance}% chance"}
                continue

        if pid in luck_map and luck_map[pid]["signal"] in ("lucky_sell", "unlucky_buy"):
            signals[pid] = luck_map[pid]
            continue
        if pid in riser_map:
            signals[pid] = riser_map[pid]
            continue
        if pid in luck_map:
            signals[pid] = luck_map[pid]
            continue

        own = float(p.selected_by_percent or 0)
        xp = player_xps.get(pid, 0)
        if own < 10 and xp > xp_median:
            signals[pid] = {"signal": "differential", "detail": f"{own:.0f}% owned, {xp:.1f} xP"}

    return signals


def _build_fixture_map(db: Session, event: int, teams_map: dict) -> dict[int, dict]:
    """Build {team_id: {opponent, is_home}} for a given GW."""
    fixtures = db.query(Fixture).filter(Fixture.event == event).all()
    fixture_status: dict[int, dict] = {}
    for f in fixtures:
        fixture_status[f.team_h] = {
            "opponent": teams_map.get(f.team_a, "?"),
            "is_home": True,
        }
        fixture_status[f.team_a] = {
            "opponent": teams_map.get(f.team_h, "?"),
            "is_home": False,
        }
    return fixture_status


def _compute_player_enrichment(
    db: Session,
    player_ids: list[int],
    players_db: dict[int, "Player"],
    teams_map: dict[int, str],
    bootstrap_elements: list[dict] | None = None,
) -> dict[int, dict]:
    """Compute risk, price direction, and set-piece flags for a set of players.

    Returns {player_id: {risk_score, risk_flags, price_direction, price_confidence, set_pieces}}.
    """
    fdr_data = compute_fdr(db)
    team_next_fdr: dict[int, list[int]] = {}
    for item in fdr_data:
        tid_h = item["team_h_id"]
        tid_a = item["team_a_id"]
        team_next_fdr.setdefault(tid_h, []).append(item.get("fdr_home", 3))
        team_next_fdr.setdefault(tid_a, []).append(item.get("fdr_away", 3))

    latest_event = db.query(Event).filter(
        Event.finished == True, Event.data_checked == True
    ).order_by(Event.id.desc()).first()
    current_gw = latest_event.id if latest_event else 1

    # Price direction lookup from bootstrap
    price_lookup: dict[int, dict] = {}
    if bootstrap_elements:
        for el in bootstrap_elements:
            ownership = float(el.get("selected_by_percent", 0) or 0)
            net = el.get("transfers_in_event", 0) - el.get("transfers_out_event", 0)
            velocity = net / max(ownership, 0.1)
            direction = None
            confidence = None
            if net > 0 and velocity > 0.5:
                direction = "rising"
                confidence = "high" if velocity > 5.0 else ("medium" if velocity > 2.0 else "low")
            elif net < 0 and velocity < -0.5:
                direction = "falling"
                confidence = "high" if velocity < -5.0 else ("medium" if velocity < -2.0 else "low")
            if direction:
                price_lookup[el["id"]] = {"direction": direction, "confidence": confidence}

    result: dict[int, dict] = {}
    for pid in player_ids:
        p = players_db.get(pid)
        if not p:
            continue

        # --- Risk ---
        risk_score = 0
        risk_flags = []

        yc = p.yellow_cards or 0
        if yc >= 4:
            risk_flags.append("suspension" if yc == 4 else "yellow_cards")
            risk_score += 35 if yc == 4 else 15

        if p.status and p.status != "a":
            risk_flags.append(p.status)
            if p.status in ("i", "s", "n"):
                risk_score += 40
            elif p.chance_of_playing_next_round is not None and p.chance_of_playing_next_round < 50:
                risk_score += 30
            else:
                risk_score += 15

        recent_pf = (
            db.query(PlayerFixture)
            .filter(
                PlayerFixture.player_id == pid,
                PlayerFixture.event >= current_gw - 5,
                PlayerFixture.event <= current_gw,
            )
            .all()
        )
        if recent_pf and len(recent_pf) >= 3:
            starts = sum(1 for pf in recent_pf if pf.starts)
            if starts / len(recent_pf) < 0.5:
                risk_flags.append("rotation")
                risk_score += 25 if starts / len(recent_pf) < 0.3 else 15

        next_fdrs = team_next_fdr.get(p.team, [])[:3]
        if next_fdrs:
            avg_fdr = sum(next_fdrs) / len(next_fdrs)
            hard_count = sum(1 for f in next_fdrs if f >= 4)
            if hard_count >= 2 or avg_fdr >= 4:
                risk_flags.append("hard_fixtures")
                risk_score += 20 if avg_fdr >= 4.5 else 10

        risk_score = min(risk_score, 100)

        # --- Set pieces ---
        sp = []
        if p.penalties_order is not None and p.penalties_order == 1:
            sp.append("pens")
        if p.corners_and_indirect_freekicks_order is not None and p.corners_and_indirect_freekicks_order <= 2:
            sp.append("corners")
        if p.direct_freekicks_order is not None and p.direct_freekicks_order <= 2:
            sp.append("fks")

        # --- Price ---
        price_info = price_lookup.get(pid, {})

        result[pid] = {
            "risk_score": risk_score,
            "risk_flags": risk_flags,
            "price_direction": price_info.get("direction"),
            "price_confidence": price_info.get("confidence"),
            "set_pieces": sp if sp else None,
        }

    return result


@router.get("/player-signals")
def get_player_signals(db: Session = Depends(get_db)):
    """Single priority signal per player for badge display."""
    _, player_xps, _ = _compute_all_xp(db)
    signals = _compute_player_signals(db, player_xps)
    return {"signals": signals}


@router.get("/form-vs-luck")
def get_form_vs_luck(
    db: Session = Depends(get_db),
    min_ownership: float = Query(1.0, ge=0, description="Min ownership %"),
    min_start_rate: float = Query(0.3, ge=0, le=1, description="Min start rate (0-1)"),
    min_appearances: int = Query(3, ge=1, description="Min appearances with minutes"),
):
    raw = compute_form_vs_luck(db)
    filtered = _filter_signals(raw, db, min_ownership, min_start_rate, min_appearances)
    _, player_xps, _ = _compute_all_xp(db)
    xp_vals = [player_xps.get(r["player_id"], 0.0) for r in filtered]
    xp_median = sorted(xp_vals)[len(xp_vals) // 2] if xp_vals else 2.0
    for row in filtered:
        xp = player_xps.get(row["player_id"], 0.0)
        row["xp"] = round(xp, 2)
        over = row["overperformance_p90"]
        if over < -0.3 and xp >= xp_median:
            row["value_signal"] = "unlucky_buy"
        elif over > 0.3 and xp < xp_median:
            row["value_signal"] = "lucky_sell"
        elif over < -0.3:
            row["value_signal"] = "unlucky"
        elif over > 0.3:
            row["value_signal"] = "lucky"
        else:
            row["value_signal"] = "fair"
    return filtered


@router.get("/risers")
def get_risers(
    db: Session = Depends(get_db),
    min_ownership: float = Query(1.0, ge=0, description="Min ownership %"),
    min_start_rate: float = Query(0.3, ge=0, le=1, description="Min start rate (0-1)"),
    min_appearances: int = Query(3, ge=1, description="Min appearances with minutes"),
):
    raw = compute_risers(db)
    filtered = _filter_signals(raw, db, min_ownership, min_start_rate, min_appearances)
    _, player_xps, _ = _compute_all_xp(db)
    xp_vals = [player_xps.get(r["player_id"], 0.0) for r in filtered]
    xp_mean = sum(xp_vals) / max(len(xp_vals), 1)
    xp_std = (sum((v - xp_mean) ** 2 for v in xp_vals) / max(len(xp_vals), 1)) ** 0.5 if xp_vals else 1.0
    for row in filtered:
        xp = player_xps.get(row["player_id"], 0.0)
        row["xp"] = round(xp, 2)
        xp_z = (xp - xp_mean) / max(xp_std, 0.1)
        row["adjusted_score"] = round(row["riser_score"] * 0.6 + xp_z * 0.1 * 0.4, 4)
        if row["adjusted_score"] > 0.1:
            row["signal"] = "rising"
        elif row["adjusted_score"] < -0.1:
            row["signal"] = "falling"
        else:
            row["signal"] = "stable"
    return filtered


@router.get("/team-momentum")
def get_team_momentum(db: Session = Depends(get_db)):
    return compute_team_momentum(db)


@router.get("/fixtures")
def get_all_fixtures(db: Session = Depends(get_db)):
    """All PL fixtures with team names, scores, and live-computed FDR."""
    fixtures = db.query(Fixture).order_by(Fixture.event, Fixture.kickoff_time).all()
    teams = {t.id: t.short_name for t in db.query(Team).all()}

    # Compute live FDR for upcoming fixtures and merge in
    fdr_results = compute_fdr(db)
    fdr_map = {r["fixture_id"]: r for r in fdr_results}

    results = []
    for f in fixtures:
        fdr = fdr_map.get(f.id, {})
        results.append({
            "id": f.id,
            "event": f.event,
            "team_h": teams.get(f.team_h, "?"),
            "team_a": teams.get(f.team_a, "?"),
            "team_h_score": f.team_h_score,
            "team_a_score": f.team_a_score,
            "kickoff_time": f.kickoff_time.isoformat() if f.kickoff_time else None,
            "finished": f.finished,
            "fdr_home": fdr.get("fdr_home") or f.fdr_home,
            "fdr_away": fdr.get("fdr_away") or f.fdr_away,
        })
    return results


@router.get("/fixture-difficulty")
def get_fixture_difficulty(db: Session = Depends(get_db)):
    return compute_fdr(db)


@router.get("/team-rankings")
def get_team_rankings_endpoint(db: Session = Depends(get_db)):
    return get_team_rankings(db)


@router.get("/optimal-squad")
def get_optimal_squad(
    db: Session = Depends(get_db),
    horizon: int = Query(1, ge=1, le=10, description="GWs to plan ahead"),
):
    """Optimal 15-man squad. horizon=1 (default) uses next-GW xP only.
    horizon>1 uses discounted multi-GW xP (better for wildcard planning)."""
    if horizon <= 1:
        _, player_xps, _ = _compute_all_xp(db)
        if not player_xps:
            return {"status": "No data", "squad": []}
        return optimise_squad(player_xps, db)
    else:
        horizon_data = _get_cached_horizon(db, horizon)
        if not horizon_data["total"]:
            return {"status": "No data", "squad": []}
        return optimise_squad_horizon(horizon_data, db, mode="wildcard")


@router.get("/transfer-plan")
async def get_transfer_plan(
    manager_id: int = Query(..., description="FPL manager ID"),
    horizon: int = Query(TRANSFER_HORIZON, ge=1, le=10),
    max_transfers: int = Query(5, ge=1, le=10),
    db: Session = Depends(get_db),
):
    """Recommend transfers from current squad, optimised over the horizon.
    Accounts for hit cost — only suggests hits when horizon xP gain exceeds -4."""
    try:
        info, picks = await _get_current_squad(manager_id, db)
    except Exception as e:
        return {"error": f"Could not fetch squad: {e}"}

    squad_ids = [pick["element"] for pick in picks]
    # FPL API: last_deadline_bank is in tenths of a million
    bank = info.get("last_deadline_bank", 0)
    # Free transfers: not directly in /entry/, but history has event_transfers.
    # Default to 1; the user can override via query param if needed.
    free_transfers_param = 1
    try:
        from app.services.fpl_client import get_manager_history
        history = await get_manager_history(manager_id)
        current = history.get("current", [])
        if current:
            last_gw = current[-1]
            # If they made 0 transfers last GW, they banked one (max 5 since 2024-25)
            made = last_gw.get("event_transfers", 0)
            # Rough heuristic: 1 base + banked (capped at 5)
            free_transfers_param = min(5, max(1, 2 - made))
    except Exception:
        pass

    horizon_data = _get_cached_horizon(db, horizon)
    if not horizon_data["total"]:
        return {"error": "No xP data — sync first"}

    result = optimise_transfers(
        current_squad=squad_ids,
        horizon_data=horizon_data,
        db=db,
        bank=bank,
        free_transfers=free_transfers_param,
        max_transfers=max_transfers,
    )

    # Enrich with player names for the squad summary
    players_db = {p.id: p for p in db.query(Player).all()}
    teams_map = {t.id: t.short_name for t in db.query(Team).all()}

    result["bank"] = bank
    result["manager_id"] = manager_id
    return result


@router.get("/wildcard-plan")
async def get_wildcard_plan(
    manager_id: int = Query(..., description="FPL manager ID"),
    db: Session = Depends(get_db),
):
    """Plan a wildcard: show optimal squad, who to keep/sell/buy,
    and whether the WC is worth playing now."""
    try:
        info, picks = await _get_current_squad(manager_id, db)
    except Exception as e:
        return {"error": f"Could not fetch squad: {e}"}

    squad_ids = [pick["element"] for pick in picks]
    # WC budget = squad sale value + bank (last_deadline values, in tenths)
    budget = info.get("last_deadline_value", 1000) + info.get("last_deadline_bank", 0)

    horizon_data = _get_cached_horizon(db, WILDCARD_HORIZON)
    if not horizon_data["total"]:
        return {"error": "No xP data — sync first"}

    result = plan_wildcard(
        current_squad=squad_ids,
        horizon_data=horizon_data,
        db=db,
        budget=budget,
    )
    result["manager_id"] = manager_id
    return result


@router.get("/captaincy")
def get_captaincy_picks(
    db: Session = Depends(get_db),
    top_n: int = Query(20, ge=1, le=100),
):
    """Captain picks ranked by captain value = 2*xP + haul_bonus * P(haul) + ceiling upside."""
    next_rows, player_xps, breakdowns = _compute_all_xp(db)
    if not next_rows:
        return []

    # P(haul) is the native distributional probability from compute_points_distribution
    # (attached to each breakdown as "p_haul"), not a separately-trained classifier.
    # The old GradientBoosting haul classifier was retired: an A/B showed it picked
    # the identical captain every GW (2*xP + ceiling dominate the ranking), and the
    # distributional p_haul is calibrated + monotonic — one native P(haul) instead of
    # two divergent definitions.
    players = {p.id: p for p in db.query(Player).all()}
    teams = {t.id: t.short_name for t in db.query(Team).all()}

    results = []
    for pid, xp in player_xps.items():
        p = players.get(pid)
        if not p:
            continue
        p_haul = breakdowns.get(pid, {}).get("p_haul", 0.0)
        ownership = float(p.selected_by_percent or 0)
        captain_xp = 2 * xp

        player_rows = [r for r in next_rows if r["player_id"] == pid]
        goal_threat = max((r.get("xg_per90", 0) + r.get("goals_per90", 0) for r in player_rows), default=0.0)
        ceiling = breakdowns.get(pid, {}).get("ceiling", xp)
        captain_value = _captain_value(xp, p_haul, ownership,
                                       element_type=p.element_type, goal_threat=goal_threat,
                                       ceiling=ceiling)
        opp = player_rows[0].get("opponent", "") if player_rows else ""
        is_home = player_rows[0].get("is_home", 0) > 0.5 if player_rows else False

        diff_val = xp * (1 - ownership / 100)
        captain_diff = captain_xp * (1 - ownership / 100)

        bd = breakdowns.get(pid, {})
        floor = bd.get("floor", xp)
        std = bd.get("pred_std", 0.0)

        results.append({
            "player_id": pid,
            "web_name": p.web_name,
            "position": POS_NAMES.get(p.element_type, "?"),
            "team": teams.get(p.team, "?"),
            "xp": round(xp, 2),
            "captain_xp": round(captain_xp, 2),
            "p_haul": round(p_haul, 3),
            "ownership": round(ownership, 1),
            "captain_value": round(captain_value, 2),
            "differential_value": round(diff_val, 2),
            "captain_diff": round(captain_diff, 2),
            "opponent": opp,
            "is_home": is_home,
            # Distributional range — the upside/downside behind the pick
            "ceiling": round(ceiling, 1),
            "floor": round(floor, 1),
            "std": round(std, 2),
            "_xp": xp, "_std": std,  # internal, for head-to-head confidence
        })

    results.sort(key=lambda r: r["captain_value"], reverse=True)
    out = results[:top_n]

    # Decision confidence: captaincy is one decision — who to armband. The useful
    # read is the top pick vs the runner-up ("captain X, 68% chance he outscores
    # your next option"). Lower rows are ranked by captain_value (ceiling/haul
    # weighted), so a raw-points head-to-head there contradicts the order and only
    # confuses — so confidence is surfaced on the top pick alone.
    if len(out) >= 2:
        top, nxt = out[0], out[1]
        p_beat = _prob_beats(top["_xp"], top["_std"], nxt["_xp"], nxt["_std"])
        top["confidence_vs_next"] = round(p_beat, 3)
        top["beats_next_name"] = nxt["web_name"]
        if p_beat < 0.5:
            # Ranked #1 on ceiling/P(haul) despite a lower mean than the runner-up.
            # Don't show a sub-50% number that contradicts the recommendation —
            # name it for what it is: a higher-variance swing for the armband.
            top["confidence_label"] = "upside pick"
        else:
            top["confidence_label"] = _confidence_label(p_beat)
    for r in out:
        for k in ("_xp", "_std"):
            r.pop(k, None)
    return out


@router.get("/manager-info/{manager_id}")
async def get_manager_profile(manager_id: int):
    """Lightweight manager profile from FPL API."""
    try:
        info = await get_manager_info(manager_id)
        return {
            "manager_name": f"{info.get('player_first_name', '')} {info.get('player_last_name', '')}".strip(),
            "team_name": info.get("name", ""),
            "overall_rank": info.get("summary_overall_rank"),
            "overall_points": info.get("summary_overall_points"),
            "started_event": info.get("started_event"),
            "favourite_team": info.get("favourite_team"),
        }
    except Exception as e:
        return {"error": str(e)}


@router.get("/my-team/{manager_id}")
async def get_my_team(manager_id: int, db: Session = Depends(get_db)):
    """Show the manager's squad from the last finished GW (what they actually fielded)."""
    try:
        info = await get_manager_info(manager_id)
        bootstrap = await get_bootstrap()
        events = bootstrap.get("events", [])
        current_ev = next((e for e in events if e["is_current"]), None)
        if current_ev and current_ev["finished"]:
            last_gw = current_ev["id"]
        elif current_ev:
            last_gw = current_ev["id"]
        else:
            last_gw = info.get("current_event", 1)
        picks_data = await get_manager_picks(manager_id, last_gw)
        picks = picks_data["picks"]
    except Exception as e:
        return {"error": f"Could not fetch team: {e}"}

    current_gw = last_gw
    players_db = {p.id: p for p in db.query(Player).all()}
    teams_map = {t.id: t.short_name for t in db.query(Team).all()}

    _, player_xps, _ = _compute_all_xp(db)
    signals = _compute_player_signals(db, player_xps)
    next_gw = current_gw + 1
    fixture_map = _build_fixture_map(db, next_gw, teams_map)

    squad = []
    for pick in picks:
        pid = pick["element"]
        p = players_db.get(pid)
        if not p:
            continue
        own = float(p.selected_by_percent or 0)
        xp_val = round(player_xps.get(pid, 0), 2)
        team_short = teams_map.get(p.team, "?")
        fix = fixture_map.get(p.team, {})
        squad.append({
            "player_id": pid,
            "web_name": p.web_name,
            "position": POS_NAMES.get(p.element_type, "?"),
            "element_type": p.element_type,
            "team": team_short,
            "team_color": TEAM_COLORS.get(team_short, "#666666"),
            "cost": p.now_cost,
            "xp": xp_val,
            "ownership": round(own, 1),
            "differential_value": round(xp_val * (1 - own / 100), 2),
            "total_points": p.total_points,
            "is_captain": pick["is_captain"],
            "is_vice_captain": pick["is_vice_captain"],
            "multiplier": pick["multiplier"],
            "starting": pick["position"] <= 11,
            "opponent": fix.get("opponent", ""),
            "is_home": fix.get("is_home", False),
            "signal": (signals.get(pid) or {}).get("signal"),
            "signal_detail": (signals.get(pid) or {}).get("detail"),
        })

    squad.sort(key=lambda s: (not s["starting"], s["element_type"], -s["xp"]))

    total_value = sum(s["cost"] for s in squad)
    starting_xp = sum(s["xp"] * s["multiplier"] for s in squad if s["starting"])

    active_chip = picks_data.get("active_chip")

    return {
        "manager_name": f"{info.get('player_first_name', '')} {info.get('player_last_name', '')}".strip(),
        "team_name": info.get("name", ""),
        "overall_rank": info.get("summary_overall_rank"),
        "overall_points": info.get("summary_overall_points"),
        "gameweek": current_gw,
        "active_chip": active_chip,
        "bank": info.get("last_deadline_bank", 0),
        "total_value": total_value,
        "starting_xp": round(starting_xp, 2),
        "squad": squad,
    }


@router.get("/live-team/{manager_id}")
async def get_live_team(manager_id: int, db: Session = Depends(get_db)):
    """Live GW tracker — actual points accumulating alongside pre-match xP."""
    latest_finished = (
        db.query(Event.id)
        .filter(Event.finished == True, Event.data_checked == True)
        .order_by(Event.id.desc())
        .first()
    )
    if not latest_finished:
        return {"error": "No finished gameweeks"}
    next_gw_ev = (
        db.query(Event)
        .filter(Event.id == latest_finished[0] + 1)
        .first()
    )
    if next_gw_ev and not next_gw_ev.finished:
        current_gw = next_gw_ev.id
    else:
        current_gw = latest_finished[0]

    try:
        info = await get_manager_info(manager_id)
        picks_data = await get_manager_picks(manager_id, current_gw)
        live_data = await get_live_gw_data(current_gw)
    except Exception as e:
        return {"error": f"Could not fetch live data: {e}"}

    live_stats = {}
    for el in live_data.get("elements", []):
        live_stats[el["id"]] = el.get("stats", {})

    entry_history = picks_data.get("entry_history", {})
    picks = picks_data["picks"]
    players_db = {p.id: p for p in db.query(Player).all()}
    teams_map = {t.id: t.short_name for t in db.query(Team).all()}

    _, player_xps, _ = _compute_all_xp(db)
    signals = _compute_player_signals(db, player_xps)

    try:
        eo_data, _ = await compute_effective_ownership(
            current_gw, k=100, around_rank=info.get("summary_overall_rank")
        )
    except Exception:
        eo_data = {}

    gw_fixtures = (
        db.query(Fixture)
        .filter(Fixture.event == current_gw)
        .all()
    )
    fixture_status = {}
    for f in gw_fixtures:
        fixture_status[f.team_h] = {
            "opponent": teams_map.get(f.team_a, "?"),
            "is_home": True,
            "finished": f.finished,
            "started": f.finished or (f.kickoff_time is not None),
            "score": f"{f.team_h_score or 0}-{f.team_a_score or 0}" if f.finished or f.team_h_score is not None else None,
        }
        fixture_status[f.team_a] = {
            "opponent": teams_map.get(f.team_h, "?"),
            "is_home": False,
            "finished": f.finished,
            "started": f.finished or (f.kickoff_time is not None),
            "score": f"{f.team_h_score or 0}-{f.team_a_score or 0}" if f.finished or f.team_h_score is not None else None,
        }

    squad = []
    for pick in picks:
        pid = pick["element"]
        p = players_db.get(pid)
        if not p:
            continue
        stats = live_stats.get(pid, {})
        fix = fixture_status.get(p.team, {})
        live_pts = stats.get("total_points", 0)
        live_mins = stats.get("minutes", 0)
        live_goals = stats.get("goals_scored", 0)
        live_assists = stats.get("assists", 0)
        live_cs = stats.get("clean_sheets", 0)
        live_bonus = stats.get("bonus", 0)
        live_saves = stats.get("saves", 0)
        live_yc = stats.get("yellow_cards", 0)
        live_rc = stats.get("red_cards", 0)
        live_bps = stats.get("bps", 0)

        multiplier = pick["multiplier"]
        effective_pts = live_pts * multiplier
        own = float(p.selected_by_percent or 0)
        xp_val = round(player_xps.get(pid, 0), 2)
        team_short = teams_map.get(p.team, "?")

        squad.append({
            "player_id": pid,
            "web_name": p.web_name,
            "position": POS_NAMES.get(p.element_type, "?"),
            "element_type": p.element_type,
            "team": team_short,
            "team_color": TEAM_COLORS.get(team_short, "#666666"),
            "cost": p.now_cost,
            "xp": xp_val,
            "ownership": round(own, 1),
            "effective_ownership": round(eo_data.get(pid, own), 1),
            "differential_value": round(xp_val * (1 - own / 100), 2),
            "live_points": live_pts,
            "effective_points": effective_pts,
            "is_captain": pick["is_captain"],
            "is_vice_captain": pick["is_vice_captain"],
            "multiplier": multiplier,
            "starting": pick["position"] <= 11,
            "bench_order": pick["position"] - 11 if pick["position"] > 11 else 0,
            "opponent": fix.get("opponent", ""),
            "is_home": fix.get("is_home", False),
            "match_started": fix.get("started", False),
            "match_finished": fix.get("finished", False),
            "match_score": fix.get("score"),
            "signal": (signals.get(pid) or {}).get("signal"),
            "signal_detail": (signals.get(pid) or {}).get("detail"),
            "live_stats": {
                "minutes": live_mins,
                "goals": live_goals,
                "assists": live_assists,
                "clean_sheet": live_cs,
                "bonus": live_bonus,
                "saves": live_saves,
                "yellow_cards": live_yc,
                "red_cards": live_rc,
                "bps": live_bps,
            },
        })

    squad.sort(key=lambda s: (not s["starting"], s["bench_order"], s["element_type"]))

    total_live = sum(s["effective_points"] for s in squad if s["starting"])
    total_xp = sum(
        s["xp"] * s["multiplier"] for s in squad if s["starting"]
    )
    bench_pts = sum(s["live_points"] for s in squad if not s["starting"])

    auto_subs = []
    starters = [s for s in squad if s["starting"]]
    bench = [s for s in squad if not s["starting"]]
    for st in starters:
        if st["live_stats"]["minutes"] == 0 and st["match_finished"]:
            for b in bench:
                if b["live_stats"]["minutes"] > 0 and b not in [a["in"] for a in auto_subs]:
                    auto_subs.append({
                        "out": st["web_name"],
                        "in": b["web_name"],
                        "in_points": b["live_points"],
                    })
                    break

    all_finished = all(s["match_finished"] for s in squad)
    any_started = any(s["match_started"] for s in squad)

    # EO analysis: rank impact per player
    eo_analysis = []
    if eo_data:
        for s in squad:
            if not s["starting"]:
                continue
            pid = s["player_id"]
            eo = eo_data.get(pid, float(players_db[pid].selected_by_percent or 0))
            pts = s["live_points"]
            mult = s["multiplier"]
            # Rank impact = points * multiplier * (1 - EO/100)
            # Positive = you gain rank, negative = you lose rank
            rank_impact = round(pts * mult * (1 - eo / 100), 2) if eo > 0 else 0
            eo_analysis.append({
                "player_id": pid,
                "web_name": s["web_name"],
                "eo": round(eo, 1),
                "points": pts,
                "multiplier": mult,
                "rank_impact": rank_impact,
                "is_differential": eo < 30,
            })
        eo_analysis.sort(key=lambda x: x["rank_impact"], reverse=True)

    return {
        "manager_name": f"{info.get('player_first_name', '')} {info.get('player_last_name', '')}".strip(),
        "team_name": info.get("name", ""),
        "gameweek": current_gw,
        "total_live_points": total_live,
        "total_xp": round(total_xp, 2),
        "bench_points": bench_pts,
        "auto_subs": auto_subs,
        "is_live": any_started and not all_finished,
        "all_finished": all_finished,
        "overall_rank": info.get("summary_overall_rank"),
        "gw_rank": entry_history.get("rank"),
        "gw_points": entry_history.get("points"),
        "total_points": info.get("summary_overall_points"),
        "squad": squad,
        "eo_analysis": eo_analysis,
    }


@router.get("/pick-team/{manager_id}")
async def get_pick_team(
    manager_id: int,
    db: Session = Depends(get_db),
    free_transfers: int = Query(1, ge=0, le=5),
):
    """Optimal starting XI from your squad, bench order, captain pick, and top transfer suggestions."""
    try:
        info, picks = await _get_current_squad(manager_id, db)
    except Exception as e:
        return {"error": f"Could not fetch team: {e}"}

    bootstrap = await get_bootstrap()
    events = bootstrap.get("events", [])
    current_ev = next((e for e in events if e["is_current"]), None)
    next_ev = next((e for e in events if e["is_next"]), None)

    if current_ev and current_ev["finished"]:
        target_gw = next_ev["id"] if next_ev else current_ev["id"] + 1
        is_live = False
    elif current_ev:
        target_gw = (next_ev["id"] if next_ev else current_ev["id"]) + 1
        is_live = True
    else:
        target_gw = 1
        is_live = False

    players_db = {p.id: p for p in db.query(Player).all()}
    teams_map = {t.id: t.short_name for t in db.query(Team).all()}
    bank = info.get("last_deadline_bank", 0)

    _, player_xps, _ = _compute_all_xp(db)
    if not player_xps:
        return {"error": "No xP data available"}

    signals = _compute_player_signals(db, player_xps)
    fixture_map = _build_fixture_map(db, target_gw, teams_map)

    # Enrichment: risk, price direction, set pieces for squad + potential transfers
    try:
        bootstrap_elements = bootstrap.get("elements", [])
    except Exception:
        bootstrap_elements = []
    all_player_ids = [pick["element"] for pick in picks] + list(player_xps.keys())
    enrichment = _compute_player_enrichment(db, all_player_ids, players_db, teams_map, bootstrap_elements)

    squad = []
    for pick in picks:
        pid = pick["element"]
        p = players_db.get(pid)
        if not p:
            continue
        own = float(p.selected_by_percent or 0)
        xp_val = round(player_xps.get(pid, 0), 2)
        team_short = teams_map.get(p.team, "?")
        fix = fixture_map.get(p.team, {})
        enr = enrichment.get(pid, {})
        squad.append({
            "player_id": pid,
            "web_name": p.web_name,
            "position": POS_NAMES.get(p.element_type, "?"),
            "element_type": p.element_type,
            "team": team_short,
            "team_color": TEAM_COLORS.get(team_short, "#666666"),
            "cost": p.now_cost,
            "xp": xp_val,
            "ownership": round(own, 1),
            "differential_value": round(xp_val * (1 - own / 100), 2),
            "total_points": p.total_points,
            "is_captain": pick["is_captain"],
            "is_vice_captain": pick["is_vice_captain"],
            "current_starting": pick["position"] <= 11,
            "opponent": fix.get("opponent", ""),
            "is_home": fix.get("is_home", False),
            "signal": (signals.get(pid) or {}).get("signal"),
            "signal_detail": (signals.get(pid) or {}).get("detail"),
            "risk_score": enr.get("risk_score", 0),
            "risk_flags": enr.get("risk_flags", []),
            "price_direction": enr.get("price_direction"),
            "price_confidence": enr.get("price_confidence"),
            "set_pieces": enr.get("set_pieces"),
        })

    # Optimal XI: pick best 11 by xP respecting formation constraints (1 GK, 3-5 DEF, 2-5 MID, 1-3 FWD)
    gk = sorted([s for s in squad if s["element_type"] == 1], key=lambda s: -s["xp"])
    defs = sorted([s for s in squad if s["element_type"] == 2], key=lambda s: -s["xp"])
    mids = sorted([s for s in squad if s["element_type"] == 3], key=lambda s: -s["xp"])
    fwds = sorted([s for s in squad if s["element_type"] == 4], key=lambda s: -s["xp"])

    best_xi = None
    best_xp = -1
    min_slots = {2: 3, 3: 2, 4: 1}
    max_slots = {2: 5, 3: 5, 4: 3}
    for n_def in range(min_slots[2], min(max_slots[2], len(defs)) + 1):
        for n_fwd in range(min_slots[4], min(max_slots[4], len(fwds)) + 1):
            n_mid = 10 - n_def - n_fwd
            if n_mid < min_slots[3] or n_mid > max_slots[3] or n_mid > len(mids):
                continue
            xi = gk[:1] + defs[:n_def] + mids[:n_mid] + fwds[:n_fwd]
            total = sum(s["xp"] for s in xi)
            if total > best_xp:
                best_xp = total
                best_xi = xi

    if not best_xi:
        best_xi = squad[:11]

    xi_ids = {s["player_id"] for s in best_xi}
    bench = [s for s in squad if s["player_id"] not in xi_ids]
    bench.sort(key=lambda s: -s["xp"])

    # Captain: highest xP in starting XI
    captain_pick = max(best_xi, key=lambda s: s["xp"]) if best_xi else None
    vice_pick = sorted([s for s in best_xi if s != captain_pick], key=lambda s: -s["xp"])[0] if len(best_xi) > 1 else None

    for s in squad:
        s["recommended_starting"] = s["player_id"] in xi_ids
        s["recommended_captain"] = captain_pick and s["player_id"] == captain_pick["player_id"]
        s["recommended_vice"] = vice_pick and s["player_id"] == vice_pick["player_id"]
        s["bench_order"] = bench.index(s) + 1 if s in bench else 0

    # Changes from current picks
    changes = []
    for s in squad:
        if s["current_starting"] and not s["recommended_starting"]:
            changes.append({"type": "bench", "player": s["web_name"], "reason": f"xP {s['xp']:.2f} below XI threshold"})
        elif not s["current_starting"] and s["recommended_starting"]:
            changes.append({"type": "start", "player": s["web_name"], "reason": f"xP {s['xp']:.2f} above bench players"})
    if captain_pick:
        current_cap = next((s for s in squad if s["is_captain"]), None)
        if current_cap and current_cap["player_id"] != captain_pick["player_id"]:
            changes.append({
                "type": "captain",
                "player": captain_pick["web_name"],
                "reason": f"xP {captain_pick['xp']:.2f} vs current {current_cap['web_name']} ({current_cap['xp']:.2f})",
            })

    # Transfer package: greedy best N transfers using all FTs
    squad_ids = {s["player_id"] for s in squad}
    max_transfers = max(free_transfers, 1)
    transfer_package = _build_transfer_package(
        n_transfers=max_transfers,
        squad_ids=squad_ids,
        players_db=players_db,
        player_xps=player_xps,
        teams_map=teams_map,
        bank=bank,
        free_transfers=free_transfers,
    )
    for t in transfer_package:
        in_enr = enrichment.get(t.get("in_id"), {})
        out_enr = enrichment.get(t.get("out_id"), {})
        t["in_risk_score"] = in_enr.get("risk_score", 0)
        t["in_price_direction"] = in_enr.get("price_direction")
        t["in_set_pieces"] = in_enr.get("set_pieces")
        t["out_risk_score"] = out_enr.get("risk_score", 0)
        t["out_risk_flags"] = out_enr.get("risk_flags", [])
    total_hit = sum(t["hit"] for t in transfer_package)
    total_uplift = sum(t["net_uplift"] for t in transfer_package)

    squad.sort(key=lambda s: (not s["recommended_starting"], s["bench_order"], s["element_type"], -s["xp"]))

    return {
        "manager_name": f"{info.get('player_first_name', '')} {info.get('player_last_name', '')}".strip(),
        "team_name": info.get("name", ""),
        "gameweek": target_gw,
        "is_live": is_live,
        "bank": bank,
        "free_transfers": free_transfers,
        "starting_xp": round(best_xp, 2),
        "captain": captain_pick["web_name"] if captain_pick else "",
        "vice_captain": vice_pick["web_name"] if vice_pick else "",
        "squad": squad,
        "changes": changes,
        "transfers": transfer_package,
        "total_hit": total_hit,
        "total_uplift": round(total_uplift, 2),
    }


@router.get("/transfers/{manager_id}")
async def get_transfer_suggestions(
    manager_id: int,
    db: Session = Depends(get_db),
    free_transfers: int = Query(1, ge=0, le=5, description="Free transfers available"),
    top_n: int = Query(10, ge=1, le=50, description="Max suggestions to return"),
):
    """Suggest single transfers ranked by xP uplift minus hit cost."""
    try:
        info, picks = await _get_current_squad(manager_id, db)
    except Exception as e:
        return {"error": f"Could not fetch team: {e}"}

    picks_gw = info.get("current_event", 1)
    target_gw = picks_gw + 1
    squad_ids = {pick["element"] for pick in picks}
    players_db = {p.id: p for p in db.query(Player).all()}
    teams_map = {t.id: t.short_name for t in db.query(Team).all()}
    bank = info.get("last_deadline_bank", 0)

    _, player_xps, _ = _compute_all_xp(db)
    if not player_xps:
        return {"error": "No xP data available"}

    # Enrichment for all players (squad + potential targets)
    try:
        bootstrap = await get_bootstrap()
        bootstrap_elements = bootstrap.get("elements", [])
    except Exception:
        bootstrap_elements = []
    enrichment = _compute_player_enrichment(
        db, list(players_db.keys()), players_db, teams_map, bootstrap_elements
    )

    # FPL rule: max 3 players from one team
    team_counts: dict[int, int] = {}
    for pick in picks:
        p = players_db.get(pick["element"])
        if p:
            team_counts[p.team] = team_counts.get(p.team, 0) + 1

    # Group all available players by position
    by_position: dict[int, list] = {}
    for pid, p in players_db.items():
        if pid in squad_ids:
            continue
        if p.status in ("u", "s"):
            continue
        by_position.setdefault(p.element_type, []).append(p)

    suggestions = []

    for pick in picks:
        out_player = players_db.get(pick["element"])
        if not out_player:
            continue

        out_xp = player_xps.get(out_player.id, 0)
        sell_price = out_player.now_cost
        budget = sell_price + bank
        out_enr = enrichment.get(out_player.id, {})

        candidates = by_position.get(out_player.element_type, [])
        for candidate in candidates:
            if candidate.now_cost > budget:
                continue
            cand_team_count = team_counts.get(candidate.team, 0)
            if candidate.team == out_player.team:
                pass
            elif cand_team_count >= 3:
                continue

            in_xp = player_xps.get(candidate.id, 0)
            xp_uplift = in_xp - out_xp
            in_enr = enrichment.get(candidate.id, {})

            suggestions.append({
                "out_player_id": out_player.id,
                "out_name": out_player.web_name,
                "out_team": teams_map.get(out_player.team, "?"),
                "out_position": POS_NAMES.get(out_player.element_type, "?"),
                "out_cost": out_player.now_cost,
                "out_xp": round(out_xp, 2),
                "out_risk_score": out_enr.get("risk_score", 0),
                "out_risk_flags": out_enr.get("risk_flags", []),
                "in_player_id": candidate.id,
                "in_name": candidate.web_name,
                "in_team": teams_map.get(candidate.team, "?"),
                "in_cost": candidate.now_cost,
                "in_xp": round(in_xp, 2),
                "xp_uplift": round(xp_uplift, 2),
                "cost_change": candidate.now_cost - sell_price,
                "in_risk_score": in_enr.get("risk_score", 0),
                "in_price_direction": in_enr.get("price_direction"),
                "in_price_confidence": in_enr.get("price_confidence"),
                "in_set_pieces": in_enr.get("set_pieces"),
            })

    # Sort by xp_uplift descending, apply hit cost for display
    suggestions.sort(key=lambda s: s["xp_uplift"], reverse=True)
    suggestions = suggestions[:top_n]

    # Apply hit costs: first N are free, rest cost -4
    for idx, s in enumerate(suggestions):
        is_free = idx < free_transfers
        s["hit_cost"] = 0 if is_free else HIT_COST
        s["net_uplift"] = round(s["xp_uplift"] - s["hit_cost"], 2)
        s["is_free"] = is_free

    # Build recommended package: best N transfers using all FTs
    max_transfers = max(free_transfers, 1)
    transfer_package = _build_transfer_package(
        n_transfers=max_transfers,
        squad_ids=squad_ids,
        players_db=players_db,
        player_xps={pid: player_xps.get(pid, 0) for pid in list(squad_ids) + [p.id for p in players_db.values()]},
        teams_map=teams_map,
        bank=bank,
        free_transfers=free_transfers,
    )

    return {
        "manager_id": manager_id,
        "gameweek": target_gw,
        "bank": bank,
        "free_transfers": free_transfers,
        "package": transfer_package,
        "package_uplift": round(sum(t["net_uplift"] for t in transfer_package), 2),
        "package_hit": sum(t["hit"] for t in transfer_package),
        "suggestions": suggestions,
    }


@router.get("/transfer-planner/{manager_id}")
async def get_transfer_planner(
    manager_id: int,
    db: Session = Depends(get_db),
    horizon: int = Query(5, ge=1, le=10, description="GWs to look ahead"),
    free_transfers: int = Query(1, ge=0, le=5),
    top_n: int = Query(15, ge=1, le=50),
):
    """Multi-GW transfer planner: ranks transfers by cumulative xP uplift over horizon."""
    try:
        info, picks = await _get_current_squad(manager_id, db)
    except Exception as e:
        return {"error": f"Could not fetch manager info: {e}"}

    picks_gw = info.get("current_event", 1)
    target_gw = picks_gw + 1

    squad_ids = {pick["element"] for pick in picks}
    players_db = {p.id: p for p in db.query(Player).all()}
    teams_map = {t.id: t.short_name for t in db.query(Team).all()}
    bank = info.get("last_deadline_bank", 0)

    # Build features across the full horizon
    horizon_rows = build_next_gw_features(db, horizon=horizon)
    if not horizon_rows:
        return {"error": "No upcoming fixture data"}

    # Score with trained models
    models = _get_live_models(db)
    if models:
        player_horizon_xp, _ = predict_xp_with_models(models, horizon_rows)
    else:
        player_horizon_xp = {}

    # Build per-GW breakdown for sparkline (group by player+event)
    # Re-score per event group to get per-fixture xP
    player_gw_xps: dict[int, list] = {}
    events_in_horizon = sorted(set(r["event"] for r in horizon_rows))
    for ev in events_in_horizon:
        ev_rows = [r for r in horizon_rows if r["event"] == ev]
        if models and ev_rows:
            ev_xps, _ = predict_xp_with_models(models, ev_rows)
        else:
            ev_xps = {}
        for r in ev_rows:
            pid = r["player_id"]
            player_gw_xps.setdefault(pid, []).append({
                "event": r["event"],
                "xp": round(ev_xps.get(pid, 0), 2),
                "opponent": r.get("opponent", ""),
                "is_home": r.get("is_home", 0) > 0.5,
            })

    # 3-per-team counts
    team_counts: dict[int, int] = {}
    for pick in picks:
        p = players_db.get(pick["element"])
        if p:
            team_counts[p.team] = team_counts.get(p.team, 0) + 1

    # Group available players by position
    by_position: dict[int, list] = {}
    for pid, p in players_db.items():
        if pid in squad_ids:
            continue
        if p.status in ("u", "s"):
            continue
        by_position.setdefault(p.element_type, []).append(p)

    suggestions = []
    for pick in picks:
        out_player = players_db.get(pick["element"])
        if not out_player:
            continue

        out_xp = player_horizon_xp.get(out_player.id, 0)
        sell_price = out_player.now_cost
        budget = sell_price + bank

        candidates = by_position.get(out_player.element_type, [])
        for candidate in candidates:
            if candidate.now_cost > budget:
                continue
            if candidate.team == out_player.team:
                pass
            elif team_counts.get(candidate.team, 0) >= 3:
                continue

            in_xp = player_horizon_xp.get(candidate.id, 0)
            xp_uplift = in_xp - out_xp

            suggestions.append({
                "out_player_id": out_player.id,
                "out_name": out_player.web_name,
                "out_team": teams_map.get(out_player.team, "?"),
                "out_position": POS_NAMES.get(out_player.element_type, "?"),
                "out_cost": out_player.now_cost,
                "out_horizon_xp": round(out_xp, 2),
                "out_fixtures": player_gw_xps.get(out_player.id, []),
                "in_player_id": candidate.id,
                "in_name": candidate.web_name,
                "in_team": teams_map.get(candidate.team, "?"),
                "in_cost": candidate.now_cost,
                "in_horizon_xp": round(in_xp, 2),
                "in_fixtures": player_gw_xps.get(candidate.id, []),
                "horizon_uplift": round(xp_uplift, 2),
                "cost_change": candidate.now_cost - sell_price,
            })

    suggestions.sort(key=lambda s: s["horizon_uplift"], reverse=True)
    suggestions = suggestions[:top_n]

    for idx, s in enumerate(suggestions):
        is_free = idx < free_transfers
        s["hit_cost"] = 0 if is_free else HIT_COST
        s["net_uplift"] = round(s["horizon_uplift"] - s["hit_cost"], 2)
        s["is_free"] = is_free

    # Build recommended package using horizon xP
    max_transfers = max(free_transfers, 1)
    transfer_package = _build_transfer_package(
        n_transfers=max_transfers,
        squad_ids=squad_ids,
        players_db=players_db,
        player_xps=player_horizon_xp,
        teams_map=teams_map,
        bank=bank,
        free_transfers=free_transfers,
    )

    return {
        "manager_id": manager_id,
        "gameweek": target_gw,
        "horizon": horizon,
        "bank": bank,
        "free_transfers": free_transfers,
        "package": transfer_package,
        "package_uplift": round(sum(t["net_uplift"] for t in transfer_package), 2),
        "package_hit": sum(t["hit"] for t in transfer_package),
        "suggestions": suggestions,
    }


CHIP_NAMES = {"3xc": "Triple Captain", "bboost": "Bench Boost", "freehit": "Free Hit", "wildcard": "Wildcard"}
WC1_DEADLINE = 19
SQUAD_CHIP_HORIZON = 5  # TC/BB only compare within 5 GWs (squad changes via transfers)
LATE_SEASON_GW = 35  # stop waiting for DGWs after this

CHIP_EXPLAINERS = {
    "triple_captain": {
        "what": "Your captain scores triple points instead of double for one gameweek.",
        "when_best": "On a DGW where your captain plays twice — that's 6 fixtures worth of captaincy instead of 3. A DGW captain with 8 xP effectively becomes 24 instead of 16.",
        "common_mistake": "Playing TC on a SGW 'because Haaland is in form'. The ceiling is much lower — a 10-point SGW haul triples to 30, but a 10-point DGW haul triples to 30 from each game.",
        "edge_case": "If no DGWs are left and it's late season, play it on your highest-xP captain rather than waste it.",
    },
    "bench_boost": {
        "what": "All 15 players in your squad score points, not just your starting XI.",
        "when_best": "On a DGW when your bench players are also doubling. The value comes from bench depth — 4 bench players with DGWs can add 15-25 extra points.",
        "common_mistake": "Playing BB on a week with a strong XI but weak bench. If your bench averages 2 pts each, BB is only worth ~8 points. Wait until you can get 4+ xP per bench slot.",
        "edge_case": "WC → BB is the classic combo: wildcard to build a 15-man DGW squad, then BB to score all 15.",
    },
    "free_hit": {
        "what": "Pick any squad for one gameweek, then your old squad returns. No transfer cost.",
        "when_best": "On a BGW when many of your players don't have a fixture, or a heavy DGW to stack doublers. FH builds its own squad, so your current team doesn't matter.",
        "common_mistake": "Using FH on a normal GW just to chase a 'perfect team'. The uplift is small when most of your players already play. Save it for when 3+ of your players blank.",
        "edge_case": "If no BGWs materialise, a loaded DGW is the next best use — FH lets you pick 15 doublers without worrying about long-term squad balance.",
    },
    "wildcard": {
        "what": "Unlimited free transfers for one gameweek. Your squad permanently changes.",
        "when_best": "When your squad needs 5+ transfers to be optimal — the kind of overhaul that would cost 16+ points in hits. Best timed before a DGW run to set up for BB/TC.",
        "common_mistake": "Wildcarding after 2 bad weeks. If you only need 2-3 changes, use free transfers + a hit. WC is for structural rebuilds, not reactive tweaks.",
        "edge_case": "WC is an enabler, not a scorer. Its value is measured by what it sets up for other chips (BB, TC) over the following weeks.",
    },
}


def _chip_necessity(chip: str, verdict: str, best_gw: dict | None, next_gw: dict | None,
                    has_dgw: bool, has_bgw: bool, is_late: bool, start_gw: int,
                    schedule: list) -> int:
    """0-100 necessity score: how urgent is playing this chip NOW vs waiting."""
    if verdict == "play":
        base = 70
        if chip == "triple_captain" and next_gw and next_gw.get("has_dgw"):
            base += 20
        elif chip == "bench_boost" and next_gw and next_gw.get("bench_dgw", 0) >= 3:
            base += 20
        elif chip == "free_hit" and next_gw and next_gw.get("squad_blanks", 0) >= 4:
            base += 25
        if is_late:
            base += 10
        return min(base, 100)
    elif verdict == "wait":
        base = 35
        if best_gw:
            gws_away = best_gw.get("event", start_gw) - start_gw
            if gws_away <= 2:
                base += 15
        return min(base, 60)
    else:  # hold
        base = 10
        if is_late:
            base += 20
        if not has_dgw and not has_bgw:
            base += 5
        return min(base, 35)


def _chip_decision_factors(chip: str, verdict: str, has_dgw: bool, has_bgw: bool,
                           is_late: bool, next_gw: dict | None, best_gw: dict | None) -> list[dict]:
    """Return the decision chain as [{check, result, passed}] for the flowchart."""
    factors = []
    if chip == "triple_captain":
        factors.append({"check": "Are DGWs scheduled?", "result": "Yes" if has_dgw else "No", "passed": has_dgw})
        if has_dgw:
            is_dgw_now = next_gw and next_gw.get("is_dgw_week")
            factors.append({"check": "Is this week a DGW?", "result": "Yes" if is_dgw_now else "No", "passed": bool(is_dgw_now)})
            if is_dgw_now:
                cap_dgw = next_gw and next_gw.get("has_dgw")
                factors.append({"check": "Does your captain double?", "result": "Yes" if cap_dgw else "No", "passed": bool(cap_dgw)})
        else:
            factors.append({"check": "Is it late season (GW35+)?", "result": "Yes" if is_late else "No", "passed": is_late})
    elif chip == "bench_boost":
        factors.append({"check": "Are DGWs scheduled?", "result": "Yes" if has_dgw else "No", "passed": has_dgw})
        if has_dgw:
            is_dgw_now = next_gw and next_gw.get("is_dgw_week")
            factors.append({"check": "Is this week a DGW?", "result": "Yes" if is_dgw_now else "No", "passed": bool(is_dgw_now)})
            if is_dgw_now:
                bench_dgw = next_gw.get("bench_dgw", 0) if next_gw else 0
                factors.append({"check": "Are 2+ bench players doubling?", "result": f"{bench_dgw} doubling", "passed": bench_dgw >= 2})
        else:
            factors.append({"check": "Is it late season (GW35+)?", "result": "Yes" if is_late else "No", "passed": is_late})
    elif chip == "free_hit":
        factors.append({"check": "Are BGWs scheduled?", "result": "Yes" if has_bgw else "No", "passed": has_bgw})
        if has_bgw:
            is_bgw_now = next_gw and next_gw.get("is_bgw_week")
            factors.append({"check": "Is this week a BGW?", "result": "Yes" if is_bgw_now else "No", "passed": bool(is_bgw_now)})
            if is_bgw_now:
                blanks = next_gw.get("squad_blanks", 0) if next_gw else 0
                factors.append({"check": "Do 3+ of your players blank?", "result": f"{blanks} blanking", "passed": blanks >= 3})
        elif has_dgw:
            factors.append({"check": "Are DGWs scheduled instead?", "result": "Yes", "passed": True})
        else:
            factors.append({"check": "Is it late season (GW35+)?", "result": "Yes" if is_late else "No", "passed": is_late})
    return factors


def _chip_math(chip: str, next_gw: dict | None, best_gw: dict | None) -> dict | None:
    """Structured xP comparison for the 'show the math' section."""
    if not next_gw and not best_gw:
        return None
    m = {"this_week": {}, "best_week": {}}
    if chip == "triple_captain":
        if next_gw:
            cap = next_gw.get("captain", {})
            m["this_week"] = {
                "gw": next_gw["event"],
                "captain": cap.get("name", "?"),
                "captain_xp": cap.get("xp", 0),
                "tc_value": round(cap.get("xp", 0), 2),
                "has_dgw": next_gw.get("has_dgw", False),
            }
        if best_gw and best_gw.get("event") != (next_gw or {}).get("event"):
            cap = best_gw.get("captain", {})
            m["best_week"] = {
                "gw": best_gw["event"],
                "captain": cap.get("name", "?"),
                "captain_xp": cap.get("xp", 0),
                "tc_value": round(cap.get("xp", 0), 2),
                "has_dgw": best_gw.get("has_dgw", False),
            }
    elif chip == "bench_boost":
        if next_gw:
            m["this_week"] = {
                "gw": next_gw["event"],
                "bench_xp": round(next_gw.get("value", 0), 2),
                "total_15_xp": round(next_gw.get("total_15_xp", 0), 2),
                "bench_dgw": next_gw.get("bench_dgw", 0),
            }
        if best_gw and best_gw.get("event") != (next_gw or {}).get("event"):
            m["best_week"] = {
                "gw": best_gw["event"],
                "bench_xp": round(best_gw.get("value", 0), 2),
                "total_15_xp": round(best_gw.get("total_15_xp", 0), 2),
                "bench_dgw": best_gw.get("bench_dgw", 0),
            }
    elif chip == "free_hit":
        if next_gw:
            m["this_week"] = {
                "gw": next_gw["event"],
                "current_xi_xp": next_gw.get("current_xi_xp", 0),
                "fh_xi_xp": next_gw.get("fh_xi_xp", 0),
                "uplift": round(next_gw.get("value", 0), 2),
                "squad_blanks": next_gw.get("squad_blanks", 0),
            }
        if best_gw and best_gw.get("event") != (next_gw or {}).get("event"):
            m["best_week"] = {
                "gw": best_gw["event"],
                "current_xi_xp": best_gw.get("current_xi_xp", 0),
                "fh_xi_xp": best_gw.get("fh_xi_xp", 0),
                "uplift": round(best_gw.get("value", 0), 2),
                "squad_blanks": best_gw.get("squad_blanks", 0),
            }
    return m


def _build_squad_xi(squad_pids: list[int], gw_xps: dict[int, float], players_db: dict, teams_map: dict, fc: dict):
    """Given a 15-man squad and per-player xP, pick best XI + captain + bench."""
    squad_with_xp = []
    for pid in squad_pids:
        p = players_db.get(pid)
        if not p:
            continue
        xp = gw_xps.get(pid, 0)
        has_dgw = fc.get(p.team, 0) >= 2
        squad_with_xp.append({
            "id": pid, "name": p.web_name,
            "team": teams_map.get(p.team, "?"),
            "pos": POS_NAMES.get(p.element_type, "?"),
            "element_type": p.element_type,
            "xp": round(xp, 2), "has_dgw": has_dgw,
        })
    squad_with_xp.sort(key=lambda x: -x["xp"])

    xi, pos_in_xi = [], {1: 0, 2: 0, 3: 0, 4: 0}
    min_pos = {1: 1, 2: 3, 3: 2, 4: 1}
    remaining = list(squad_with_xp)
    for et in [1, 2, 3, 4]:
        candidates = [p for p in remaining if p["element_type"] == et]
        for p in candidates[:min_pos[et]]:
            xi.append(p)
            pos_in_xi[et] += 1
            remaining.remove(p)
    remaining.sort(key=lambda x: -x["xp"])
    for p in remaining:
        if len(xi) >= 11:
            break
        if p["element_type"] == 1 and pos_in_xi[1] >= 1:
            continue
        xi.append(p)
        pos_in_xi[p["element_type"]] += 1
    bench = [p for p in squad_with_xp if p not in xi]
    xi.sort(key=lambda x: -x["xp"])
    captain = xi[0] if xi else None
    vice = xi[1] if len(xi) > 1 else None
    for p in xi:
        p["is_captain"] = captain and p["id"] == captain["id"]
        p["is_vice"] = vice and p["id"] == vice["id"]
    return xi, bench, captain


def _greedy_squad(gw_xps: dict[int, float], players_db: dict) -> list[int]:
    opt_pos = {1: 0, 2: 0, 3: 0, 4: 0}
    opt_max = {1: 2, 2: 5, 3: 5, 4: 3}
    team_ct: dict[int, int] = {}
    sel: list[int] = []
    for pid, xp in sorted(gw_xps.items(), key=lambda x: -x[1]):
        p = players_db.get(pid)
        if not p or p.status in ("u", "s"):
            continue
        if opt_pos.get(p.element_type, 0) >= opt_max.get(p.element_type, 0):
            continue
        if team_ct.get(p.team, 0) >= 3:
            continue
        opt_pos[p.element_type] += 1
        team_ct[p.team] = team_ct.get(p.team, 0) + 1
        sel.append(pid)
        if len(sel) >= 15:
            break
    return sel


def _greedy_multi_gw_squad(per_gw_xp: dict, events: list[int], players_db: dict) -> list[int]:
    total: dict[int, float] = {}
    for ev in events:
        for pid, xp in per_gw_xp.get(ev, {}).items():
            total[pid] = total.get(pid, 0) + xp
    return _greedy_squad(total, players_db)


@router.get("/chip-strategy/{manager_id}")
async def get_chip_strategy(
    manager_id: int,
    db: Session = Depends(get_db),
):
    """Fixture-first chip strategy: schedule → per-chip best week with play/wait → WC as enabler."""
    last_finished = (
        db.query(Event.id)
        .filter(Event.finished == True, Event.data_checked == True)
        .order_by(Event.id.desc())
        .first()
    )
    if not last_finished:
        return {"error": "No finished gameweeks"}
    latest_done = last_finished[0]

    next_gw_ev = db.query(Event).filter(Event.id == latest_done + 1).first()
    now = datetime.now(timezone.utc)
    if next_gw_ev and not next_gw_ev.finished and next_gw_ev.deadline_time.replace(tzinfo=timezone.utc) < now:
        start_gw = latest_done + 2
    else:
        start_gw = latest_done + 1

    total_gws = db.query(Event).count()
    horizon = min(total_gws - latest_done, 15)
    if horizon < 1:
        return {"error": "Season complete"}

    try:
        info, picks = await _get_current_squad(manager_id, db)
        history = await get_manager_history(manager_id)
    except Exception as e:
        return {"error": f"Could not fetch manager data: {e}"}

    chips_used_raw = history.get("chips", [])
    # 2025/26 rule: ALL chips reset after GW19 — you get 2 of each per season
    first_half = start_gw <= WC1_DEADLINE
    half_chips = [c for c in chips_used_raw if (c["event"] <= WC1_DEADLINE) == first_half]
    half_chip_names = {c["name"] for c in half_chips}

    available = {}
    if "3xc" not in half_chip_names:
        available["triple_captain"] = "Triple Captain"
    if "bboost" not in half_chip_names:
        available["bench_boost"] = "Bench Boost"
    if "freehit" not in half_chip_names:
        available["free_hit"] = "Free Hit"
    if "wildcard" not in half_chip_names:
        wc_key = "wildcard_1" if first_half else "wildcard_2"
        available[wc_key] = "Wildcard 1" if first_half else "Wildcard 2"

    if not available:
        return {
            "overall_rank": 0, "strategy": "", "current_gw": start_gw,
            "this_week": {"action": "none", "reason": "All chips used"},
            "plan": [],
            "chips_available": [], "chips": [], "schedule": [], "wildcard": None,
            "has_dgw_scheduled": False, "has_bgw_scheduled": False,
            "dgw_gameweeks": [], "bgw_gameweeks": [],
            "chips_used": [{"name": CHIP_NAMES.get(c["name"], c["name"]), "event": c["event"]} for c in chips_used_raw],
        }

    # --- Projections ---
    horizon_rows = build_next_gw_features(db, horizon=horizon)
    if not horizon_rows:
        return {"error": "No upcoming fixture data"}

    models = _get_live_models(db)
    players_db = {p.id: p for p in db.query(Player).all()}
    teams_map = {t.id: t.short_name for t in db.query(Team).all()}

    events_in_horizon = sorted(set(r["event"] for r in horizon_rows))
    per_gw_xp: dict[int, dict[int, float]] = {}
    for ev in events_in_horizon:
        ev_rows = [r for r in horizon_rows if r["event"] == ev]
        if models and ev_rows:
            ev_xps, _ = predict_xp_with_models(models, ev_rows)
        else:
            ev_xps = {}
        per_gw_xp[ev] = ev_xps

    squad_ids = [pick["element"] for pick in picks]
    squad_set = set(squad_ids)
    bank = info.get("last_deadline_bank", 0)

    # --- Fixture schedule (the map) ---
    all_fixtures = db.query(Fixture).filter(Fixture.event.in_(events_in_horizon)).all()
    gw_fc: dict[int, dict[int, int]] = {}
    for f in all_fixtures:
        gw_fc.setdefault(f.event, {})
        gw_fc[f.event][f.team_h] = gw_fc[f.event].get(f.team_h, 0) + 1
        gw_fc[f.event][f.team_a] = gw_fc[f.event].get(f.team_a, 0) + 1

    schedule = []
    for ev in events_in_horizon:
        fc = gw_fc.get(ev, {})
        teams_dgw = sum(1 for c in fc.values() if c >= 2)
        teams_blank = 20 - len(fc)
        squad_dgw = sum(1 for pid in squad_ids if fc.get(players_db[pid].team if pid in players_db else 0, 0) >= 2)
        squad_blank = sum(1 for pid in squad_ids if fc.get(players_db[pid].team if pid in players_db else 0, 0) == 0)
        schedule.append({
            "event": ev,
            "teams_dgw": teams_dgw,
            "teams_blank": teams_blank,
            "squad_dgw": squad_dgw,
            "squad_blank": squad_blank,
            "is_dgw": teams_dgw >= 3,
            "is_bgw": teams_blank >= 3,
        })

    # --- Rank context ---
    overall_rank = info.get("summary_overall_rank", 500000)
    rank_pct = overall_rank / 11_000_000
    if rank_pct < 0.01:
        strategy = "protecting"
    elif rank_pct < 0.10:
        strategy = "consolidating"
    elif rank_pct < 0.50:
        strategy = "pushing"
    else:
        strategy = "chasing"

    # --- Detect DGW/BGW presence in horizon ---
    has_any_dgw = any(s["is_dgw"] for s in schedule)
    has_any_bgw = any(s["is_bgw"] for s in schedule)
    dgw_events = [s["event"] for s in schedule if s["is_dgw"]]
    bgw_events = [s["event"] for s in schedule if s["is_bgw"]]
    is_late_season = start_gw >= LATE_SEASON_GW

    # --- Chip value functions ---
    def _tc_value(ev: int) -> dict | None:
        gw_xps = per_gw_xp.get(ev, {})
        fc = gw_fc.get(ev, {})
        xi, bench, captain = _build_squad_xi(squad_ids, gw_xps, players_db, teams_map, fc)
        if not captain:
            return None
        return {
            "event": ev, "value": captain["xp"],
            "captain": captain, "xi": xi, "bench": bench,
            "has_dgw": captain["has_dgw"],
            "squad_dgw": sum(1 for p in xi if p["has_dgw"]),
            "is_dgw_week": any(s["event"] == ev and s["is_dgw"] for s in schedule),
        }

    def _bb_value(ev: int, use_pids: list[int] | None = None) -> dict | None:
        gw_xps = per_gw_xp.get(ev, {})
        fc = gw_fc.get(ev, {})
        pids = use_pids or squad_ids
        xi, bench, captain = _build_squad_xi(pids, gw_xps, players_db, teams_map, fc)
        bench_xp = sum(p["xp"] for p in bench)
        total_xp = sum(p["xp"] for p in xi) + bench_xp
        return {
            "event": ev, "value": bench_xp, "total_15_xp": total_xp,
            "captain": captain, "xi": xi, "bench": bench,
            "bench_dgw": sum(1 for p in bench if p["has_dgw"]),
            "is_dgw_week": any(s["event"] == ev and s["is_dgw"] for s in schedule),
        }

    def _fh_value(ev: int) -> dict | None:
        gw_xps = per_gw_xp.get(ev, {})
        fc = gw_fc.get(ev, {})
        current_xi_xp = sum(gw_xps.get(pid, 0) for pid in squad_ids[:11])
        fh_pids = _greedy_squad(gw_xps, players_db)
        xi, bench, captain = _build_squad_xi(fh_pids, gw_xps, players_db, teams_map, fc)
        fh_xi_xp = sum(p["xp"] for p in xi)
        uplift = fh_xi_xp - current_xi_xp
        squad_blank = sum(1 for pid in squad_ids if fc.get(players_db[pid].team if pid in players_db else 0, 0) == 0)
        return {
            "event": ev, "value": uplift,
            "current_xi_xp": round(current_xi_xp, 2),
            "fh_xi_xp": round(fh_xi_xp, 2),
            "captain": captain, "xi": xi, "bench": bench,
            "squad_blanks": squad_blank,
            "new_players": 15 - len(set(fh_pids) & squad_set),
            "is_bgw_week": any(s["event"] == ev and s["is_bgw"] for s in schedule),
        }

    chips_out = []

    # Squad chips (TC/BB) only look within SQUAD_CHIP_HORIZON GWs
    squad_chip_events = events_in_horizon[:SQUAD_CHIP_HORIZON]
    # FH can look at full horizon (builds its own squad)
    fh_events = events_in_horizon

    # --- TRIPLE CAPTAIN ---
    if "triple_captain" in available:
        all_tc = [v for v in (_tc_value(ev) for ev in squad_chip_events) if v]
        if all_tc:
            best = max(all_tc, key=lambda x: x["value"])
            next_gw_tc = next((x for x in all_tc if x["event"] == events_in_horizon[0]), None)

            if has_any_dgw:
                dgw_tc = [x for x in all_tc if x["is_dgw_week"]]
                if dgw_tc:
                    best_dgw = max(dgw_tc, key=lambda x: x["value"])
                    if next_gw_tc and next_gw_tc["is_dgw_week"] and next_gw_tc["has_dgw"]:
                        verdict = "play"
                        reason = f"Play now — {next_gw_tc['captain']['name']} has DGW ({next_gw_tc['captain']['xp']} xP)"
                    else:
                        verdict = "wait"
                        reason = f"Wait for DGW in GW{best_dgw['event']} — {best_dgw['captain']['name']} ({best_dgw['captain']['xp']} xP)"
                    best = best_dgw
                else:
                    verdict = "hold"
                    reason = "DGWs confirmed but none in your 5-GW window yet — hold for a DGW captain"
            elif is_late_season:
                if next_gw_tc and next_gw_tc["value"] >= best["value"] * 0.90:
                    verdict = "play"
                    reason = f"Late season, no DGWs left — play on {next_gw_tc['captain']['name']} ({next_gw_tc['captain']['xp']} xP)"
                else:
                    verdict = "wait"
                    reason = f"Best available: GW{best['event']} — {best['captain']['name']} ({best['captain']['xp']} xP)"
            else:
                verdict = "hold"
                reason = "No DGWs scheduled yet — hold until doubles are confirmed"

            chips_out.append({
                "chip": "triple_captain", "label": "Triple Captain",
                "best_gw": best, "next_gw": next_gw_tc,
                "verdict": verdict,
                "reason": reason,
                "horizon_gws": len(squad_chip_events),
                "explainer": CHIP_EXPLAINERS["triple_captain"],
                "necessity": _chip_necessity("triple_captain", verdict, best, next_gw_tc, has_any_dgw, has_any_bgw, is_late_season, start_gw, schedule),
                "decision_factors": _chip_decision_factors("triple_captain", verdict, has_any_dgw, has_any_bgw, is_late_season, next_gw_tc, best),
                "math": _chip_math("triple_captain", next_gw_tc, best),
            })

    # --- BENCH BOOST ---
    if "bench_boost" in available:
        all_bb = [v for v in (_bb_value(ev) for ev in squad_chip_events) if v]
        if all_bb:
            best = max(all_bb, key=lambda x: x["value"])
            next_gw_bb = next((x for x in all_bb if x["event"] == events_in_horizon[0]), None)

            if has_any_dgw:
                dgw_bb = [x for x in all_bb if x["is_dgw_week"]]
                if dgw_bb:
                    best_dgw = max(dgw_bb, key=lambda x: x["value"])
                    if next_gw_bb and next_gw_bb["is_dgw_week"] and next_gw_bb["bench_dgw"] >= 2:
                        verdict = "play"
                        bench_names = ", ".join(p["name"] for p in next_gw_bb["bench"] if p["has_dgw"])
                        reason = f"Play now — {next_gw_bb['bench_dgw']} bench players doubling ({bench_names})"
                    else:
                        verdict = "wait"
                        reason = f"Wait for DGW in GW{best_dgw['event']} — bench worth {best_dgw['value']:.1f} xP with {best_dgw['bench_dgw']} doubling"
                    best = best_dgw
                else:
                    verdict = "hold"
                    reason = "DGWs confirmed but none in your 5-GW window — reshape bench toward the DGW first"
            elif is_late_season:
                if next_gw_bb and next_gw_bb["value"] >= best["value"] * 0.90:
                    verdict = "play"
                    reason = f"Late season, no DGWs left — bench totals {next_gw_bb['value']:.1f} xP"
                else:
                    verdict = "wait"
                    reason = f"Best available: GW{best['event']} — bench totals {best['value']:.1f} xP"
            else:
                verdict = "hold"
                reason = "No DGWs scheduled yet — BB is a DGW chip, hold until doubles are confirmed"

            chips_out.append({
                "chip": "bench_boost", "label": "Bench Boost",
                "best_gw": best, "next_gw": next_gw_bb,
                "verdict": verdict,
                "reason": reason,
                "horizon_gws": len(squad_chip_events),
                "explainer": CHIP_EXPLAINERS["bench_boost"],
                "necessity": _chip_necessity("bench_boost", verdict, best, next_gw_bb, has_any_dgw, has_any_bgw, is_late_season, start_gw, schedule),
                "decision_factors": _chip_decision_factors("bench_boost", verdict, has_any_dgw, has_any_bgw, is_late_season, next_gw_bb, best),
                "math": _chip_math("bench_boost", next_gw_bb, best),
            })

    # --- FREE HIT ---
    if "free_hit" in available:
        all_fh = [v for v in (_fh_value(ev) for ev in fh_events) if v]
        if all_fh:
            best = max(all_fh, key=lambda x: x["value"])
            next_gw_fh = next((x for x in all_fh if x["event"] == events_in_horizon[0]), None)

            if has_any_bgw:
                bgw_fh = [x for x in all_fh if x["is_bgw_week"]]
                if bgw_fh:
                    best_bgw = max(bgw_fh, key=lambda x: x["value"])
                    if next_gw_fh and next_gw_fh["is_bgw_week"] and next_gw_fh["squad_blanks"] >= 3:
                        verdict = "play"
                        reason = f"Play now — {next_gw_fh['squad_blanks']} of your players blank, FH gives +{next_gw_fh['value']:.1f} xP"
                    else:
                        verdict = "wait"
                        reason = f"Wait for BGW in GW{best_bgw['event']} — {best_bgw['squad_blanks']} blanks, +{best_bgw['value']:.1f} xP uplift"
                    best = best_bgw
                elif has_any_dgw:
                    dgw_fh = [x for x in all_fh if any(s["event"] == x["event"] and s["is_dgw"] for s in schedule)]
                    if dgw_fh:
                        best_dgw = max(dgw_fh, key=lambda x: x["value"])
                        verdict = "wait"
                        reason = f"No BGW in range but DGW in GW{best_dgw['event']} — FH to load up on doublers (+{best_dgw['value']:.1f} xP)"
                        best = best_dgw
                    else:
                        verdict = "hold"
                        reason = "BGWs confirmed but not in range yet — save FH for the blank"
                else:
                    verdict = "hold"
                    reason = "BGWs confirmed but not in range yet — save FH for the blank"
            elif has_any_dgw:
                dgw_fh = [x for x in all_fh if any(s["event"] == x["event"] and s["is_dgw"] for s in schedule)]
                if dgw_fh:
                    best_dgw = max(dgw_fh, key=lambda x: x["value"])
                    verdict = "wait"
                    reason = f"No BGWs yet but DGW in GW{best_dgw['event']} — FH to stack doublers (+{best_dgw['value']:.1f} xP)"
                    best = best_dgw
                else:
                    verdict = "hold"
                    reason = "No BGWs or DGWs in range — hold FH for a confirmed blank or double"
            elif is_late_season:
                if next_gw_fh and next_gw_fh["squad_blanks"] >= 3:
                    verdict = "play"
                    reason = f"Late season — {next_gw_fh['squad_blanks']} blanks, use it or lose it (+{next_gw_fh['value']:.1f} xP)"
                elif next_gw_fh and next_gw_fh["value"] >= best["value"] * 0.85:
                    verdict = "play"
                    reason = f"Late season, no BGWs left — +{next_gw_fh['value']:.1f} xP uplift this week"
                else:
                    verdict = "wait"
                    reason = f"Best available: GW{best['event']} — +{best['value']:.1f} xP uplift"
            else:
                verdict = "hold"
                reason = "No BGWs or DGWs scheduled yet — FH is best saved for a confirmed blank gameweek"

            chips_out.append({
                "chip": "free_hit", "label": "Free Hit",
                "best_gw": best, "next_gw": next_gw_fh,
                "verdict": verdict,
                "reason": reason,
                "horizon_gws": len(fh_events),
                "explainer": CHIP_EXPLAINERS["free_hit"],
                "necessity": _chip_necessity("free_hit", verdict, best, next_gw_fh, has_any_dgw, has_any_bgw, is_late_season, start_gw, schedule),
                "decision_factors": _chip_decision_factors("free_hit", verdict, has_any_dgw, has_any_bgw, is_late_season, next_gw_fh, best),
                "math": _chip_math("free_hit", next_gw_fh, best),
            })

    # --- WILDCARD (enabler, not scorer) ---
    wildcard_data = None
    for wc_key in ["wildcard_1", "wildcard_2"]:
        if wc_key not in available:
            continue

        enables = []
        remaining_events = [e for e in events_in_horizon if e >= start_gw]

        # Use MILP solver with horizon discounting for the optimal WC squad.
        # Build a horizon_data dict from the per_gw_xp we already have.
        from analysis.optimiser import HORIZON_DECAY
        wc_horizon = {
            "per_gw": {ev: per_gw_xp.get(ev, {}) for ev in remaining_events},
            "total": {},
            "events": remaining_events,
        }
        for i, ev in enumerate(remaining_events):
            w = HORIZON_DECAY ** i
            for pid, xp in per_gw_xp.get(ev, {}).items():
                wc_horizon["total"][pid] = wc_horizon["total"].get(pid, 0) + xp * w
        # Compute budget = squad sale value + bank
        wc_budget = sum(players_db[pid].now_cost for pid in squad_ids if pid in players_db) + bank
        wc_result = optimise_squad_horizon(wc_horizon, db, budget=wc_budget, mode="wildcard")
        if wc_result.get("status") == "Optimal":
            wc_pids = [p["player_id"] for p in wc_result["squad"]]
        else:
            # Fallback to greedy if MILP fails
            wc_pids = _greedy_multi_gw_squad(per_gw_xp, remaining_events, players_db)
        wc_set = set(wc_pids)
        overlap = len(wc_set & squad_set)
        transfers_needed = 15 - overlap

        # Concrete transfers: who goes out, who comes in
        transfers_out = []
        for pid in squad_ids:
            if pid not in wc_set:
                p = players_db.get(pid)
                if p:
                    transfers_out.append({
                        "id": pid, "name": p.web_name,
                        "team": teams_map.get(p.team, "?"),
                        "pos": POS_NAMES.get(p.element_type, "?"),
                        "xp_next_5": round(sum(per_gw_xp.get(ev, {}).get(pid, 0) for ev in squad_chip_events), 1),
                    })
        transfers_in = []
        for pid in wc_pids:
            if pid not in squad_set:
                p = players_db.get(pid)
                if p:
                    transfers_in.append({
                        "id": pid, "name": p.web_name,
                        "team": teams_map.get(p.team, "?"),
                        "pos": POS_NAMES.get(p.element_type, "?"),
                        "xp_next_5": round(sum(per_gw_xp.get(ev, {}).get(pid, 0) for ev in squad_chip_events), 1),
                        "price": round(p.now_cost / 10, 1),
                    })
        transfers_out.sort(key=lambda x: x["xp_next_5"])
        transfers_in.sort(key=lambda x: -x["xp_next_5"])

        # WC → BB: build optimal squad for best BB week
        if "bench_boost" in available:
            bb_target_events = [ev for ev in events_in_horizon if any(s["event"] == ev and s["is_dgw"] for s in schedule)]
            if not bb_target_events:
                bb_target_events = squad_chip_events
            all_bb_wc = []
            for ev in bb_target_events:
                gw_xps = per_gw_xp.get(ev, {})
                wc_bb_pids = _greedy_squad(gw_xps, players_db)
                bb_data = _bb_value(ev, use_pids=wc_bb_pids)
                if bb_data:
                    all_bb_wc.append(bb_data)
            if all_bb_wc:
                best_bb_wc = max(all_bb_wc, key=lambda x: x["value"])
                best_bb_current = max(
                    [v for v in (_bb_value(ev) for ev in bb_target_events) if v],
                    key=lambda x: x["value"],
                    default=None,
                )
                current_val = best_bb_current["value"] if best_bb_current else 0
                uplift = best_bb_wc["value"] - current_val
                enables.append({
                    "target_chip": "bench_boost",
                    "target_label": "Bench Boost",
                    "target_gw": best_bb_wc["event"],
                    "without_wc": round(current_val, 1),
                    "with_wc": round(best_bb_wc["value"], 1),
                    "uplift": round(uplift, 1),
                    "xi": best_bb_wc["xi"],
                    "bench": best_bb_wc["bench"],
                    "captain": best_bb_wc["captain"],
                })

        # WC → TC: can WC bring in a better captain?
        if "triple_captain" in available:
            tc_target_events = dgw_events if dgw_events else squad_chip_events
            all_tc_wc = []
            for ev in tc_target_events:
                gw_xps = per_gw_xp.get(ev, {})
                fc = gw_fc.get(ev, {})
                if gw_xps:
                    best_pid = max(gw_xps, key=gw_xps.get)
                    best_xp = gw_xps[best_pid]
                    p = players_db.get(best_pid)
                    if p:
                        all_tc_wc.append({
                            "event": ev, "value": best_xp,
                            "captain": {
                                "id": best_pid, "name": p.web_name,
                                "team": teams_map.get(p.team, "?"),
                                "xp": round(best_xp, 2),
                                "has_dgw": fc.get(p.team, 0) >= 2,
                            },
                        })
            if all_tc_wc:
                best_tc_wc = max(all_tc_wc, key=lambda x: x["value"])
                current_tc_vals = [v for v in (_tc_value(ev) for ev in tc_target_events) if v]
                current_tc = max(current_tc_vals, key=lambda x: x["value"]) if current_tc_vals else None
                current_val = current_tc["value"] if current_tc else 0
                uplift = best_tc_wc["value"] - current_val
                if uplift > 0:
                    enables.append({
                        "target_chip": "triple_captain",
                        "target_label": "Triple Captain",
                        "target_gw": best_tc_wc["event"],
                        "without_wc": round(current_val, 1),
                        "with_wc": round(best_tc_wc["value"], 1),
                        "uplift": round(uplift, 1),
                        "captain": best_tc_wc["captain"],
                    })

        wc_xi, wc_bench, wc_cap = _build_squad_xi(
            wc_pids, per_gw_xp.get(events_in_horizon[0], {}),
            players_db, teams_map, gw_fc.get(events_in_horizon[0], {}),
        )

        # Compute horizon xP uplift to drive necessity score
        current_horizon_xp = sum(
            sum(per_gw_xp.get(ev, {}).get(pid, 0) for ev in remaining_events)
            for pid in squad_ids
        )
        optimal_horizon_xp = sum(
            sum(per_gw_xp.get(ev, {}).get(pid, 0) for ev in remaining_events)
            for pid in wc_pids
        )
        horizon_uplift = optimal_horizon_xp - current_horizon_xp
        per_gw_uplift = horizon_uplift / max(len(remaining_events), 1)

        # Necessity: blend transfer count with actual xP uplift
        # A WC that changes 8 players but only gains 2 xP/GW is less urgent
        # than one that changes 5 players and gains 5 xP/GW
        urgency = "low" if transfers_needed <= 3 else "medium" if transfers_needed <= 6 else "high"

        # Base necessity from transfers needed (0-50 range)
        transfer_score = min(transfers_needed * 7, 50)
        # xP uplift bonus (0-40 range): +10 per xP/GW improvement
        uplift_score = min(max(per_gw_uplift * 10, 0), 40)
        wc_necessity = int(min(transfer_score + uplift_score, 90))
        if is_late_season and wc_necessity >= 30:
            wc_necessity = min(wc_necessity + 10, 95)

        wildcard_data = {
            "chip": wc_key, "label": available[wc_key],
            "squad_overlap": overlap,
            "transfers_needed": transfers_needed,
            "urgency": urgency,
            "horizon_uplift": round(horizon_uplift, 1),
            "per_gw_uplift": round(per_gw_uplift, 1),
            "current_horizon_xp": round(current_horizon_xp, 1),
            "optimal_horizon_xp": round(optimal_horizon_xp, 1),
            "xi": wc_xi, "bench": wc_bench, "captain": wc_cap,
            "transfers_in": transfers_in,
            "transfers_out": transfers_out,
            "enables": sorted(enables, key=lambda e: -e["uplift"]),
            "deadline": WC1_DEADLINE if wc_key == "wildcard_1" else total_gws,
            "explainer": CHIP_EXPLAINERS["wildcard"],
            "necessity": wc_necessity,
        }
        break

    # --- This week's recommendation (simple, direct) ---
    play_chips = [c for c in chips_out if c["verdict"] == "play"]
    if play_chips:
        this_week = {
            "action": "play",
            "chip": play_chips[0]["chip"],
            "label": play_chips[0]["label"],
            "reason": play_chips[0]["reason"],
        }
    else:
        this_week = {
            "action": "none",
            "reason": "No chip this week — save them for DGWs/BGWs" if not has_any_dgw and not has_any_bgw
                else "No chip this week — better weeks ahead",
        }

    # --- Season chip plan ---
    plan = []
    for c in chips_out:
        chip_plan = {
            "chip": c["chip"],
            "label": c["label"],
            "verdict": c["verdict"],
            "reason": c["reason"],
        }
        if c["verdict"] == "hold":
            if c["chip"] in ("triple_captain", "bench_boost"):
                chip_plan["target"] = "Confirmed DGW (typically GW29-37)"
                chip_plan["action_now"] = "Build squad depth through weekly FTs"
            elif c["chip"] == "free_hit":
                chip_plan["target"] = "Confirmed BGW (typically GW29) or loaded DGW"
                chip_plan["action_now"] = "No action needed — FH builds its own squad"
        elif c["verdict"] == "wait":
            best = c.get("best_gw", {})
            chip_plan["target"] = f"GW{best.get('event', '?')}"
        elif c["verdict"] == "play":
            chip_plan["target"] = f"This week (GW{start_gw})"
        plan.append(chip_plan)

    if wildcard_data:
        per_gw_up = wildcard_data.get("per_gw_uplift", 0)
        wc_urgent = wildcard_data["urgency"] == "high" or per_gw_up >= 3.0
        wc_plan = {
            "chip": wildcard_data["chip"],
            "label": wildcard_data["label"],
            "verdict": "use_before" if wc_urgent else "hold",
            "reason": (
                f"{wildcard_data['transfers_needed']} transfers for +{per_gw_up:.1f} xP/GW"
                if wc_urgent
                else f"Squad is {wildcard_data['squad_overlap']}/15 optimal "
                     f"(+{per_gw_up:.1f} xP/GW) — save WC"
            ),
            "target": f"Before GW{wildcard_data['deadline']}" if wc_urgent
                else f"Before DGW run (deadline GW{wildcard_data['deadline']})",
            "action_now": f"Use WC — +{wildcard_data.get('horizon_uplift', 0):.0f} total xP over horizon"
                if wc_urgent
                else "Improve squad through weekly FTs first",
        }
        plan.append(wc_plan)

    # Chips resetting: show which chips come back in the second half
    second_half_resets = []
    if first_half:
        all_first_half_used = {c["name"] for c in chips_used_raw if c["event"] <= WC1_DEADLINE}
        chip_name_map = {"3xc": "Triple Captain", "bboost": "Bench Boost", "freehit": "Free Hit", "wildcard": "Wildcard"}
        for api_name, label in chip_name_map.items():
            if api_name in all_first_half_used:
                second_half_resets.append(label)

    return {
        "overall_rank": overall_rank,
        "strategy": strategy,
        "current_gw": start_gw,
        "first_half": first_half,
        "reset_gw": WC1_DEADLINE + 1,
        "this_week": this_week,
        "plan": plan,
        "second_half_resets": second_half_resets,
        "chips_used": [
            {"name": CHIP_NAMES.get(c["name"], c["name"]), "event": c["event"]}
            for c in chips_used_raw
        ],
        "chips_available": list(available.values()),
        "has_dgw_scheduled": has_any_dgw,
        "has_bgw_scheduled": has_any_bgw,
        "dgw_gameweeks": dgw_events,
        "bgw_gameweeks": bgw_events,
        "schedule": schedule,
        "chips": chips_out,
        "wildcard": wildcard_data,
    }


# ---------------------------------------------------------------------------
# Fixture ticker — per-player fixture run for next N GWs
# ---------------------------------------------------------------------------

@router.get("/fixture-ticker")
def fixture_ticker(
    db: Session = Depends(get_db),
    horizon: int = Query(6, ge=1, le=10),
    player_ids: str = Query(None, description="Comma-separated player IDs"),
):
    models = _get_live_models(db)
    next_rows = build_next_gw_features(db, horizon=horizon)
    if not next_rows or not models:
        return []

    # Predict per-GW so each fixture gets its own xP (not summed across GWs)
    rows_by_event: dict[int, list[dict]] = {}
    for row in next_rows:
        ev = row.get("event", 0)
        rows_by_event.setdefault(ev, []).append(row)
    per_fixture_xp: dict[tuple[int, int], float] = {}  # (player_id, fixture_id) -> xp
    for ev, ev_rows in rows_by_event.items():
        gw_xps, _ = predict_xp_with_models(models, ev_rows)
        for row in ev_rows:
            pid = row["player_id"]
            fid = row.get("fixture_id")
            per_fixture_xp[(pid, fid)] = gw_xps.get(pid, 0)

    players_db = {p.id: p for p in db.query(Player).all()}
    teams_map = {t.id: t.short_name for t in db.query(Team).all()}

    fdr_data = compute_fdr(db)
    fdr_lookup: dict[tuple[int, int], int] = {}
    for item in fdr_data:
        fid = item["fixture_id"]
        fdr_lookup[(fid, item["team_h_id"])] = item.get("fdr_home", 3)
        fdr_lookup[(fid, item["team_a_id"])] = item.get("fdr_away", 3)

    filter_ids = None
    if player_ids:
        filter_ids = set(int(x.strip()) for x in player_ids.split(",") if x.strip().isdigit())

    per_player: dict[int, list] = {}
    for row in next_rows:
        pid = row["player_id"]
        if filter_ids and pid not in filter_ids:
            continue
        p = players_db.get(pid)
        if not p:
            continue
        fix_id = row.get("fixture_id")
        is_home = row.get("is_home", False)
        event = row.get("event", 0)
        opp_name = row.get("opponent", teams_map.get(row.get("opponent_id"), "?"))
        difficulty = fdr_lookup.get((fix_id, p.team), 3) if fix_id else 3
        xp = per_fixture_xp.get((pid, fix_id), 0)

        if pid not in per_player:
            per_player[pid] = []
        per_player[pid].append({
            "event": event,
            "fixture_id": fix_id,
            "opponent": opp_name,
            "is_home": bool(is_home),
            "difficulty": difficulty,
            "xp": round(xp, 2),
        })

    result = []
    for pid, fixtures in per_player.items():
        p = players_db.get(pid)
        if not p:
            continue
        fixtures.sort(key=lambda f: f["event"])
        total_xp = round(sum(f["xp"] for f in fixtures), 2)
        avg_xp = round(total_xp / len(fixtures), 2) if fixtures else 0
        result.append({
            "player_id": pid,
            "web_name": p.web_name,
            "team": teams_map.get(p.team, "?"),
            "pos": POS_NAMES.get(p.element_type, "?"),
            "fixtures": fixtures,
            "total_xp": total_xp,
            "avg_xp": avg_xp,
        })

    result.sort(key=lambda x: x["total_xp"], reverse=True)
    if not filter_ids:
        result = result[:50]
    return result


# ---------------------------------------------------------------------------
# Set piece takers — penalties, corners, free kicks
# ---------------------------------------------------------------------------

@router.get("/set-pieces")
def set_pieces(db: Session = Depends(get_db)):
    players_db = db.query(Player).all()
    teams_map = {t.id: t.short_name for t in db.query(Team).all()}
    _, player_xps, _ = _compute_all_xp(db)

    result = []
    for p in players_db:
        pens = p.penalties_order is not None and p.penalties_order == 1
        corners = p.corners_and_indirect_freekicks_order is not None and p.corners_and_indirect_freekicks_order <= 2
        fks = p.direct_freekicks_order is not None and p.direct_freekicks_order <= 2
        if not (pens or corners or fks):
            continue
        if p.status in ("u",):
            continue
        result.append({
            "player_id": p.id,
            "web_name": p.web_name,
            "team": teams_map.get(p.team, "?"),
            "pos": POS_NAMES.get(p.element_type, "?"),
            "penalties": pens,
            "corners": corners,
            "free_kicks": fks,
            "penalties_order": p.penalties_order,
            "corners_order": p.corners_and_indirect_freekicks_order,
            "free_kicks_order": p.direct_freekicks_order,
            "xp": round(player_xps.get(p.id, 0), 2),
            "ownership": p.selected_by_percent or 0,
        })

    result.sort(key=lambda x: x["xp"], reverse=True)
    return result


# ---------------------------------------------------------------------------
# Player risk assessment — yellow card danger, injury, rotation, fixture difficulty
# ---------------------------------------------------------------------------

@router.get("/player-risk/{manager_id}")
async def player_risk(
    manager_id: int,
    db: Session = Depends(get_db),
):
    try:
        info, picks = await _get_current_squad(manager_id, db)
    except Exception:
        return []

    squad_ids = [p["element"] for p in picks]

    players_db = {p.id: p for p in db.query(Player).all()}
    teams_map = {t.id: t.short_name for t in db.query(Team).all()}
    _, player_xps, _ = _compute_all_xp(db)

    fdr_data = compute_fdr(db)
    team_next_fdr: dict[int, list[int]] = {}
    for item in fdr_data:
        tid_h = item["team_h_id"]
        tid_a = item["team_a_id"]
        if tid_h not in team_next_fdr:
            team_next_fdr[tid_h] = []
        team_next_fdr[tid_h].append(item.get("fdr_home", 3))
        if tid_a not in team_next_fdr:
            team_next_fdr[tid_a] = []
        team_next_fdr[tid_a].append(item.get("fdr_away", 3))

    latest_event = db.query(Event).filter(
        Event.finished == True, Event.data_checked == True
    ).order_by(Event.id.desc()).first()
    current_gw = latest_event.id if latest_event else 1
    recent_window = 5

    result = []
    for pid in squad_ids:
        p = players_db.get(pid)
        if not p:
            continue

        risks = []
        risk_score = 0

        yc = p.yellow_cards or 0
        if yc >= 4:
            severity = "high" if yc == 4 else "medium"
            risks.append({
                "type": "yellow_cards",
                "detail": f"{yc} yellow cards — {'1 away from suspension' if yc == 4 else 'accumulation risk'}",
                "severity": severity,
            })
            risk_score += 35 if yc == 4 else 15

        if p.status and p.status != "a":
            status_map = {"d": "doubtful", "i": "injured", "s": "suspended", "n": "not available"}
            label = status_map.get(p.status, p.status)
            cop = p.chance_of_playing_next_round
            detail = f"Status: {label}"
            if cop is not None:
                detail += f" ({cop}% chance of playing)"
            severity = "high" if p.status in ("i", "s", "n") else "medium"
            risks.append({"type": "availability", "detail": detail, "severity": severity})
            if p.status in ("i", "s", "n"):
                risk_score += 40
            elif cop is not None and cop < 50:
                risk_score += 30
            else:
                risk_score += 15

        recent_pf = (
            db.query(PlayerFixture)
            .filter(
                PlayerFixture.player_id == pid,
                PlayerFixture.event >= current_gw - recent_window,
                PlayerFixture.event <= current_gw,
            )
            .all()
        )
        if recent_pf:
            avg_mins = sum(pf.minutes for pf in recent_pf) / len(recent_pf)
            starts = sum(1 for pf in recent_pf if pf.starts)
            start_rate = starts / len(recent_pf)
            if start_rate < 0.5 and len(recent_pf) >= 3:
                risks.append({
                    "type": "rotation",
                    "detail": f"Started {starts}/{len(recent_pf)} recent matches (avg {avg_mins:.0f} min)",
                    "severity": "high" if start_rate < 0.3 else "medium",
                })
                risk_score += 25 if start_rate < 0.3 else 15

        next_fdrs = team_next_fdr.get(p.team, [])[:3]
        if next_fdrs:
            avg_fdr = sum(next_fdrs) / len(next_fdrs)
            hard_count = sum(1 for f in next_fdrs if f >= 4)
            if hard_count >= 2 or avg_fdr >= 4:
                risks.append({
                    "type": "fixtures",
                    "detail": f"Next {len(next_fdrs)} fixtures avg FDR {avg_fdr:.1f} ({hard_count} hard)",
                    "severity": "high" if avg_fdr >= 4.5 else "medium",
                })
                risk_score += 20 if avg_fdr >= 4.5 else 10

        risk_score = min(risk_score, 100)

        result.append({
            "player_id": pid,
            "web_name": p.web_name,
            "team": teams_map.get(p.team, "?"),
            "pos": POS_NAMES.get(p.element_type, "?"),
            "risk_score": risk_score,
            "risks": risks,
            "xp": round(player_xps.get(pid, 0), 2),
        })

    result.sort(key=lambda x: x["risk_score"], reverse=True)
    return result


# ---------------------------------------------------------------------------
# xP Accuracy Tracker — predicted vs actual per finished GW
# ---------------------------------------------------------------------------

BUCKET_KEYS = {
    "zeros (0)": "zeros",
    "blanks (1-2)": "blanks",
    "tickers (3-4)": "tickers",
    "haulers (5+)": "haulers",
}


@router.get("/accuracy")
def get_accuracy(
    db: Session = Depends(get_db),
    population: str = Query(
        "all rows",
        description="all rows | played (1+ min) | started (60+ min)",
    ),
):
    """Walk-forward accuracy: for each GW, models are trained on PRIOR GWs only.

    Previously this trained on every finished GW via _get_live_models and then
    scored those same rows — training error, not predictive accuracy. It also
    read predict_xp_with_models' per-player dict, which sums a DGW player's two
    fixtures into one value and then compared that total against each fixture's
    actual points separately.

    Both are fixed by going through walk_forward_xp (per-fixture predictions,
    trained only on prior GWs) and analysis.evaluate (baseline recomputed from
    data on exactly the same rows).
    """
    global _cached_accuracy, _cached_accuracy_gw

    latest_gw = (
        db.query(Event.id)
        .filter(Event.finished == True, Event.data_checked == True)
        .order_by(Event.id.desc())
        .first()
    )
    current_gw = latest_gw[0] if latest_gw else 0

    if _cached_accuracy is None or _cached_accuracy_gw != current_gw:
        rows = _get_cached_feature_rows(db)
        if not rows:
            return {"error": "No feature rows available"}

        predictions = walk_forward_xp(rows)
        if not predictions:
            return {"error": "Not enough gameweeks for walk-forward evaluation"}

        baseline_lookup = build_baseline_lookup(db)
        _cached_accuracy = {
            "results": compare(predictions, baseline_lookup, db),
            "predictions": predictions,
            "baseline_lookup": baseline_lookup,
        }
        _cached_accuracy_gw = current_gw

    results = _cached_accuracy["results"]
    predictions = _cached_accuracy["predictions"]
    baseline_lookup = _cached_accuracy["baseline_lookup"]

    pop = results["populations"].get(population)
    if pop is None:
        return {
            "error": f"Unknown population '{population}'",
            "available": list(results["populations"].keys()),
        }

    overall_rmse = round(pop["overall"]["model"]["rmse"], 3)
    baseline_rmse = round(pop["overall"]["baseline"]["rmse"], 3)

    bucket_out = {}
    for label, seg in pop["buckets"].items():
        bucket_out[BUCKET_KEYS.get(label, label)] = {
            "model_rmse": round(seg["model"]["rmse"], 3),
            "baseline_rmse": round(seg["baseline"]["rmse"], 3),
            "n": seg["model"]["n"],
        }

    pos_out = {
        label: {
            "rmse": round(seg["model"]["rmse"], 3),
            "baseline_rmse": round(seg["baseline"]["rmse"], 3),
            "n": seg["model"]["n"],
        }
        for label, seg in pop["positions"].items()
    }

    # Per-GW trend, restricted to the selected population. Baseline is scored on
    # the same rows, so rows without a baseline value are excluded from both.
    pop_filter = EVAL_POPULATIONS[population]
    by_gw_rows: dict[int, list[dict]] = {}
    for p in predictions:
        if pop_filter(p) and (p["player_id"], p["event"]) in baseline_lookup:
            by_gw_rows.setdefault(p["event"], []).append(p)

    gw_results = []
    for ev in sorted(by_gw_rows):
        ev_preds = by_gw_rows[ev]
        errs = [(p["actual_points"] - p["predicted_points"]) ** 2 for p in ev_preds]
        base_errs = [
            (p["actual_points"] - baseline_lookup[(p["player_id"], p["event"])]) ** 2
            for p in ev_preds
        ]
        gw_results.append({
            "event": ev,
            "rmse": round(math.sqrt(sum(errs) / len(errs)), 3),
            "baseline_rmse": round(math.sqrt(sum(base_errs) / len(base_errs)), 3),
            "n_players": len(ev_preds),
        })

    # Best / worst calls on the most recent evaluated GW
    players = {p.id: p for p in db.query(Player).all()}
    teams = {t.id: t.short_name for t in db.query(Team).all()}
    last_event = max(by_gw_rows) if by_gw_rows else None
    last_gw_calls = []
    for p in by_gw_rows.get(last_event, []):
        player = players.get(p["player_id"])
        last_gw_calls.append({
            "player": player.web_name if player else f"#{p['player_id']}",
            "team": teams.get(player.team, "?") if player else "?",
            "pos": POS_NAMES.get(player.element_type, "?") if player else "?",
            "predicted": round(p["predicted_points"], 2),
            "actual": p["actual_points"],
            "diff": round(abs(p["actual_points"] - p["predicted_points"]), 2),
        })
    last_gw_calls.sort(key=lambda x: x["diff"], reverse=True)
    biggest_misses = last_gw_calls[:10]
    best_calls = sorted(last_gw_calls, key=lambda x: x["diff"])[:10]

    # Ranking + calibration. Bucket-conditional RMSE cannot measure whether the
    # model IDENTIFIES returns — a true conditional-mean predictor minimises
    # RMSE and then looks bad on any outcome-selected bucket. These do measure it.
    rank = pop.get("ranking", {})
    identification = {
        "haul_base_rate": round(rank.get("model", {}).get("haul_base_rate", 0), 4),
        "model": {
            "spearman": round(rank.get("model", {}).get("spearman", 0), 4),
            "precision_at": {str(k): round(v, 4) for k, v in rank.get("model", {}).get("precision_at", {}).items()},
            "mean_actual_at": {str(k): round(v, 3) for k, v in rank.get("model", {}).get("mean_actual_at", {}).items()},
        },
        "baseline": {
            "spearman": round(rank.get("baseline", {}).get("spearman", 0), 4),
            "precision_at": {str(k): round(v, 4) for k, v in rank.get("baseline", {}).get("precision_at", {}).items()},
            "mean_actual_at": {str(k): round(v, 3) for k, v in rank.get("baseline", {}).get("mean_actual_at", {}).items()},
        },
    }
    calibration = [
        {
            "pred_lo": round(b["pred_lo"], 2),
            "pred_hi": round(b["pred_hi"], 2),
            "n": b["n"],
            "mean_pred": round(b["mean_pred"], 3),
            "mean_actual": round(b["mean_actual"], 3),
            "gap": round(b["mean_actual"] - b["mean_pred"], 3),
            "haul_rate": round(b["haul_rate"], 4),
        }
        for b in pop.get("calibration", [])
    ]

    return {
        "walk_forward": True,
        "population": population,
        "available_populations": list(results["populations"].keys()),
        "identification": identification,
        "calibration": calibration,
        "overall_rmse": overall_rmse,
        "baseline_rmse": baseline_rmse,
        "overall_mae": round(pop["overall"]["model"]["mae"], 3),
        "baseline_mae": round(pop["overall"]["baseline"]["mae"], 3),
        "improvement_pct": round((1 - overall_rmse / baseline_rmse) * 100, 1) if baseline_rmse > 0 else 0,
        "total_predictions": pop["overall"]["model"]["n"],
        "dropped_no_baseline": results["dropped_no_baseline"],
        "by_gw": gw_results,
        "by_position": pos_out,
        "by_bucket": bucket_out,
        "recent_calls": {
            "event": last_event,
            "biggest_misses": biggest_misses,
            "best_calls": best_calls,
        },
    }


# ---------------------------------------------------------------------------
# Fixture Probabilities — CS chance per fixture + goal-scoring probability
# ---------------------------------------------------------------------------

@router.get("/fixture-probabilities")
def get_fixture_probabilities(
    db: Session = Depends(get_db),
    horizon: int = Query(3, ge=1, le=6, description="GWs ahead"),
):
    """Per-fixture clean sheet probability by team and goal-scoring probability by player."""
    import numpy as np

    players_db = {p.id: p for p in db.query(Player).all()}
    teams_map = {t.id: t.short_name for t in db.query(Team).all()}

    rows = build_next_gw_features(db, horizon=horizon)
    if not rows:
        return {"error": "No upcoming fixture data"}

    models = _get_live_models(db)
    if not models or "cs" not in models or "goals" not in models:
        return {"error": "Models not available"}

    events = sorted(set(r["event"] for r in rows))

    # --- Per-fixture CS probability by team ---
    cs_by_fixture = []
    # --- Per-fixture goal probability by player ---
    goals_by_player = []

    for ev in events:
        ev_rows = [r for r in rows if r["event"] == ev]
        if not ev_rows:
            continue

        # CS probabilities
        cs_proba = models["cs"].predict_proba(_extract_X(ev_rows, CS_FEATURES))
        cs_idx = list(models["cs"].classes_).index(1) if 1 in models["cs"].classes_ else -1
        cs_sigmoid = cs_proba[:, cs_idx] if cs_idx >= 0 else np.zeros(len(ev_rows))
        cs_baseline = np.array([r["cs_rate"] for r in ev_rows])
        cs_pred = 0.8 * cs_sigmoid + 0.2 * cs_baseline

        # Goals predictions
        goals_pred = models["goals"].predict(_extract_X(ev_rows, GOALS_FEATURES))
        goals_pred = np.clip(goals_pred, 0, None)

        for i, r in enumerate(ev_rows):
            pid = r["player_id"]
            p = players_db.get(pid)
            if not p:
                continue

            cs_prob = float(cs_pred[i])
            goal_prob = float(goals_pred[i])
            opponent = r.get("opponent", teams_map.get(r.get("opponent_id"), "?"))
            is_home = r.get("is_home", 0) > 0.5

            # CS: include DEF/GK players (they benefit from CS points)
            if p.element_type in (1, 2):
                cs_by_fixture.append({
                    "event": r["event"],
                    "player_id": pid,
                    "web_name": p.web_name,
                    "team": teams_map.get(p.team, "?"),
                    "pos": POS_NAMES.get(p.element_type, "?"),
                    "opponent": opponent,
                    "is_home": is_home,
                    "cs_probability": round(cs_prob, 3),
                    "ownership": float(p.selected_by_percent or 0),
                })

            # Goals: include MID/FWD (and high-xG DEF)
            if p.element_type in (3, 4) or (p.element_type == 2 and goal_prob > 0.08):
                # P(at least 1 goal) ≈ 1 - e^(-xG) for a Poisson process
                p_score = round(1 - math.exp(-goal_prob), 3) if goal_prob > 0 else 0
                goals_by_player.append({
                    "event": r["event"],
                    "player_id": pid,
                    "web_name": p.web_name,
                    "team": teams_map.get(p.team, "?"),
                    "pos": POS_NAMES.get(p.element_type, "?"),
                    "opponent": opponent,
                    "is_home": is_home,
                    "expected_goals": round(goal_prob, 3),
                    "goal_probability": p_score,
                    "ownership": float(p.selected_by_percent or 0),
                })

    # Aggregate CS by team per fixture (average across team's DEF/GK)
    team_cs: dict[tuple, list] = {}
    for entry in cs_by_fixture:
        key = (entry["event"], entry["team"])
        team_cs.setdefault(key, []).append(entry["cs_probability"])

    cs_summary = []
    for (ev, team), probs in sorted(team_cs.items()):
        avg_cs = sum(probs) / len(probs)
        # Find the fixture opponent from any entry
        sample = next(e for e in cs_by_fixture if e["event"] == ev and e["team"] == team)
        cs_summary.append({
            "event": ev,
            "team": team,
            "opponent": sample["opponent"],
            "is_home": sample["is_home"],
            "cs_probability": round(avg_cs, 3),
            "player_count": len(probs),
        })
    cs_summary.sort(key=lambda x: (x["event"], -x["cs_probability"]))

    # Top goal scorers per GW (20 per event)
    goals_by_player.sort(key=lambda x: (x["event"], -x["goal_probability"]))
    goals_capped = []
    for ev in events:
        ev_goals = [g for g in goals_by_player if g["event"] == ev]
        goals_capped.extend(ev_goals[:20])

    return {
        "events": events,
        "clean_sheets": cs_summary,
        "goal_scorers": goals_capped,
    }


# ---------------------------------------------------------------------------
# Rank Mover — the "move my rank" differential engine
# ---------------------------------------------------------------------------
# EO is computed ourselves from sampled real manager teams (the LiveFPL endpoint
# is dead — see services.fpl_client.compute_effective_ownership). Two layers:
# (1) the flat analytic form swing[p] = (your_mult[p] - EO[p]/100) * xP[p] and its
# variance-aware chase/protect, and (2) the Monte Carlo engine (the `mc` block) that
# draws each player's points from the model's full pmf, scores you against the K real
# bracket teams per draw, and reads off your RANK among them — the shape and rank
# info the analytic form provably cannot reach. Decisions rank against your-bracket
# EO (your actual field); elite EO is shown alongside as "what the sharks do".

@router.get("/rank-mover")
async def get_rank_mover(
    manager_id: int = Query(..., description="Your FPL entry/manager id"),
    db: Session = Depends(get_db),
    k: int = Query(100, ge=20, le=500, description="Managers sampled per bracket"),
):
    """Rank every decision by expected rank movement for a specific manager.

    Pre-deadline the upcoming GW's real picks don't exist, so EO + your team are
    sampled from the latest finished GW (EO is sticky week-to-week); xP is the
    upcoming-GW projection. Response notes both GWs."""
    try:
        info = await get_manager_info(manager_id)
    except Exception as e:
        return {"error": f"Could not fetch manager {manager_id}: {e}"}

    overall_rank = info.get("summary_overall_rank")

    eo_gw_row = (
        db.query(Event.id)
        .filter(Event.finished == True, Event.data_checked == True)
        .order_by(Event.id.desc())
        .first()
    )
    if not eo_gw_row:
        return {"error": "No finished gameweek to sample EO from yet"}
    eo_gw = eo_gw_row[0]

    try:
        picks = (await get_manager_picks(manager_id, eo_gw)).get("picks", [])
    except Exception as e:
        return {"error": f"Could not fetch your team for GW{eo_gw}: {e}"}
    if not picks:
        return {"error": f"No picks found for manager {manager_id} in GW{eo_gw}"}

    your_mult = your_multipliers(picks)

    try:
        # Raw field teams (the Monte Carlo engine scores each individually); EO is
        # the aggregate of the same sample, so no extra fetching.
        field_mine, n_mine = await sample_manager_teams(eo_gw, k=k, around_rank=overall_rank)
        field_elite, n_elite = await sample_manager_teams(eo_gw, k=k, around_rank=None)
    except Exception as e:
        return {"error": f"EO sampling failed: {e}"}
    if not field_mine or not field_elite or n_mine == 0 or n_elite == 0:
        return {"error": f"EO sampling returned no manager teams (mine={n_mine}, elite={n_elite}) — cannot compute rank movement"}
    eo_mine = aggregate_eo(field_mine)
    eo_elite = aggregate_eo(field_elite)

    xp_rows, player_xps, breakdowns = _compute_all_xp(db)
    xp_gw = xp_rows[0]["event"] if xp_rows else eo_gw + 1

    players_db = {p.id: p for p in db.query(Player).all()}
    teams_map = {t.id: t.short_name for t in db.query(Team).all()}

    # Var[S_p] = pred_std**2 from the distributional model. NOTE: breakdowns keep
    # only the FIRST fixture's pred_std per player (see predict_xp_with_models), so a
    # DGW under-counts variance in this analytic form. The MC block below avoids it
    # (it sums per-fixture pmf draws); this analytic var does not.
    var = {pid: float(bd.get("pred_std", 0.0)) ** 2 for pid, bd in breakdowns.items()}

    # Descriptive decomposition (the flat form): EV rank drift per player. This is
    # NOT a decision ranker — EO cancels from decisions on the mean; it only tells
    # you where your expected score sits vs the field, player by player.
    swings = rank_swing(your_mult, eo_mine, player_xps)

    # Baseline distribution of D (your score minus your bracket's).
    base_mu, base_sigma = relative_score_moments(your_mult, eo_mine, player_xps, var)

    def _meta(pid: int) -> dict:
        p = players_db.get(pid)
        bd = breakdowns.get(pid, {})
        return {
            "player_id": pid,
            "web_name": p.web_name if p else str(pid),
            "pos": POS_NAMES.get(p.element_type, "?") if p else "?",
            "team": teams_map.get(p.team, "?") if p else "?",
            "cost": p.now_cost if p else 0,
            "xp": round(player_xps.get(pid, 0.0), 2),
            "std": round(float(bd.get("pred_std", 0.0)), 2) if bd else 0.0,
            "eo_mine": round(eo_mine.get(pid, 0.0), 1),
            "eo_elite": round(eo_elite.get(pid, 0.0), 1),
            "p_haul": round(bd.get("p_haul", 0.0), 3) if bd else 0.0,
        }

    # --- Your squad: EV swing + how much rank VARIANCE each player drives ---
    squad = []
    for pid, mult in your_mult.items():
        m = _meta(pid)
        m["your_mult"] = mult
        w = mult - eo_mine.get(pid, 0.0) / 100.0
        m["swing"] = round(swings.get(pid, 0.0), 3)       # EV contribution to D
        m["var_contrib"] = round(w * w * var.get(pid, 0.0), 3)  # variance share
        squad.append(m)
    squad.sort(key=lambda r: r["swing"])  # most negative EV exposure first
    net_swing = round(sum(r["swing"] for r in squad), 3)

    # --- Captaincy board: the FULL D distribution under each captain choice ---
    # For each owned starter, move the armband to them and recompute (mu, sigma),
    # then score chase (mu+zσ) and protect (mu-zσ). Same ordering info, both lenses.
    cur_cap = next((pid for pid, mt in your_mult.items() if mt >= 2), None)
    captain_board = []
    for pid, mult in your_mult.items():
        if mult < 1:
            continue  # only starters can wear the armband
        trial = dict(your_mult)
        if cur_cap is not None:
            trial[cur_cap] = 1
        trial[pid] = 2
        mu, sigma = relative_score_moments(trial, eo_mine, player_xps, var)
        chase, protect = chase_protect_utils(mu, sigma)
        m = _meta(pid)
        m["mu_D"] = round(mu, 2)
        m["sigma_D"] = round(sigma, 2)
        m["chase"] = round(chase, 2)
        m["protect"] = round(protect, 2)
        captain_board.append(m)
    ev_cap = max(captain_board, key=lambda r: r["xp"])["web_name"] if captain_board else None
    chase_cap = max(captain_board, key=lambda r: r["chase"])["web_name"] if captain_board else None
    protect_cap = max(captain_board, key=lambda r: r["protect"])["web_name"] if captain_board else None

    # --- Chase targets: not-owned players whose variance you'd ADD by starting them.
    # Ranked by chase utility of D with the player hypothetically started (mult 1),
    # isolating their differential character. High-xP low-EO players rise; pure punts
    # must still clear their mean deficit (the mean term penalises low xP).
    chase_targets = []
    for pid, xp in player_xps.items():
        if your_mult.get(pid, 0) > 0 or xp < 3.0:
            continue
        trial = dict(your_mult)
        trial[pid] = 1
        mu, sigma = relative_score_moments(trial, eo_mine, player_xps, var)
        chase, _ = chase_protect_utils(mu, sigma)
        m = _meta(pid)
        m["chase_gain"] = round(chase - (base_mu + Z_QUANTILE * base_sigma), 3)
        chase_targets.append(m)
    chase_targets.sort(key=lambda r: r["chase_gain"], reverse=True)

    # --- Protect gaps: heavily-owned players you DON'T have. Not owning them is the
    # variance you can't control — if they haul you fall with no offset. Own them to
    # move with the pack. Ranked by the EV rank you bleed by their absence.
    protect_gaps = []
    for pid, eo_m in eo_mine.items():
        if your_mult.get(pid, 0) > 0 or eo_m < 50.0:
            continue
        xp = player_xps.get(pid, 0.0)
        if xp <= 0:
            continue
        m = _meta(pid)
        m["bleed"] = round(-(eo_m / 100.0) * xp, 3)
        protect_gaps.append(m)
    protect_gaps.sort(key=lambda r: r["bleed"])

    # --- Monte Carlo rank distribution: the layer the analytic form can't reach ---
    # Draw each player's GW points from the model's FULL pmf, score YOU and every
    # sampled bracket manager on the same draws, read off your rank among them. The
    # analytic chase/protect above only know the mean & variance of the gap to the
    # field AVERAGE; this knows your position in the real field and the haul-tail
    # shape. MC is additive — any failure leaves the analytic response intact.
    mc = None
    try:
        pmf_data = _get_pmf_data(db)
        if pmf_data["pmfs"]:
            field_players = {pk["element"] for picks in field_mine.values() for pk in picks}
            player_ids = sorted(set(your_mult) | field_players)
            S, pid_index = simulate_player_scores(
                player_ids, pmf_data["pmfs"], pmf_data["shift"],
                pmf_data["points"], n_draws=5000, seed=0,
            )
            fs = field_score_matrix(field_mine, pid_index, S)
            base_rs = rank_stats(your_mult, pid_index, S, fs)

            mc_board = []
            for pid, mult in your_mult.items():
                if mult < 1:
                    continue  # only starters can wear the armband
                trial = dict(your_mult)
                if cur_cap is not None:
                    trial[cur_cap] = 1
                trial[pid] = 2
                rs = rank_stats(trial, pid_index, S, fs)
                mm = _meta(pid)
                mm["e_beat"] = round(rs["e_beat"], 3)   # expected bracket position (↑ better)
                mm["chase"] = round(rs["chase"], 3)     # good-case position (p90)
                mm["protect"] = round(rs["protect"], 3) # floor (p10)
                # P(this armband beats the CURRENT pick), paired on identical draws
                mm["p_improve"] = round(float((rs["beat_frac"] > base_rs["beat_frac"]).mean()), 3)
                mc_board.append(mm)

            mc = {
                "n_draws": 5000,
                "e_beat": round(base_rs["e_beat"], 3),
                "chase": round(base_rs["chase"], 3),
                "protect": round(base_rs["protect"], 3),
                "mc_ev_captain": max(mc_board, key=lambda r: r["e_beat"])["web_name"] if mc_board else None,
                "mc_chase_captain": max(mc_board, key=lambda r: (r["chase"], r["e_beat"]))["web_name"] if mc_board else None,
                "mc_protect_captain": max(mc_board, key=lambda r: (r["protect"], r["e_beat"]))["web_name"] if mc_board else None,
                "captain_board": sorted(mc_board, key=lambda r: r["e_beat"], reverse=True),
                # Correctness check: MC E[your − field] must match the analytic full
                # E[D] = base_mu (relative_score_moments over ALL players) up to MC
                # noise. NOT net_swing — that sums your owned squad only and omits the
                # drag from template you don't hold, so it is not E[D].
                "field_gap_check": round(base_rs["your_mean"] - base_rs["field_mean"], 3),
                "base_mu_check": round(base_mu, 3),
            }
    except Exception as e:
        mc = {"error": f"MC unavailable: {e}"}

    return {
        "manager_id": manager_id,
        "manager_name": f"{info.get('player_first_name', '')} {info.get('player_last_name', '')}".strip(),
        "overall_rank": overall_rank,
        "eo_gw": eo_gw,
        "xp_gw": xp_gw,
        "k_requested": k,
        "n_mine_loaded": n_mine,
        "n_elite_loaded": n_elite,
        "z_quantile": Z_QUANTILE,
        "net_swing": net_swing,          # E[D]: expected points vs your bracket
        "rank_sigma": round(base_sigma, 2),  # std of that gap — your rank volatility
        "ev_captain": ev_cap,            # max xP (expected-value optimal)
        "chase_captain": chase_cap,      # best upside (rank-chaser's pick)
        "protect_captain": protect_cap,  # best floor (rank-defender's pick)
        "squad": squad,
        "captain_board": captain_board,
        "chase_targets": chase_targets[:15],
        "protect_gaps": protect_gaps[:10],
        "mc": mc,                        # Monte Carlo rank distribution (None/err-safe)
    }


# ---------------------------------------------------------------------------
# Price Watch — transfer velocity and price change predictions
# ---------------------------------------------------------------------------

@router.get("/price-watch")
async def get_price_watch(db: Session = Depends(get_db)):
    import asyncio

    bootstrap = await get_bootstrap()
    elements = bootstrap.get("elements", [])

    teams = {t.id: t.short_name for t in db.query(Team).all()}
    _, player_xps, _ = _compute_all_xp(db)

    risers = []
    fallers = []

    for el in elements:
        if el.get("status") in ("u",):
            continue

        transfers_in = el.get("transfers_in_event", 0)
        transfers_out = el.get("transfers_out_event", 0)
        net = transfers_in - transfers_out
        ownership = float(el.get("selected_by_percent", 0) or 0)
        cost = el.get("now_cost", 0)
        cost_change_event = el.get("cost_change_event", 0)
        pid = el["id"]

        if ownership <= 0 and abs(net) < 1000:
            continue

        velocity = net / max(ownership, 0.1)

        entry = {
            "player_id": pid,
            "web_name": el.get("web_name", "?"),
            "team": teams.get(el.get("team"), "?"),
            "pos": POS_NAMES.get(el.get("element_type"), "?"),
            "current_price": cost,
            "price_display": f"£{cost / 10:.1f}m",
            "ownership": ownership,
            "transfers_in": transfers_in,
            "transfers_out": transfers_out,
            "net_transfers": net,
            "velocity": round(velocity, 2),
            "cost_change_event": cost_change_event,
            "xp": round(player_xps.get(pid, 0), 2),
        }

        if net > 0 and velocity > 2.0:
            entry["price_direction"] = "rising"
            entry["confidence"] = "high" if velocity > 5.0 else "medium"
            risers.append(entry)
        elif net > 0 and velocity > 0.5:
            entry["price_direction"] = "rising"
            entry["confidence"] = "low"
            risers.append(entry)
        elif net < 0 and velocity < -2.0:
            entry["price_direction"] = "falling"
            entry["confidence"] = "high" if velocity < -5.0 else "medium"
            fallers.append(entry)
        elif net < 0 and velocity < -0.5:
            entry["price_direction"] = "falling"
            entry["confidence"] = "low"
            fallers.append(entry)

    risers.sort(key=lambda x: x["velocity"], reverse=True)
    fallers.sort(key=lambda x: x["velocity"])

    return {
        "risers": risers[:15],
        "fallers": fallers[:15],
        "your_squad_alerts": [],
    }


# ── Manual transfers ────────────────────────────────────────────────

class ManualTransferInput(BaseModel):
    out_id: int
    in_id: int

def _serialize_manual(rows):
    return [{"out": r.out_player_id, "in": r.in_player_id} for r in rows]

@router.post("/manual-transfers/{manager_id}")
async def add_manual_transfer(
    manager_id: int,
    transfer: ManualTransferInput,
    db: Session = Depends(get_db),
):
    """Record a manual transfer that the FPL API can't see yet (pre-deadline)."""
    exists = db.query(ManualTransferModel).filter(
        ManualTransferModel.manager_id == manager_id,
        ManualTransferModel.out_player_id == transfer.out_id,
        ManualTransferModel.in_player_id == transfer.in_id,
    ).first()
    if exists:
        rows = db.query(ManualTransferModel).filter(ManualTransferModel.manager_id == manager_id).all()
        return {"status": "already_exists", "transfers": _serialize_manual(rows)}
    row = ManualTransferModel(manager_id=manager_id, out_player_id=transfer.out_id, in_player_id=transfer.in_id)
    db.add(row)
    db.commit()
    rows = db.query(ManualTransferModel).filter(ManualTransferModel.manager_id == manager_id).all()
    return {"status": "added", "transfers": _serialize_manual(rows)}

@router.delete("/manual-transfers/{manager_id}")
async def clear_manual_transfers(manager_id: int, db: Session = Depends(get_db)):
    """Clear all manual transfers for a manager."""
    db.query(ManualTransferModel).filter(ManualTransferModel.manager_id == manager_id).delete()
    db.commit()
    return {"status": "cleared"}

@router.delete("/manual-transfers/{manager_id}/{out_id}/{in_id}")
async def remove_manual_transfer(manager_id: int, out_id: int, in_id: int, db: Session = Depends(get_db)):
    """Remove a single manual transfer."""
    db.query(ManualTransferModel).filter(
        ManualTransferModel.manager_id == manager_id,
        ManualTransferModel.out_player_id == out_id,
        ManualTransferModel.in_player_id == in_id,
    ).delete()
    db.commit()
    rows = db.query(ManualTransferModel).filter(ManualTransferModel.manager_id == manager_id).all()
    return {"status": "removed", "transfers": _serialize_manual(rows)}

@router.get("/manual-transfers/{manager_id}")
async def get_manual_transfers_endpoint(manager_id: int, db: Session = Depends(get_db)):
    """Get all manual transfers for a manager."""
    rows = db.query(ManualTransferModel).filter(ManualTransferModel.manager_id == manager_id).all()
    return {"transfers": _serialize_manual(rows)}

@router.get("/player-search")
async def player_search(
    q: str = Query(..., min_length=2),
    db: Session = Depends(get_db),
):
    """Search players by name for the manual transfer UI."""
    players = db.query(Player).filter(
        Player.web_name.ilike(f"%{q}%")
    ).order_by(Player.total_points.desc()).limit(20).all()
    teams_map = {t.id: t.short_name for t in db.query(Team).all()}
    return [
        {
            "id": p.id,
            "web_name": p.web_name,
            "position": POS_NAMES.get(p.element_type, "?"),
            "element_type": p.element_type,
            "team": teams_map.get(p.team, "?"),
            "cost": p.now_cost,
            "total_points": p.total_points,
            "selected_by_percent": float(p.selected_by_percent or 0),
        }
        for p in players
    ]
