"""API endpoints for analysis outputs — xP, signals, optimiser, FDR."""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.db import get_db
from app.models import Player, Team, Fixture, PlayerFixture, Event
from app.services.fpl_client import get_manager_picks, get_manager_info, get_live_gw_data, get_livefpl_eo
from analysis.component_models import (
    build_feature_rows, build_next_gw_features, _blend_xp,
    train_live_models, predict_xp_with_models,
)
from analysis.scoring_rules import compute_expected_points
from analysis.derived_signals import compute_form_vs_luck, compute_risers, compute_team_momentum
from analysis.optimiser import optimise_squad
from analysis.fixture_difficulty import compute_fdr, get_team_rankings
from analysis.captaincy import predict_haul_for_next_gw, _captain_value

router = APIRouter(prefix="/api/analytics")

POS_NAMES = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}
HIT_COST = 4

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


def _get_live_models(db: Session) -> dict:
    """Train models once per GW, cache in-process."""
    global _cached_models, _cached_models_gw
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

    _cached_models = train_live_models(db)
    _cached_models_gw = current_gw
    return _cached_models


def _compute_all_xp(db: Session) -> tuple[list[dict], dict[int, float], dict[int, dict]]:
    """Build next-GW feature rows, score with trained models.
    Returns (rows, {player_id: xp}, {player_id: breakdown})."""
    models = _get_live_models(db)
    next_rows = build_next_gw_features(db)

    if next_rows and models:
        player_xps, breakdowns = predict_xp_with_models(models, next_rows)
        return next_rows, player_xps, breakdowns

    # Fallback: use last completed GW
    rows = build_feature_rows(db)
    if not rows:
        return [], {}, {}
    max_gw = max(r["event"] for r in rows)
    latest = [r for r in rows if r["event"] == max_gw]
    if models:
        player_xps, breakdowns = predict_xp_with_models(models, latest)
        return latest, player_xps, breakdowns

    return latest, {}, {}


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

    # Build per-player breakdown + opponent info (first fixture for display)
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
def get_optimal_squad(db: Session = Depends(get_db)):
    _, player_xps, _ = _compute_all_xp(db)
    if not player_xps:
        return {"status": "No data", "squad": []}
    return optimise_squad(player_xps, db)


@router.get("/captaincy")
def get_captaincy_picks(
    db: Session = Depends(get_db),
    top_n: int = Query(20, ge=1, le=100),
):
    """Captain picks ranked by captain value = 2*xP + haul_bonus * P(haul)."""
    next_rows, player_xps, _ = _compute_all_xp(db)
    if not next_rows:
        return []

    historical = build_feature_rows(db)
    if not historical:
        return []

    haul_preds = predict_haul_for_next_gw(next_rows, historical, db)
    haul_map = {}
    for hp in haul_preds:
        pid = hp["player_id"]
        haul_map[pid] = max(haul_map.get(pid, 0), hp["p_haul"])

    players = {p.id: p for p in db.query(Player).all()}
    teams = {t.id: t.short_name for t in db.query(Team).all()}

    results = []
    for pid, xp in player_xps.items():
        p = players.get(pid)
        if not p:
            continue
        p_haul = haul_map.get(pid, 0.0)
        ownership = float(p.selected_by_percent or 0)
        captain_xp = 2 * xp

        # Get opponent info and goal threat from next_rows
        player_rows = [r for r in next_rows if r["player_id"] == pid]
        goal_threat = max((r.get("xg_per90", 0) + r.get("goals_per90", 0) for r in player_rows), default=0.0)
        captain_value = _captain_value(xp, p_haul, ownership,
                                       element_type=p.element_type, goal_threat=goal_threat)
        opp = player_rows[0].get("opponent", "") if player_rows else ""
        is_home = player_rows[0].get("is_home", 0) > 0.5 if player_rows else False

        diff_val = xp * (1 - ownership / 100)
        captain_diff = captain_xp * (1 - ownership / 100)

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
        })

    results.sort(key=lambda r: r["captain_value"], reverse=True)
    return results[:top_n]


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
    """Fetch a manager's current team from FPL API, enrich with our xP data."""
    max_gw = (
        db.query(Event.id)
        .filter(Event.finished == True, Event.data_checked == True)
        .order_by(Event.id.desc())
        .first()
    )
    if not max_gw:
        return {"error": "No finished gameweeks"}
    current_gw = max_gw[0]

    try:
        info = await get_manager_info(manager_id)
        picks_data = await get_manager_picks(manager_id, current_gw)
    except Exception as e:
        return {"error": f"Could not fetch team: {e}"}

    picks = picks_data["picks"]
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

    return {
        "manager_name": f"{info.get('player_first_name', '')} {info.get('player_last_name', '')}".strip(),
        "team_name": info.get("name", ""),
        "overall_rank": info.get("summary_overall_rank"),
        "overall_points": info.get("summary_overall_points"),
        "gameweek": current_gw,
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
        eo_data = await get_livefpl_eo(current_gw)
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
    }


@router.get("/pick-team/{manager_id}")
async def get_pick_team(
    manager_id: int,
    db: Session = Depends(get_db),
    free_transfers: int = Query(1, ge=0, le=5),
):
    """Optimal starting XI from your squad, bench order, captain pick, and top transfer suggestions."""
    max_gw = (
        db.query(Event.id)
        .filter(Event.finished == True, Event.data_checked == True)
        .order_by(Event.id.desc())
        .first()
    )
    if not max_gw:
        return {"error": "No finished gameweeks"}
    current_gw = max_gw[0]

    try:
        info = await get_manager_info(manager_id)
        picks_data = await get_manager_picks(manager_id, current_gw)
    except Exception as e:
        return {"error": f"Could not fetch team: {e}"}

    picks = picks_data["picks"]
    players_db = {p.id: p for p in db.query(Player).all()}
    teams_map = {t.id: t.short_name for t in db.query(Team).all()}
    bank = info.get("last_deadline_bank", 0)

    _, player_xps, _ = _compute_all_xp(db)
    if not player_xps:
        return {"error": "No xP data available"}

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
            "current_starting": pick["position"] <= 11,
            "opponent": fix.get("opponent", ""),
            "is_home": fix.get("is_home", False),
            "signal": (signals.get(pid) or {}).get("signal"),
            "signal_detail": (signals.get(pid) or {}).get("detail"),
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

    # Top 3 transfer suggestions
    squad_ids = {s["player_id"] for s in squad}
    team_counts: dict[int, int] = {}
    for s in squad:
        p = players_db.get(s["player_id"])
        if p:
            team_counts[p.team] = team_counts.get(p.team, 0) + 1

    transfer_suggestions = []
    for s in sorted(squad, key=lambda s: s["xp"]):
        out_p = players_db.get(s["player_id"])
        if not out_p:
            continue
        budget = out_p.now_cost + bank
        candidates = [
            p for p in players_db.values()
            if p.id not in squad_ids
            and p.element_type == out_p.element_type
            and p.now_cost <= budget
            and p.status not in ("u", "s")
            and (p.team == out_p.team or team_counts.get(p.team, 0) < 3)
        ]
        for c in candidates:
            in_xp = player_xps.get(c.id, 0)
            uplift = in_xp - s["xp"]
            if uplift > 0.5:
                transfer_suggestions.append({
                    "out_name": out_p.web_name,
                    "out_xp": s["xp"],
                    "in_name": c.web_name,
                    "in_team": teams_map.get(c.team, "?"),
                    "in_xp": round(in_xp, 2),
                    "in_cost": c.now_cost,
                    "xp_uplift": round(uplift, 2),
                    "net_uplift": round(uplift - (0 if free_transfers > 0 else HIT_COST), 2),
                })
    transfer_suggestions.sort(key=lambda t: t["xp_uplift"], reverse=True)

    squad.sort(key=lambda s: (not s["recommended_starting"], s["bench_order"], s["element_type"], -s["xp"]))

    return {
        "manager_name": f"{info.get('player_first_name', '')} {info.get('player_last_name', '')}".strip(),
        "team_name": info.get("name", ""),
        "gameweek": current_gw + 1,
        "bank": bank,
        "free_transfers": free_transfers,
        "starting_xp": round(best_xp, 2),
        "captain": captain_pick["web_name"] if captain_pick else "",
        "vice_captain": vice_pick["web_name"] if vice_pick else "",
        "squad": squad,
        "changes": changes,
        "transfers": transfer_suggestions[:5],
    }


@router.get("/transfers/{manager_id}")
async def get_transfer_suggestions(
    manager_id: int,
    db: Session = Depends(get_db),
    free_transfers: int = Query(1, ge=0, le=5, description="Free transfers available"),
    top_n: int = Query(10, ge=1, le=50, description="Max suggestions to return"),
):
    """Suggest single transfers ranked by xP uplift minus hit cost."""
    max_gw = (
        db.query(Event.id)
        .filter(Event.finished == True, Event.data_checked == True)
        .order_by(Event.id.desc())
        .first()
    )
    if not max_gw:
        return {"error": "No finished gameweeks"}
    current_gw = max_gw[0]

    try:
        info = await get_manager_info(manager_id)
        picks_data = await get_manager_picks(manager_id, current_gw)
    except Exception as e:
        return {"error": f"Could not fetch team: {e}"}

    picks = picks_data["picks"]
    squad_ids = {pick["element"] for pick in picks}
    players_db = {p.id: p for p in db.query(Player).all()}
    teams_map = {t.id: t.short_name for t in db.query(Team).all()}
    bank = info.get("last_deadline_bank", 0)

    _, player_xps, _ = _compute_all_xp(db)
    if not player_xps:
        return {"error": "No xP data available"}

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

        candidates = by_position.get(out_player.element_type, [])
        for candidate in candidates:
            if candidate.now_cost > budget:
                continue
            # Check 3-per-team rule
            cand_team_count = team_counts.get(candidate.team, 0)
            if candidate.team == out_player.team:
                pass  # swapping within same team, count stays same
            elif cand_team_count >= 3:
                continue

            in_xp = player_xps.get(candidate.id, 0)
            xp_uplift = in_xp - out_xp

            suggestions.append({
                "out_player_id": out_player.id,
                "out_name": out_player.web_name,
                "out_team": teams_map.get(out_player.team, "?"),
                "out_position": POS_NAMES.get(out_player.element_type, "?"),
                "out_cost": out_player.now_cost,
                "out_xp": round(out_xp, 2),
                "in_player_id": candidate.id,
                "in_name": candidate.web_name,
                "in_team": teams_map.get(candidate.team, "?"),
                "in_cost": candidate.now_cost,
                "in_xp": round(in_xp, 2),
                "xp_uplift": round(xp_uplift, 2),
                "cost_change": candidate.now_cost - sell_price,
            })

    # Sort by xp_uplift descending, apply hit cost for display
    suggestions.sort(key=lambda s: s["xp_uplift"], reverse=True)
    suggestions = suggestions[:top_n]

    # Single transfer: free if any free transfers available, otherwise -4 hit
    hit = 0 if free_transfers > 0 else HIT_COST
    for s in suggestions:
        s["hit_cost"] = hit
        s["net_uplift"] = round(s["xp_uplift"] - hit, 2)

    return {
        "manager_id": manager_id,
        "gameweek": current_gw + 1,
        "bank": bank,
        "free_transfers": free_transfers,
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
    max_gw = (
        db.query(Event.id)
        .filter(Event.finished == True, Event.data_checked == True)
        .order_by(Event.id.desc())
        .first()
    )
    if not max_gw:
        return {"error": "No finished gameweeks"}
    current_gw = max_gw[0]

    try:
        info = await get_manager_info(manager_id)
        picks_data = await get_manager_picks(manager_id, current_gw)
    except Exception as e:
        return {"error": f"Could not fetch team: {e}"}

    picks = picks_data["picks"]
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

    hit = 0 if free_transfers > 0 else HIT_COST
    for s in suggestions:
        s["hit_cost"] = hit
        s["net_uplift"] = round(s["horizon_uplift"] - hit, 2)

    return {
        "manager_id": manager_id,
        "gameweek": current_gw,
        "horizon": horizon,
        "bank": bank,
        "free_transfers": free_transfers,
        "suggestions": suggestions,
    }
