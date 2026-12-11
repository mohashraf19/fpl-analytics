import asyncio
import time
from datetime import datetime

import httpx
from sqlalchemy.orm import Session

from app.models import Team, Event, Player, Fixture, PlayerFixture

FPL_BASE = "https://fantasy.premierleague.com/api"

_eo_cache: dict = {}
_eo_cache_time: dict[str, float] = {}


async def get_bootstrap():
    async with httpx.AsyncClient() as client:
        r = await client.get(f"{FPL_BASE}/bootstrap-static/")
        r.raise_for_status()
        return r.json()


def _upsert_teams(db: Session, teams: list[dict]) -> int:
    for t in teams:
        existing = db.query(Team).filter(Team.id == t["id"]).first()
        vals = dict(
            code=t["code"],
            name=t["name"],
            short_name=t["short_name"],
            pulse_id=t["pulse_id"],
        )
        if existing:
            for k, v in vals.items():
                setattr(existing, k, v)
        else:
            db.add(Team(id=t["id"], **vals))
    return len(teams)


def _upsert_events(db: Session, events: list[dict]) -> int:
    for e in events:
        existing = db.query(Event).filter(Event.id == e["id"]).first()
        vals = dict(
            name=e["name"],
            deadline_time=datetime.fromisoformat(e["deadline_time"].replace("Z", "+00:00")),
            finished=e["finished"],
            data_checked=e["data_checked"],
            average_entry_score=e["average_entry_score"],
            highest_score=e["highest_score"],
            most_selected=e["most_selected"],
            most_captained=e["most_captained"],
        )
        if existing:
            for k, v in vals.items():
                setattr(existing, k, v)
        else:
            db.add(Event(id=e["id"], **vals))
    return len(events)


def _upsert_players(db: Session, players: list[dict]) -> int:
    for p in players:
        existing = db.query(Player).filter(Player.id == p["id"]).first()
        vals = dict(
            code=p["code"],
            first_name=p["first_name"],
            second_name=p["second_name"],
            web_name=p["web_name"],
            team=p["team"],
            element_type=p["element_type"],
            now_cost=p["now_cost"],
            status=p["status"],
            chance_of_playing_next_round=p.get("chance_of_playing_next_round"),
            chance_of_playing_this_round=p.get("chance_of_playing_this_round"),
            news=p.get("news"),
            selected_by_percent=float(p["selected_by_percent"]) if p.get("selected_by_percent") else None,
            total_points=p["total_points"],
            minutes=p["minutes"],
            starts=p["starts"],
            expected_goals=float(p["expected_goals"]) if p.get("expected_goals") else None,
            expected_assists=float(p["expected_assists"]) if p.get("expected_assists") else None,
            expected_goal_involvements=float(p["expected_goal_involvements"]) if p.get("expected_goal_involvements") else None,
            expected_goals_conceded=float(p["expected_goals_conceded"]) if p.get("expected_goals_conceded") else None,
            goals_scored=p["goals_scored"],
            assists=p["assists"],
            clean_sheets=p["clean_sheets"],
            goals_conceded=p["goals_conceded"],
            own_goals=p["own_goals"],
            penalties_saved=p["penalties_saved"],
            penalties_missed=p["penalties_missed"],
            yellow_cards=p["yellow_cards"],
            red_cards=p["red_cards"],
            saves=p["saves"],
            bonus=p["bonus"],
            bps=p["bps"],
            penalties_order=p.get("penalties_order"),
            direct_freekicks_order=p.get("direct_freekicks_order"),
            corners_and_indirect_freekicks_order=p.get("corners_and_indirect_freekicks_order"),
        )
        if existing:
            for k, v in vals.items():
                setattr(existing, k, v)
        else:
            db.add(Player(id=p["id"], **vals))
    return len(players)


async def get_fixtures():
    async with httpx.AsyncClient() as client:
        r = await client.get(f"{FPL_BASE}/fixtures/")
        r.raise_for_status()
        return r.json()


async def get_element_summary(player_id: int, client: httpx.AsyncClient):
    r = await client.get(f"{FPL_BASE}/element-summary/{player_id}/")
    r.raise_for_status()
    return r.json()


def _upsert_fixtures(db: Session, fixtures: list[dict]) -> int:
    for f in fixtures:
        existing = db.query(Fixture).filter(Fixture.id == f["id"]).first()
        kt = f.get("kickoff_time")
        vals = dict(
            event=f.get("event"),
            team_h=f["team_h"],
            team_a=f["team_a"],
            team_h_score=f.get("team_h_score"),
            team_a_score=f.get("team_a_score"),
            kickoff_time=datetime.fromisoformat(kt.replace("Z", "+00:00")) if kt else None,
            finished=f["finished"],
            finished_provisional=f["finished_provisional"],
        )
        if existing:
            for k, v in vals.items():
                setattr(existing, k, v)
        else:
            db.add(Fixture(id=f["id"], **vals))
    return len(fixtures)


def _upsert_player_fixture(db: Session, player_id: int, history: list[dict]) -> int:
    count = 0
    for h in history:
        fixture_id = h["fixture"]
        existing = db.query(PlayerFixture).filter(
            PlayerFixture.player_id == player_id,
            PlayerFixture.fixture_id == fixture_id,
        ).first()
        vals = dict(
            event=h.get("round"),
            was_home=h["was_home"],
            minutes=h["minutes"],
            goals_scored=h["goals_scored"],
            assists=h["assists"],
            clean_sheets=h["clean_sheets"],
            goals_conceded=h["goals_conceded"],
            own_goals=h["own_goals"],
            penalties_saved=h["penalties_saved"],
            penalties_missed=h["penalties_missed"],
            yellow_cards=h["yellow_cards"],
            red_cards=h["red_cards"],
            saves=h["saves"],
            bonus=h["bonus"],
            bps=h["bps"],
            total_points=h["total_points"],
            expected_goals=float(h["expected_goals"]) if h.get("expected_goals") else None,
            expected_assists=float(h["expected_assists"]) if h.get("expected_assists") else None,
            expected_goal_involvements=float(h["expected_goal_involvements"]) if h.get("expected_goal_involvements") else None,
            expected_goals_conceded=float(h["expected_goals_conceded"]) if h.get("expected_goals_conceded") else None,
            influence=float(h["influence"]) if h.get("influence") else None,
            creativity=float(h["creativity"]) if h.get("creativity") else None,
            threat=float(h["threat"]) if h.get("threat") else None,
            ict_index=float(h["ict_index"]) if h.get("ict_index") else None,
            starts=h.get("starts", 0),
            defensive_contribution=h.get("defensive_contribution", 0),
            selected=h.get("selected"),
            transfers_in=h.get("transfers_in", 0),
            transfers_out=h.get("transfers_out", 0),
        )
        if existing:
            for k, v in vals.items():
                setattr(existing, k, v)
        else:
            db.add(PlayerFixture(player_id=player_id, fixture_id=fixture_id, **vals))
        count += 1
    return count


async def get_live_gw_data(event: int):
    async with httpx.AsyncClient() as client:
        r = await client.get(f"{FPL_BASE}/event/{event}/live/")
        r.raise_for_status()
        return r.json()


async def get_manager_picks(manager_id: int, event: int):
    async with httpx.AsyncClient() as client:
        r = await client.get(f"{FPL_BASE}/entry/{manager_id}/event/{event}/picks/")
        r.raise_for_status()
        return r.json()


async def get_manager_info(manager_id: int):
    async with httpx.AsyncClient() as client:
        r = await client.get(f"{FPL_BASE}/entry/{manager_id}/")
        r.raise_for_status()
        return r.json()


async def get_manager_history(manager_id: int):
    async with httpx.AsyncClient() as client:
        r = await client.get(f"{FPL_BASE}/entry/{manager_id}/history/")
        r.raise_for_status()
        return r.json()


async def get_manager_transfers(manager_id: int):
    async with httpx.AsyncClient() as client:
        r = await client.get(f"{FPL_BASE}/entry/{manager_id}/transfers/")
        r.raise_for_status()
        return r.json()


async def get_livefpl_eo(event: int) -> dict:
    """Fetch effective ownership from LiveFPL for a given GW.
    Returns {player_id: eo_percentage}. Cached for 5 minutes."""
    global _eo_cache, _eo_cache_time

    cache_key = f"eo_{event}"
    if cache_key in _eo_cache and time.time() - _eo_cache_time.get(cache_key, 0) < 300:
        return _eo_cache[cache_key]

    try:
        async with httpx.AsyncClient(timeout=10) as client:
            r = await client.get(f"https://www.livefpl.net/api/eo/{event}")
            r.raise_for_status()
            data = r.json()

        eo_map: dict[int, float] = {}
        if isinstance(data, list):
            for item in data:
                pid = item.get("id") or item.get("element")
                eo = item.get("eo") or item.get("effective_ownership")
                if pid and eo is not None:
                    eo_map[int(pid)] = float(eo)
        elif isinstance(data, dict):
            for k, v in data.items():
                try:
                    eo_map[int(k)] = float(v) if isinstance(v, (int, float)) else float(v.get("eo", 0))
                except (ValueError, AttributeError):
                    pass

        _eo_cache[cache_key] = eo_map
        _eo_cache_time[cache_key] = time.time()
        return eo_map
    except Exception:
        return _eo_cache.get(cache_key, {})


async def sync_all(db: Session):
    data = await get_bootstrap()
    teams = _upsert_teams(db, data["teams"])
    events = _upsert_events(db, data["events"])
    players = _upsert_players(db, data["elements"])
    db.commit()
    return {"teams": teams, "events": events, "players": players}


async def sync_fixtures(db: Session):
    fixtures_data = await get_fixtures()
    count = _upsert_fixtures(db, fixtures_data)
    db.commit()
    return {"fixtures": count}


async def sync_player_histories(db: Session, player_ids: list[int] | None = None):
    if player_ids is None:
        rows = db.query(Player.id).all()
        player_ids = [r[0] for r in rows]

    total = 0
    async with httpx.AsyncClient() as client:
        for i, pid in enumerate(player_ids):
            data = await get_element_summary(pid, client)
            count = _upsert_player_fixture(db, pid, data["history"])
            total += count
            if (i + 1) % 50 == 0:
                db.commit()
                await asyncio.sleep(0.5)

    db.commit()
    return {"players_synced": len(player_ids), "fixture_rows": total}
