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
    async with httpx.AsyncClient(timeout=20.0) as client:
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
    async with httpx.AsyncClient(timeout=20.0) as client:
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
    async with httpx.AsyncClient(timeout=20.0) as client:
        r = await client.get(f"{FPL_BASE}/event/{event}/live/")
        r.raise_for_status()
        return r.json()


async def get_manager_picks(manager_id: int, event: int):
    async with httpx.AsyncClient(timeout=20.0) as client:
        r = await client.get(f"{FPL_BASE}/entry/{manager_id}/event/{event}/picks/")
        r.raise_for_status()
        return r.json()


async def get_manager_info(manager_id: int):
    async with httpx.AsyncClient(timeout=20.0) as client:
        r = await client.get(f"{FPL_BASE}/entry/{manager_id}/")
        r.raise_for_status()
        return r.json()


async def get_manager_history(manager_id: int):
    async with httpx.AsyncClient(timeout=20.0) as client:
        r = await client.get(f"{FPL_BASE}/entry/{manager_id}/history/")
        r.raise_for_status()
        return r.json()


async def get_manager_transfers(manager_id: int):
    async with httpx.AsyncClient(timeout=20.0) as client:
        r = await client.get(f"{FPL_BASE}/entry/{manager_id}/transfers/")
        r.raise_for_status()
        return r.json()


EO_LEAGUE_ID = 314  # FPL "Overall" classic league — every entry, ranked
_EO_PAGE_SIZE = 50
_EO_TTL = 300  # short TTL = "refresh live" through a GW


async def _get_league_page(client: httpx.AsyncClient, page: int, league_id: int = EO_LEAGUE_ID):
    r = await client.get(
        f"{FPL_BASE}/leagues-classic/{league_id}/standings/",
        params={"page_standings": page},
    )
    r.raise_for_status()
    return r.json()


async def sample_manager_ids(
    client: httpx.AsyncClient, k: int = 100, around_rank: int | None = None
) -> list[int]:
    """Return up to k distinct manager entry ids from the overall league.

    around_rank=None -> 'elite' bracket: the top k managers (pages from 1).
    around_rank=R    -> 'your bracket': managers near rank R. rank ~= page*50,
                        so centre on page R/50 and fan out. Verified: page 2000
                        lands at rank ~99,555."""
    ids: list[int] = []
    if around_rank:
        centre = max(1, round(around_rank / _EO_PAGE_SIZE))
        span = max(1, (k // _EO_PAGE_SIZE) // 2 + 1)
        pages = list(range(max(1, centre - span), centre + span + 1))
    else:
        pages = list(range(1, k // _EO_PAGE_SIZE + 2))

    for pg in pages:
        try:
            data = await _get_league_page(client, pg)
        except Exception:
            break
        standings = data.get("standings", {})
        for row in standings.get("results", []):
            ids.append(row["entry"])
        if len(ids) >= k or not standings.get("has_next", False):
            break
    return ids[:k]


async def sample_manager_teams(
    event: int, k: int = 100, around_rank: int | None = None
) -> tuple[dict[int, list[dict]], int]:
    """Sample k actual manager teams from a rank bracket and return their raw picks.

    Returns ({manager_id: picks}, n_loaded). picks is the FPL
    `entry/{id}/event/{event}/picks/` list of {"element", "multiplier", ...}.
    EO (compute_effective_ownership) is one aggregate of this; the Monte Carlo rank
    engine needs the per-manager teams themselves (to score each of the K individually
    and read off your rank among them), so the raw picks are what we cache.

    Short-TTL cached so repeated requests within a GW reuse one sample ('refresh live'
    without paying k HTTP calls per click). n_loaded == 0 means sampling failed —
    callers must treat that as an error, not as an empty field."""
    global _eo_cache, _eo_cache_time
    bucket = "elite" if around_rank is None else f"r{int(around_rank) // 10000}"
    cache_key = f"teams_{event}_{bucket}_k{k}"
    if cache_key in _eo_cache and time.time() - _eo_cache_time.get(cache_key, 0) < _EO_TTL:
        return _eo_cache[cache_key]

    picks_by_mgr: dict[int, list[dict]] = {}
    try:
        async with httpx.AsyncClient(timeout=15) as client:
            mgr_ids = await sample_manager_ids(client, k=k, around_rank=around_rank)
            for i, mid in enumerate(mgr_ids):
                try:
                    r = await client.get(f"{FPL_BASE}/entry/{mid}/event/{event}/picks/")
                    r.raise_for_status()
                    picks_by_mgr[mid] = r.json().get("picks", [])
                except Exception:
                    continue  # a manager may not have picks for this GW yet
                if (i + 1) % 20 == 0:
                    await asyncio.sleep(0.3)
    except Exception:
        return _eo_cache.get(cache_key, ({}, 0))

    result = (picks_by_mgr, len(picks_by_mgr))
    if result[1] > 0:
        _eo_cache[cache_key] = result
        _eo_cache_time[cache_key] = time.time()
    return result


async def compute_effective_ownership(
    event: int, k: int = 100, around_rank: int | None = None
) -> tuple[dict[int, float], int]:
    """Compute real bracket EO by sampling k actual manager teams and averaging
    multipliers (0/1/2/3). Replaces the dead LiveFPL endpoint. EO is a by-product of
    sample_manager_teams (which does the fetching + caching) — they share one sample.

    Returns (eo, n_loaded): eo is {player_id: eo_percent}; n_loaded is how many
    managers' picks actually loaded. n_loaded == 0 means sampling failed — callers
    must treat an empty result as an error, not as zero ownership for everyone."""
    from analysis.effective_ownership import aggregate_eo

    picks_by_mgr, n = await sample_manager_teams(event, k=k, around_rank=around_rank)
    return aggregate_eo(picks_by_mgr), n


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
    async with httpx.AsyncClient(timeout=20.0) as client:
        for i, pid in enumerate(player_ids):
            data = await get_element_summary(pid, client)
            count = _upsert_player_fixture(db, pid, data["history"])
            total += count
            if (i + 1) % 50 == 0:
                db.commit()
                await asyncio.sleep(0.5)

    db.commit()
    return {"players_synced": len(player_ids), "fixture_rows": total}
