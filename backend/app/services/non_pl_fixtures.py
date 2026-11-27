"""
Fetch non-PL fixtures (European + domestic cups) for fatigue calculation.

Source: football-data.org free tier (10 req/min, covers CL/EL/FA Cup/League Cup).
Requires a free API key — set FOOTBALL_DATA_API_KEY env var.

Only stores kickoff dates for PL teams. We don't need stats, just scheduling.

Usage:
    cd backend
    venv/Scripts/python -m app.services.non_pl_fixtures
"""

import os
import asyncio
from datetime import datetime

import httpx
from sqlalchemy.orm import Session

from app.models import Team, NonPLFixture

FOOTBALL_DATA_BASE = "https://api.football-data.org/v4"

# football-data.org competition codes
COMPETITIONS = {
    "CL": "Champions League",
    "EL": "Europa League",
    "EC": "Europa Conference League",
    "FAC": "FA Cup",
    "ELC": "League Cup",
}

# Map football-data.org team names to FPL team IDs (built on first sync)
_name_cache: dict[str, int] = {}


def _build_name_map(db: Session) -> dict[str, int]:
    """Map common team name variants to our team IDs."""
    teams = db.query(Team).all()
    name_map = {}
    for t in teams:
        name_map[t.name.lower()] = t.id
        name_map[t.short_name.lower()] = t.id
        # Common football-data.org name variants
        clean = t.name.lower().replace(" fc", "").replace(" afc", "").strip()
        name_map[clean] = t.id

    # Manual overrides for known mismatches
    overrides = {
        "wolverhampton wanderers": None,  # will match via "wolves"
        "wolves": None,
        "brighton & hove albion": None,
        "brighton": None,
        "tottenham hotspur": None,
        "spurs": None,
        "west ham united": None,
        "west ham": None,
        "manchester united": None,
        "man utd": None,
        "manchester city": None,
        "man city": None,
        "nottingham forest": None,
        "nott'm forest": None,
        "newcastle united": None,
        "newcastle": None,
        "leicester city": None,
        "leicester": None,
        "ipswich town": None,
        "ipswich": None,
        "crystal palace": None,
        "palace": None,
    }
    # Resolve overrides from existing teams
    for variant in overrides:
        for t in teams:
            if variant in t.name.lower() or variant == t.short_name.lower():
                name_map[variant] = t.id
                break

    return name_map


def _resolve_team_id(name: str, name_map: dict[str, int]) -> int | None:
    """Try to match a football-data.org team name to our team ID."""
    lower = name.lower().strip()
    if lower in name_map:
        return name_map[lower]
    # Try without FC/AFC suffix
    for suffix in [" fc", " afc"]:
        cleaned = lower.replace(suffix, "").strip()
        if cleaned in name_map:
            return name_map[cleaned]
    # Substring match as last resort
    for key, tid in name_map.items():
        if key in lower or lower in key:
            return tid
    return None


async def fetch_competition_matches(
    competition_code: str, season: int, api_key: str, client: httpx.AsyncClient
) -> list[dict]:
    """Fetch all matches for a competition + season from football-data.org."""
    headers = {"X-Auth-Token": api_key}
    url = f"{FOOTBALL_DATA_BASE}/competitions/{competition_code}/matches"
    params = {"season": season}

    try:
        r = await client.get(url, headers=headers, params=params, timeout=15.0)
        if r.status_code == 403:
            return []  # free tier doesn't cover this competition
        r.raise_for_status()
        data = r.json()
        return data.get("matches", [])
    except httpx.HTTPStatusError:
        return []


def _parse_matches(
    matches: list[dict], competition_name: str, name_map: dict[str, int]
) -> list[dict]:
    """Extract PL-team fixtures from football-data.org match data."""
    results = []
    for m in matches:
        utc_date = m.get("utcDate")
        if not utc_date:
            continue
        kickoff = datetime.fromisoformat(utc_date.replace("Z", "+00:00"))

        home_name = m.get("homeTeam", {}).get("name", "")
        away_name = m.get("awayTeam", {}).get("name", "")

        home_id = _resolve_team_id(home_name, name_map)
        away_id = _resolve_team_id(away_name, name_map)

        if home_id:
            results.append({
                "team_id": home_id,
                "competition": competition_name,
                "kickoff_time": kickoff,
                "opponent_name": away_name,
                "is_home": True,
            })
        if away_id:
            results.append({
                "team_id": away_id,
                "competition": competition_name,
                "kickoff_time": kickoff,
                "opponent_name": home_name,
                "is_home": False,
            })

    return results


def upsert_non_pl_fixtures(db: Session, fixtures: list[dict]) -> int:
    """Upsert non-PL fixtures. Dedup by (team_id, kickoff_time, competition)."""
    count = 0
    for f in fixtures:
        existing = (
            db.query(NonPLFixture)
            .filter(
                NonPLFixture.team_id == f["team_id"],
                NonPLFixture.kickoff_time == f["kickoff_time"],
                NonPLFixture.competition == f["competition"],
            )
            .first()
        )
        if existing:
            existing.opponent_name = f["opponent_name"]
            existing.is_home = f["is_home"]
        else:
            db.add(NonPLFixture(**f))
            count += 1
    db.commit()
    return count


async def sync_non_pl_fixtures(db: Session, season: int = 2026) -> dict:
    """Sync all non-PL fixtures for PL teams from football-data.org."""
    api_key = os.environ.get("FOOTBALL_DATA_API_KEY", "")
    if not api_key:
        return {"error": "Set FOOTBALL_DATA_API_KEY env var (free at football-data.org)"}

    name_map = _build_name_map(db)
    total = 0

    async with httpx.AsyncClient() as client:
        for code, comp_name in COMPETITIONS.items():
            matches = await fetch_competition_matches(code, season, api_key, client)
            parsed = _parse_matches(matches, comp_name, name_map)
            count = upsert_non_pl_fixtures(db, parsed)
            total += count
            await asyncio.sleep(6.5)  # stay under 10 req/min

    return {"fixtures_added": total, "competitions": list(COMPETITIONS.values())}


def seed_from_manual(db: Session, entries: list[dict]) -> int:
    """Seed non-PL fixtures manually when no API key is available.

    entries: list of {"team_short_name": str, "competition": str,
                      "kickoff_time": str (ISO), "opponent": str, "is_home": bool}
    """
    teams = {t.short_name.upper(): t.id for t in db.query(Team).all()}
    fixtures = []
    for e in entries:
        tid = teams.get(e["team_short_name"].upper())
        if not tid:
            continue
        fixtures.append({
            "team_id": tid,
            "competition": e["competition"],
            "kickoff_time": datetime.fromisoformat(e["kickoff_time"]),
            "opponent_name": e.get("opponent", ""),
            "is_home": e.get("is_home", True),
        })
    return upsert_non_pl_fixtures(db, fixtures)


if __name__ == "__main__":
    from app.db import engine
    db_session = Session(bind=engine)

    import asyncio
    result = asyncio.run(sync_non_pl_fixtures(db_session))
    print(result)
    db_session.close()
