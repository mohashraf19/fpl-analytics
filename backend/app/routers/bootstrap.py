from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.db import get_db
from app.models import Team, Event, Player, Fixture, PlayerFixture
from app.schemas import (
    TeamResponse,
    EventResponse,
    PlayerResponse,
    FixtureResponse,
    PlayerFixtureResponse,
    SyncResponse,
    FixtureSyncResponse,
    HistorySyncResponse,
)
from app.services.fpl_client import get_bootstrap, sync_all, sync_fixtures, sync_player_histories
from app.services.non_pl_fixtures import sync_non_pl_fixtures

router = APIRouter()


@router.get("/api/bootstrap")
async def bootstrap():
    return await get_bootstrap()


@router.post("/api/sync", response_model=SyncResponse)
async def sync(db: Session = Depends(get_db)):
    return await sync_all(db)


@router.post("/api/sync/fixtures", response_model=FixtureSyncResponse)
async def sync_fixtures_endpoint(db: Session = Depends(get_db)):
    result = await sync_fixtures(db)
    _invalidate_feature_cache()
    return result


@router.post("/api/sync/player-histories", response_model=HistorySyncResponse)
async def sync_histories(db: Session = Depends(get_db)):
    result = await sync_player_histories(db)
    _invalidate_model_cache()
    return result


def _invalidate_feature_cache():
    """Clear only the caches derived from fixture/team-strength state, keeping the
    trained component models. A fixtures sync changes team ratings (get_match_xg
    filters Fixture.finished) and therefore next-GW features/xP/horizon, but NOT
    training data (models train off player_fixture). Dropping the model pickles here
    would force a needless ~3-min retrain on every fixtures sync."""
    import app.routers.analytics as analytics
    analytics._cached_horizon = {}
    analytics._cached_horizon_gw = None
    analytics._cached_feature_rows = None
    analytics._cached_feature_rows_gw = None
    analytics._cached_all_xp = None
    analytics._cached_all_xp_gw = None
    analytics._cached_pmf_data = None
    analytics._cached_pmf_data_gw = None


def _invalidate_model_cache():
    """Clear cached models so next analytics request retrains on fresh data.
    Also removes on-disk model pickles — a re-sync changes training data."""
    import app.routers.analytics as analytics
    import glob, os
    analytics._cached_models = None
    analytics._cached_models_gw = None
    _invalidate_feature_cache()
    try:
        for f in glob.glob(os.path.join(analytics._MODELS_DIR, "*.pkl")):
            os.remove(f)
    except Exception:
        pass


@router.post("/api/sync/non-pl-fixtures")
async def sync_non_pl(db: Session = Depends(get_db)):
    """Sync European + cup fixtures from football-data.org (needs FOOTBALL_DATA_API_KEY env var)."""
    return await sync_non_pl_fixtures(db)


@router.get("/api/teams", response_model=list[TeamResponse])
def get_teams(db: Session = Depends(get_db)):
    return db.query(Team).all()


@router.get("/api/events", response_model=list[EventResponse])
def get_events(db: Session = Depends(get_db)):
    return db.query(Event).all()


@router.get("/api/players", response_model=list[PlayerResponse])
def get_players(db: Session = Depends(get_db)):
    return db.query(Player).all()


@router.get("/api/fixtures", response_model=list[FixtureResponse])
def get_fixtures(db: Session = Depends(get_db)):
    return db.query(Fixture).all()


@router.get("/api/player-fixtures/{player_id}", response_model=list[PlayerFixtureResponse])
def get_player_fixtures(player_id: int, db: Session = Depends(get_db)):
    return db.query(PlayerFixture).filter(PlayerFixture.player_id == player_id).all()
