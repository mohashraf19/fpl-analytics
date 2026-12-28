import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.routers import bootstrap
from app.routers.analytics import router as analytics_router
from app.routers.advisor import router as advisor_router
from app.db import Base, engine, SessionLocal
from app.models import Event
from app.services.fpl_client import sync_all, sync_player_histories

logger = logging.getLogger("fpl.autosync")

_last_synced_gw: int | None = None


async def _auto_sync_loop():
    """Check every 10 minutes if a new GW finished; if so, run full sync."""
    global _last_synced_gw
    await asyncio.sleep(10)  # let the app finish starting

    db = SessionLocal()
    try:
        latest = (
            db.query(Event.id)
            .filter(Event.finished == True, Event.data_checked == True)
            .order_by(Event.id.desc())
            .first()
        )
        _last_synced_gw = latest[0] if latest else 0
    finally:
        db.close()
    logger.info(f"Auto-sync initialized, last finished GW: {_last_synced_gw}")

    while True:
        await asyncio.sleep(600)  # 10 minutes
        try:
            db = SessionLocal()
            try:
                await sync_all(db)
                result = await sync_player_histories(db)
                latest = (
                    db.query(Event.id)
                    .filter(Event.finished == True, Event.data_checked == True)
                    .order_by(Event.id.desc())
                    .first()
                )
                new_gw = latest[0] if latest else 0
                if new_gw > _last_synced_gw:
                    bootstrap._invalidate_model_cache()
                    from app.routers.analytics import _get_live_models
                    _get_live_models(db)
                    logger.info(f"Auto-sync: GW{new_gw} finished, data synced and models retrained (histories: {result.get('players_synced')} players, {result.get('fixture_rows')} rows)")
                    _last_synced_gw = new_gw
            finally:
                db.close()
        except Exception as e:
            logger.warning(f"Auto-sync error: {e}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    task = asyncio.create_task(_auto_sync_loop())
    yield
    task.cancel()


Base.metadata.create_all(bind=engine)

app = FastAPI(title="FPL Analytics", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(bootstrap.router)
app.include_router(analytics_router)
app.include_router(advisor_router)

@app.get("/")
def root():
    return {"status": "alive", "last_synced_gw": _last_synced_gw}