from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from app.services.fpl_client import get_bootstrap, sync_players
from app.db import get_db
from app.models import Player

router = APIRouter()

@router.get("/api/bootstrap")
async def bootstrap():
    return await get_bootstrap()

@router.post("/api/sync")
async def sync(db: Session = Depends(get_db)):
    return await sync_players(db)

@router.get("/api/players")
def get_players(db: Session = Depends(get_db)):
    return db.query(Player).all()