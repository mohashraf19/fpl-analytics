import httpx

FPL_BASE = "https://fantasy.premierleague.com/api"

async def get_bootstrap():
    async with httpx.AsyncClient() as client:
        r = await client.get(f"{FPL_BASE}/bootstrap-static/")
        r.raise_for_status()
        return r.json()

from sqlalchemy.orm import Session
from app.models import Player

async def sync_players(db: Session):
    data = await get_bootstrap()
    players = data["elements"]

    for p in players:
        existing = db.query(Player).filter(Player.id == p["id"]).first()
        if existing:
            existing.web_name = p["web_name"]
            existing.team = p["team"]
            existing.element_type = p["element_type"]
            existing.now_cost = p["now_cost"]
            existing.total_points = p["total_points"]
            existing.form = float(p["form"])
        else:
            new_player = Player(
                id=p["id"],
                web_name=p["web_name"],
                team=p["team"],
                element_type=p["element_type"],
                now_cost=p["now_cost"],
                total_points=p["total_points"],
                form=float(p["form"]),
            )
            db.add(new_player)

    db.commit()
    return {"synced": len(players)}