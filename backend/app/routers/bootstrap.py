from fastapi import APIRouter
from app.services.fpl_client import get_bootstrap

router = APIRouter()

@router.get("/api/bootstrap")
async def bootstrap():
    return await get_bootstrap()