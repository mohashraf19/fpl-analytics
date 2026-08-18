import httpx

FPL_BASE = "https://fantasy.premierleague.com/api"

async def get_bootstrap():
    async with httpx.AsyncClient() as client:
        r = await client.get(f"{FPL_BASE}/bootstrap-static/")
        r.raise_for_status()
        return r.json()