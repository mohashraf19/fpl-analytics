from fastapi import FastAPI
from app.routers import bootstrap

app = FastAPI()
app.include_router(bootstrap.router)

@app.get("/")
def root():
    return {"status": "alive"}