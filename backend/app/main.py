from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.routers import bootstrap
from app.routers.analytics import router as analytics_router
from app.db import Base, engine

Base.metadata.create_all(bind=engine)

app = FastAPI(title="FPL Analytics")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:5174", "http://localhost:8080"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(bootstrap.router)
app.include_router(analytics_router)

@app.get("/")
def root():
    return {"status": "alive"}