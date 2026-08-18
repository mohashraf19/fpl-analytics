from fastapi import FastAPI
from app.routers import bootstrap
from app.db import Base, engine

Base.metadata.create_all(bind=engine)

app = FastAPI()
app.include_router(bootstrap.router)

@app.get("/")
def root():
    return {"status": "alive"}