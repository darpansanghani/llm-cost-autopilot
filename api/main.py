from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from logging_db.database import initialize_db
from api.routes import completions, stats, config as config_routes


@asynccontextmanager
async def lifespan(app: FastAPI):
    initialize_db()
    yield


app = FastAPI(
    title="LLM Cost Autopilot",
    description="Intelligent LLM routing that minimizes cost while preserving quality.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(completions.router, prefix="/v1")
app.include_router(stats.router, prefix="/v1")
app.include_router(config_routes.router, prefix="/v1")


@app.get("/health")
def health_check():
    return {"status": "ok"}
