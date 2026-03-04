from __future__ import annotations

from fastapi import FastAPI

from app.api import router
from app.cache import TTLCache
from app.recommender import RecommenderService
from app.storage import ArtifactStorage


def create_app() -> FastAPI:
    app = FastAPI(title="recsys-web backend")

    @app.on_event("startup")
    async def startup_event() -> None:
        storage = ArtifactStorage()
        storage.load()
        app.state.storage = storage
        app.state.recommender = RecommenderService(storage)
        app.state.cache = TTLCache(ttl_seconds=15 * 60)

    app.include_router(router)
    return app


app = create_app()
