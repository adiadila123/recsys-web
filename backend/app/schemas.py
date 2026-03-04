from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    artifacts_loaded: bool


class RecommendationItem(BaseModel):
    item_id: str
    score: float
    title: str | None = None
    category: str | None = None
    image_path: str | None = None
    reason: str | None = None


class RecommendationsResponse(BaseModel):
    user_id: str
    model: Literal["popularity", "itemknn", "mf"]
    k: int = Field(ge=1, le=50)
    items: list[RecommendationItem]
