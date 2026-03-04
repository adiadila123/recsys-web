from __future__ import annotations

import json
from enum import Enum
from time import perf_counter

from fastapi import APIRouter, HTTPException, Query, Request

from app.schemas import HealthResponse, RecommendationsResponse

router = APIRouter()


class ModelName(str, Enum):
    popularity = "popularity"
    itemknn = "itemknn"
    mf = "mf"


HEALTH_OK_EXAMPLE = {"status": "ok", "artifacts_loaded": True}

RECOMMENDATIONS_OK_EXAMPLE = {
    "user_id": "1",
    "model": "mf",
    "k": 10,
    "items": [
        {
            "item_id": "item_0420",
            "score": 0.913,
            "title": "Nova Premium Headphones",
            "category": "Electronics",
            "image_path": "data/images/item_0420.png",
            "reason": "Latent preference match",
        },
        {
            "item_id": "item_0088",
            "score": 0.887,
            "title": "Apex Smart Speaker",
            "category": "Electronics",
            "image_path": "data/images/item_0088.png",
            "reason": "Latent preference match",
        },
    ],
}


def enrich_items(request: Request, response: RecommendationsResponse) -> RecommendationsResponse:
    """Attach optional item metadata (including image_path) from loaded items metadata."""
    try:
        metadata = request.app.state.storage.loaded.item_metadata
    except Exception:
        return response

    for item in response.items:
        meta = metadata.get(item.item_id, {})
        if item.title is None:
            item.title = meta.get("title")
        if item.category is None:
            item.category = meta.get("category")
        if item.image_path is None:
            item.image_path = meta.get("image_path")
    return response


@router.get(
    "/health",
    response_model=HealthResponse,
    tags=["Health"],
    summary="Health Check",
    description="Returns service status and whether recommendation artifacts were loaded successfully.",
    responses={
        200: {
            "description": "Service health payload.",
            "content": {"application/json": {"example": HEALTH_OK_EXAMPLE}},
        }
    },
)
def health(request: Request) -> HealthResponse:
    recommender = request.app.state.recommender
    return HealthResponse(status="ok", artifacts_loaded=bool(recommender.is_ready))


@router.get(
    "/recommendations",
    response_model=RecommendationsResponse,
    tags=["Recommendations"],
    summary="Get Recommendations",
    description=(
        "Returns top-k recommendations for a user using the selected model. "
        "Unknown users automatically fall back to the popularity model."
    ),
    responses={
        200: {
            "description": "Recommendations returned successfully.",
            "content": {"application/json": {"example": RECOMMENDATIONS_OK_EXAMPLE}},
        },
        422: {
            "description": "Invalid request parameters.",
            "content": {
                "application/json": {
                    "examples": {
                        "invalid_user": {
                            "summary": "Blank user_id",
                            "value": {
                                "detail": {
                                    "error": "INVALID_USER_ID",
                                    "message": "Query parameter 'user_id' must be a non-empty string.",
                                }
                            },
                        }
                    }
                }
            },
        },
        503: {
            "description": "Artifacts not loaded at service startup.",
            "content": {
                "application/json": {
                    "example": {
                        "detail": {
                            "error": "ARTIFACTS_NOT_LOADED",
                            "message": "Recommendation artifacts are not loaded on the backend.",
                        }
                    }
                }
            },
        },
        500: {
            "description": "Recommendation computation failed.",
            "content": {
                "application/json": {
                    "example": {
                        "detail": {
                            "error": "RECOMMENDATION_FAILED",
                            "message": "Failed to compute recommendations.",
                            "cause": "internal error details",
                        }
                    }
                }
            },
        },
    },
)
def recommendations(
    request: Request,
    user_id: str = Query(
        ...,
        min_length=1,
        description="User identifier to generate recommendations for.",
        example="1",
    ),
    k: int = Query(
        10,
        ge=1,
        le=50,
        description="Number of recommendations to return.",
        example=10,
    ),
    model: ModelName = Query(
        ModelName.popularity,
        description="Recommendation model to use.",
        example="mf",
    ),
    exclude_seen: bool = Query(
        True,
        description="If true, filters out items already seen by the user.",
        example=True,
    ),
    explain: bool = Query(
        False,
        description="If true, adds a simple model-specific reason field per item.",
        example=True,
    ),
) -> RecommendationsResponse:
    started = perf_counter()
    user_id = user_id.strip()
    if not user_id:
        raise HTTPException(
            status_code=422,
            detail={
                "error": "INVALID_USER_ID",
                "message": "Query parameter 'user_id' must be a non-empty string.",
            },
        )

    recommender = request.app.state.recommender
    cache = request.app.state.cache

    if not recommender.is_ready:
        raise HTTPException(
            status_code=503,
            detail={
                "error": "ARTIFACTS_NOT_LOADED",
                "message": "Recommendation artifacts are not loaded on the backend.",
            },
        )

    cache_key = (model.value, user_id, int(k), bool(exclude_seen), bool(explain))
    cached = cache.get(cache_key)
    cache_hit = cached is not None

    if cached is not None:
        response = RecommendationsResponse.model_validate(cached)
        seen_count = int(cached.get("_seen_count", 0))
        served_model = response.model
        known_user = bool(cached.get("_known_user", False))
    else:
        try:
            result = recommender.recommend(
                user_id=user_id,
                model=model.value,
                k=int(k),
                exclude_seen=bool(exclude_seen),
                explain=bool(explain),
            )
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail={
                    "error": "RECOMMENDATION_FAILED",
                    "message": "Failed to compute recommendations.",
                    "cause": str(exc),
                },
            ) from exc
        response = RecommendationsResponse(
            user_id=user_id,
            model=result.model,
            k=int(k),
            items=result.items,
        )
        served_model = result.model
        seen_count = result.seen_count
        known_user = result.known_user
        cache.set(
            cache_key,
            {
                **response.model_dump(),
                "_seen_count": seen_count,
                "_known_user": known_user,
            },
        )

    latency_ms = (perf_counter() - started) * 1000.0
    response = enrich_items(request, response)
    log_line = {
        "event": "recommendations",
        "user_id": user_id,
        "requested_model": model.value,
        "served_model": served_model,
        "k": int(k),
        "exclude_seen": bool(exclude_seen),
        "explain": bool(explain),
        "latency_ms": round(latency_ms, 3),
        "counts": {
            "returned_items": len(response.items),
            "seen_items": seen_count,
            "cache_size": cache.size,
        },
        "flags": {
            "cache_hit": cache_hit,
            "known_user": known_user,
        },
    }
    print(json.dumps(log_line), flush=True)
    return response
