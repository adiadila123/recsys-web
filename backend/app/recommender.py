from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.schemas import RecommendationItem
from app.storage import ArtifactStorage, LoadedArtifacts


@dataclass
class RecommendationResult:
    model: str
    items: list[RecommendationItem]
    known_user: bool
    seen_count: int


def _top_k_indices(scores: np.ndarray, k: int) -> np.ndarray:
    if k <= 0 or scores.size == 0:
        return np.array([], dtype=np.int64)
    k = min(k, scores.size)
    idx = np.argpartition(-scores, kth=k - 1)[:k]
    order = np.argsort(-scores[idx])
    return idx[order].astype(np.int64)


class RecommenderService:
    """Serve recommendations from precomputed artifacts."""

    REASON_BY_MODEL = {
        "popularity": "Top trending item",
        "itemknn": "Similar to items you've interacted with",
        "mf": "Latent preference match",
    }

    def __init__(self, storage: ArtifactStorage) -> None:
        self.storage = storage

    @property
    def is_ready(self) -> bool:
        return self.storage.is_loaded

    def recommend(
        self,
        user_id: str,
        model: str,
        k: int,
        exclude_seen: bool,
        explain: bool = False,
    ) -> RecommendationResult:
        data = self.storage.loaded
        known_user = user_id in data.user2idx
        served_model = model

        seen_items = data.user_seen_items.get(user_id, set())
        if not known_user:
            served_model = "popularity"

        if served_model == "popularity":
            item_indices, scores = self._recommend_popularity(data, k, seen_items, exclude_seen)
        elif served_model == "itemknn":
            item_indices, scores = self._recommend_itemknn(data, user_id, k, seen_items, exclude_seen)
        else:
            item_indices, scores = self._recommend_mf(data, user_id, k, seen_items, exclude_seen)

        reason = self.REASON_BY_MODEL.get(served_model) if explain else None
        items = self._to_response_items(data, item_indices, scores, reason=reason)
        return RecommendationResult(
            model=served_model,
            items=items,
            known_user=known_user,
            seen_count=len(seen_items),
        )

    def _recommend_popularity(
        self,
        data: LoadedArtifacts,
        k: int,
        seen_items: set[str],
        exclude_seen: bool,
    ) -> tuple[np.ndarray, np.ndarray]:
        rec_idx: list[int] = []
        rec_scores: list[float] = []
        for item_idx in data.popularity_rank_idx:
            item_id = data.idx2item[int(item_idx)]
            if exclude_seen and item_id in seen_items:
                continue
            rec_idx.append(int(item_idx))
            rec_scores.append(float(data.popularity_scores[int(item_idx)]))
            if len(rec_idx) >= k:
                break
        return np.asarray(rec_idx, dtype=np.int64), np.asarray(rec_scores, dtype=np.float32)

    def _recommend_itemknn(
        self,
        data: LoadedArtifacts,
        user_id: str,
        k: int,
        seen_items: set[str],
        exclude_seen: bool,
    ) -> tuple[np.ndarray, np.ndarray]:
        seen_indices = [data.item2idx[item_id] for item_id in seen_items if item_id in data.item2idx]
        if not seen_indices:
            return self._recommend_popularity(data, k, seen_items, exclude_seen)

        n_items = len(data.idx2item)
        scores = np.zeros(n_items, dtype=np.float32)
        for item_idx in seen_indices:
            neigh = data.neighbors[item_idx]
            neigh_idx = neigh[:, 0].astype(np.int64, copy=False)
            neigh_sim = neigh[:, 1].astype(np.float32, copy=False)
            valid = (neigh_idx >= 0) & (neigh_idx < n_items)
            if np.any(valid):
                np.add.at(scores, neigh_idx[valid], neigh_sim[valid])

        if exclude_seen:
            for item_idx in seen_indices:
                scores[item_idx] = -np.inf

        if not np.isfinite(scores).any() or np.nanmax(scores) <= 0:
            return self._recommend_popularity(data, k, seen_items, exclude_seen)

        top_idx = _top_k_indices(scores, k)
        top_scores = scores[top_idx]
        valid = np.isfinite(top_scores)
        if not np.any(valid):
            return self._recommend_popularity(data, k, seen_items, exclude_seen)
        return top_idx[valid], top_scores[valid]

    def _recommend_mf(
        self,
        data: LoadedArtifacts,
        user_id: str,
        k: int,
        seen_items: set[str],
        exclude_seen: bool,
    ) -> tuple[np.ndarray, np.ndarray]:
        user_idx = data.user2idx.get(user_id)
        if user_idx is None:
            return self._recommend_popularity(data, k, seen_items, exclude_seen)

        user_vec = data.mf_user[user_idx]
        scores = data.mf_item @ user_vec
        scores = scores.astype(np.float32, copy=False)

        if exclude_seen and seen_items:
            for item_id in seen_items:
                idx = data.item2idx.get(item_id)
                if idx is not None:
                    scores[idx] = -np.inf

        if not np.isfinite(scores).any():
            return self._recommend_popularity(data, k, seen_items, exclude_seen)

        top_idx = _top_k_indices(scores, k)
        top_scores = scores[top_idx]
        valid = np.isfinite(top_scores)
        if not np.any(valid):
            return self._recommend_popularity(data, k, seen_items, exclude_seen)
        return top_idx[valid], top_scores[valid]

    def _to_response_items(
        self,
        data: LoadedArtifacts,
        item_indices: np.ndarray,
        item_scores: np.ndarray,
        reason: str | None = None,
    ) -> list[RecommendationItem]:
        out: list[RecommendationItem] = []
        for idx, score in zip(item_indices.tolist(), item_scores.tolist()):
            item_id = data.idx2item[int(idx)]
            meta = data.item_metadata.get(item_id, {})
            out.append(
                RecommendationItem(
                    item_id=item_id,
                    score=float(score),
                    title=meta.get("title"),
                    category=meta.get("category"),
                    reason=reason,
                )
            )
        return out
