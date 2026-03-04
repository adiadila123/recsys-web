from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class LoadedArtifacts:
    user2idx: dict[str, int]
    idx2user: list[str]
    item2idx: dict[str, int]
    idx2item: list[str]
    popularity_scores: np.ndarray
    popularity_rank_idx: np.ndarray
    neighbors: np.ndarray
    mf_user: np.ndarray
    mf_item: np.ndarray
    item_metadata: dict[str, dict[str, str | None]]
    user_seen_items: dict[str, set[str]]


class ArtifactStorage:
    """Load recommendation artifacts and optional side data for serving."""

    def __init__(self, project_root: Path | None = None) -> None:
        self.project_root = project_root or Path(__file__).resolve().parents[2]
        self.artifacts_dir = self.project_root / "artifacts"
        self.data_dir = self.project_root / "data"
        self._loaded: LoadedArtifacts | None = None
        self.error: str | None = None

    @property
    def is_loaded(self) -> bool:
        return self._loaded is not None

    @property
    def loaded(self) -> LoadedArtifacts:
        if self._loaded is None:
            raise RuntimeError("Artifacts are not loaded.")
        return self._loaded

    def load(self) -> None:
        try:
            self._loaded = self._load_artifacts()
            self.error = None
        except Exception as exc:
            self._loaded = None
            self.error = str(exc)

    def _load_artifacts(self) -> LoadedArtifacts:
        mappings_path = self.artifacts_dir / "mappings.json"
        popularity_path = self.artifacts_dir / "popularity_top_items.json"
        neighbors_path = self.artifacts_dir / "itemknn_neighbors.npy"
        mf_user_path = self.artifacts_dir / "mf_user_factors.npy"
        mf_item_path = self.artifacts_dir / "mf_item_factors.npy"

        with mappings_path.open("r", encoding="utf-8") as f:
            mappings = json.load(f)

        idx2user = [str(v) for v in mappings["idx2user"]]
        idx2item = [str(v) for v in mappings["idx2item"]]
        user2idx = {str(k): int(v) for k, v in mappings["user2idx"].items()}
        item2idx = {str(k): int(v) for k, v in mappings["item2idx"].items()}

        n_users = len(idx2user)
        n_items = len(idx2item)

        popularity_scores = np.zeros(n_items, dtype=np.float32)
        with popularity_path.open("r", encoding="utf-8") as f:
            popularity_rows = json.load(f)
        for row in popularity_rows:
            item_idx = row.get("item_idx")
            if item_idx is None:
                item_id = row.get("item_id")
                if item_id not in item2idx:
                    continue
                item_idx = item2idx[item_id]
            item_idx = int(item_idx)
            if 0 <= item_idx < n_items:
                popularity_scores[item_idx] = float(row.get("score", 0.0))
        popularity_rank_idx = np.argsort(-popularity_scores, kind="stable")

        neighbors = np.load(neighbors_path, allow_pickle=False)
        if neighbors.ndim != 3 or neighbors.shape[2] != 2:
            raise ValueError("itemknn_neighbors.npy must have shape (n_items, n_neighbors, 2).")
        if neighbors.shape[0] != n_items:
            raise ValueError("itemknn_neighbors.npy first dimension must equal number of items.")

        mf_user = np.load(mf_user_path, allow_pickle=False).astype(np.float32, copy=False)
        mf_item = np.load(mf_item_path, allow_pickle=False).astype(np.float32, copy=False)
        if mf_user.ndim != 2 or mf_user.shape[0] != n_users:
            raise ValueError("mf_user_factors.npy shape mismatch with number of users.")
        if mf_item.ndim != 2 or mf_item.shape[0] != n_items:
            raise ValueError("mf_item_factors.npy shape mismatch with number of items.")

        item_metadata = self._load_item_metadata()
        user_seen_items = self._load_user_seen_items()
        return LoadedArtifacts(
            user2idx=user2idx,
            idx2user=idx2user,
            item2idx=item2idx,
            idx2item=idx2item,
            popularity_scores=popularity_scores,
            popularity_rank_idx=popularity_rank_idx,
            neighbors=neighbors,
            mf_user=mf_user,
            mf_item=mf_item,
            item_metadata=item_metadata,
            user_seen_items=user_seen_items,
        )

    def _load_item_metadata(self) -> dict[str, dict[str, str | None]]:
        items_path = self.data_dir / "items.parquet"
        if not items_path.exists():
            return {}
        items_df = pd.read_parquet(items_path)
        metadata: dict[str, dict[str, str | None]] = {}
        for row in items_df.itertuples(index=False):
            item_id = str(getattr(row, "item_id"))
            title = getattr(row, "title", None)
            category = getattr(row, "category", None)
            image_path = getattr(row, "image_path", None)
            metadata[item_id] = {
                "title": None if pd.isna(title) else str(title),
                "category": None if pd.isna(category) else str(category),
                "image_path": None if pd.isna(image_path) else str(image_path),
            }
        return metadata

    def _load_user_seen_items(self) -> dict[str, set[str]]:
        interactions_path = self.data_dir / "interactions.parquet"
        if not interactions_path.exists():
            return {}
        interactions_df = pd.read_parquet(interactions_path, columns=["user_id", "item_id"])
        user_seen: dict[str, set[str]] = {}
        grouped = interactions_df.groupby("user_id")["item_id"]
        for user_id, items in grouped:
            user_seen[str(user_id)] = set(items.astype(str).tolist())
        return user_seen
