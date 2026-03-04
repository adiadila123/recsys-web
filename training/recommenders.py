from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence

import numpy as np


def _top_k_indices(scores: np.ndarray, k: int) -> np.ndarray:
    """Return indices of the top-k scores in descending order."""
    if k <= 0 or scores.size == 0:
        return np.array([], dtype=np.int64)
    k = min(k, scores.size)
    candidates = np.argpartition(-scores, kth=k - 1)[:k]
    order = np.argsort(-scores[candidates])
    return candidates[order].astype(np.int64)


def _extract_item_id(popularity_entry: Any) -> str | None:
    """Extract item_id from common popularity-list entry formats."""
    if isinstance(popularity_entry, str):
        return popularity_entry
    if isinstance(popularity_entry, Mapping):
        item_id = popularity_entry.get("item_id")
        return item_id if isinstance(item_id, str) else None
    if isinstance(popularity_entry, (tuple, list)) and popularity_entry:
        head = popularity_entry[0]
        return head if isinstance(head, str) else None
    return None


def recommend_popularity(
    user_id: str,
    k: int,
    popularity_list: Sequence[Any],
    seen_items_set: set[str] | None,
    exclude_seen: bool = True,
) -> list[str]:
    """
    Recommend top-k items from a global popularity ranking.

    Args:
        user_id: User identifier (included for API symmetry).
        k: Number of recommendations.
        popularity_list: Ranked list of items (or dicts/tuples containing item_id).
        seen_items_set: Items already interacted with by the user.
        exclude_seen: If True, remove seen items from recommendations.

    Returns:
        List of recommended item IDs in ranked order.
    """
    _ = user_id
    seen = seen_items_set or set()
    recs: list[str] = []

    for entry in popularity_list:
        item_id = _extract_item_id(entry)
        if item_id is None:
            continue
        if exclude_seen and item_id in seen:
            continue
        recs.append(item_id)
        if len(recs) >= k:
            break

    return recs


def recommend_itemknn(
    user_id: str,
    k: int,
    user_seen_items: Iterable[str],
    item2idx: Mapping[str, int],
    idx2item: Sequence[str],
    neighbors_npy: np.ndarray,
    exclude_seen: bool = True,
) -> list[str]:
    """
    Recommend top-k items by aggregating item-kNN neighbor similarities.

    For each seen item, neighbor similarities are summed into a candidate score.
    Final ranking is by descending aggregated score.

    Args:
        user_id: User identifier (included for API symmetry).
        k: Number of recommendations.
        user_seen_items: Item IDs seen by the user.
        item2idx: Mapping from item_id to item index.
        idx2item: Mapping from item index to item_id.
        neighbors_npy: Array with shape (n_items, n_neighbors, 2) where each
            pair is (neighbor_idx, cosine_sim). Missing neighbors should use
            a negative index sentinel (e.g., -1).
        exclude_seen: If True, remove seen items from recommendations.

    Returns:
        List of recommended item IDs.
    """
    _ = user_id
    n_items = len(idx2item)
    scores = np.zeros(n_items, dtype=np.float32)

    seen_set = set(user_seen_items)
    seen_indices = [item2idx[item_id] for item_id in seen_set if item_id in item2idx]
    if not seen_indices:
        return []

    for seen_idx in seen_indices:
        if seen_idx < 0 or seen_idx >= neighbors_npy.shape[0]:
            continue
        neigh = neighbors_npy[seen_idx]
        if neigh.ndim != 2 or neigh.shape[1] < 2:
            continue
        neigh_idx = neigh[:, 0].astype(np.int64, copy=False)
        neigh_sim = neigh[:, 1].astype(np.float32, copy=False)
        valid = (neigh_idx >= 0) & (neigh_idx < n_items)
        if not np.any(valid):
            continue
        np.add.at(scores, neigh_idx[valid], neigh_sim[valid])

    if exclude_seen:
        for idx in seen_indices:
            if 0 <= idx < n_items:
                scores[idx] = -np.inf

    if not np.isfinite(scores).any():
        return []

    top_idx = _top_k_indices(scores, k)
    return [idx2item[int(i)] for i in top_idx if np.isfinite(scores[int(i)])]


def recommend_mf_als(
    user_id: str,
    k: int,
    user_idx: int,
    mf_user: np.ndarray,
    mf_item: np.ndarray,
    idx2item: Sequence[str],
    seen_items_set: set[str] | None,
    exclude_seen: bool = True,
) -> list[str]:
    """
    Recommend top-k items from matrix-factorization factors.

    Scores are computed as:
        dot(mf_item, mf_user[user_idx])
    Candidate selection uses argpartition for efficiency.

    Args:
        user_id: User identifier (included for API symmetry).
        k: Number of recommendations.
        user_idx: Encoded user index in mf_user.
        mf_user: User-factor matrix with shape (n_users, n_factors).
        mf_item: Item-factor matrix with shape (n_items, n_factors).
        idx2item: Mapping from item index to item_id.
        seen_items_set: Seen item IDs for optional exclusion.
        exclude_seen: If True, remove seen items from recommendations.

    Returns:
        List of recommended item IDs.
    """
    _ = user_id
    if user_idx < 0 or user_idx >= mf_user.shape[0]:
        return []

    user_vec = mf_user[user_idx]
    scores = np.dot(mf_item, user_vec).astype(np.float32, copy=False)

    if exclude_seen and seen_items_set:
        seen = seen_items_set
        for i, item_id in enumerate(idx2item):
            if item_id in seen:
                scores[i] = -np.inf

    if not np.isfinite(scores).any():
        return []

    top_idx = _top_k_indices(scores, k)
    return [idx2item[int(i)] for i in top_idx if np.isfinite(scores[int(i)])]
