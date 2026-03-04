from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import scipy.sparse as sp
from implicit.als import AlternatingLeastSquares

SEED = 20260304
MIN_INTERACTIONS = 5
TRAIN_RATIO = 0.8
TOP_K = 10
KNN_NEIGHBORS = 50


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def load_inputs(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    interactions = pd.read_parquet(data_dir / "interactions.parquet")
    items = pd.read_parquet(data_dir / "items.parquet")
    interactions["timestamp"] = pd.to_datetime(interactions["timestamp"], utc=True)
    return interactions, items


def iterative_filter(interactions: pd.DataFrame, min_interactions: int) -> pd.DataFrame:
    filtered = interactions.copy()
    while True:
        before = len(filtered)
        user_counts = filtered["user_id"].value_counts()
        keep_users = user_counts[user_counts >= min_interactions].index
        filtered = filtered[filtered["user_id"].isin(keep_users)]

        item_counts = filtered["item_id"].value_counts()
        keep_items = item_counts[item_counts >= min_interactions].index
        filtered = filtered[filtered["item_id"].isin(keep_items)]

        if len(filtered) == before:
            break

    return filtered.sort_values("timestamp").reset_index(drop=True)


def time_split(interactions: pd.DataFrame, ratio: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    split_idx = int(len(interactions) * ratio)
    if split_idx <= 0 or split_idx >= len(interactions):
        raise ValueError("Invalid split; not enough interactions after preprocessing.")
    train = interactions.iloc[:split_idx].copy()
    test = interactions.iloc[split_idx:].copy()
    return train, test


def build_mappings(interactions: pd.DataFrame) -> tuple[dict[str, int], dict[str, int], list[str], list[str]]:
    users = sorted(interactions["user_id"].unique().tolist())
    items = sorted(interactions["item_id"].unique().tolist())
    user2idx = {u: i for i, u in enumerate(users)}
    item2idx = {it: i for i, it in enumerate(items)}
    return user2idx, item2idx, users, items


def save_mappings(
    artifacts_dir: Path,
    user2idx: dict[str, int],
    item2idx: dict[str, int],
    idx2user: list[str],
    idx2item: list[str],
) -> None:
    mappings = {
        "user2idx": user2idx,
        "idx2user": idx2user,
        "item2idx": item2idx,
        "idx2item": idx2item,
    }
    with (artifacts_dir / "mappings.json").open("w", encoding="utf-8") as f:
        json.dump(mappings, f, ensure_ascii=True)


def encode_interactions(
    df: pd.DataFrame,
    user2idx: dict[str, int],
    item2idx: dict[str, int],
) -> pd.DataFrame:
    encoded = df.copy()
    encoded["user_idx"] = encoded["user_id"].map(user2idx)
    encoded["item_idx"] = encoded["item_id"].map(item2idx)
    encoded = encoded.dropna(subset=["user_idx", "item_idx"]).copy()
    encoded["user_idx"] = encoded["user_idx"].astype(np.int32)
    encoded["item_idx"] = encoded["item_idx"].astype(np.int32)
    return encoded


def build_train_matrix(
    train_encoded: pd.DataFrame,
    n_users: int,
    n_items: int,
) -> tuple[pd.DataFrame, sp.csr_matrix, sp.csr_matrix]:
    grouped = (
        train_encoded.groupby(["user_idx", "item_idx"], as_index=False)["value"]
        .sum()
        .astype({"value": np.float32})
    )
    user_item = sp.coo_matrix(
        (
            grouped["value"].to_numpy(),
            (grouped["user_idx"].to_numpy(), grouped["item_idx"].to_numpy()),
        ),
        shape=(n_users, n_items),
        dtype=np.float32,
    ).tocsr()
    item_user = user_item.T.tocsr()
    return grouped, user_item, item_user


def save_popularity(
    artifacts_dir: Path,
    train_grouped: pd.DataFrame,
    idx2item: list[str],
) -> np.ndarray:
    item_scores = (
        train_grouped.groupby("item_idx", as_index=False)["value"].sum().rename(columns={"value": "score"})
    )
    item_scores = item_scores.sort_values("score", ascending=False).reset_index(drop=True)

    records = [
        {
            "item_idx": int(row.item_idx),
            "item_id": idx2item[int(row.item_idx)],
            "score": float(row.score),
        }
        for row in item_scores.itertuples(index=False)
    ]
    with (artifacts_dir / "popularity_top_items.json").open("w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=True)

    n_items = len(idx2item)
    popularity_scores = np.zeros(n_items, dtype=np.float32)
    popularity_scores[item_scores["item_idx"].to_numpy()] = item_scores["score"].to_numpy(dtype=np.float32)
    return popularity_scores


def save_itemknn(artifacts_dir: Path, item_user: sp.csr_matrix, n_neighbors: int) -> np.ndarray:
    row_norms = np.sqrt(item_user.multiply(item_user).sum(axis=1)).A1
    inv_norms = np.divide(1.0, row_norms, out=np.zeros_like(row_norms), where=row_norms > 0)
    item_user_norm = sp.diags(inv_norms).dot(item_user).tocsr()
    sim = (item_user_norm @ item_user_norm.T).tolil()

    n_items = item_user.shape[0]
    neighbors = np.zeros((n_items, n_neighbors, 2), dtype=np.float32)
    neighbors[:, :, 0] = -1.0

    for item_idx in range(n_items):
        cols = np.asarray(sim.rows[item_idx], dtype=np.int32)
        vals = np.asarray(sim.data[item_idx], dtype=np.float32)
        if cols.size == 0:
            continue
        keep = cols != item_idx
        cols = cols[keep]
        vals = vals[keep]
        if cols.size == 0:
            continue
        order = np.argsort(-vals)[:n_neighbors]
        top_cols = cols[order]
        top_vals = vals[order]
        size = top_cols.size
        neighbors[item_idx, :size, 0] = top_cols.astype(np.float32)
        neighbors[item_idx, :size, 1] = top_vals

    np.save(artifacts_dir / "itemknn_neighbors.npy", neighbors)
    return neighbors


def train_als(
    artifacts_dir: Path,
    item_user: sp.csr_matrix,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    model = AlternatingLeastSquares(
        factors=64,
        iterations=20,
        regularization=0.01,
        random_state=seed,
        num_threads=1,
    )
    model.fit(item_user)

    # Fitted on item-user matrix: model.user_factors correspond to items, model.item_factors to users.
    mf_item_factors = model.user_factors.astype(np.float32)
    mf_user_factors = model.item_factors.astype(np.float32)

    np.save(artifacts_dir / "mf_user_factors.npy", mf_user_factors)
    np.save(artifacts_dir / "mf_item_factors.npy", mf_item_factors)
    return mf_user_factors, mf_item_factors


def top_k_from_scores(scores: np.ndarray, k: int) -> list[int]:
    if scores.size == 0:
        return []
    k = min(k, scores.size)
    idx = np.argpartition(-scores, k - 1)[:k]
    idx = idx[np.argsort(-scores[idx])]
    return idx.tolist()


def prepare_eval_data(
    train_encoded: pd.DataFrame,
    test_encoded: pd.DataFrame,
    n_users: int,
    n_items: int,
) -> tuple[sp.csr_matrix, dict[int, set[int]], list[int]]:
    train_grouped = train_encoded.groupby(["user_idx", "item_idx"], as_index=False)["value"].sum()
    train_user_item = sp.coo_matrix(
        (
            train_grouped["value"].to_numpy(dtype=np.float32),
            (train_grouped["user_idx"].to_numpy(), train_grouped["item_idx"].to_numpy()),
        ),
        shape=(n_users, n_items),
        dtype=np.float32,
    ).tocsr()

    test_truth = (
        test_encoded.groupby("user_idx")["item_idx"]
        .apply(lambda s: set(s.astype(int).tolist()))
        .to_dict()
    )
    eval_users = [
        user_idx
        for user_idx, truth in test_truth.items()
        if truth and (train_user_item.indptr[user_idx + 1] > train_user_item.indptr[user_idx])
    ]
    return train_user_item, test_truth, eval_users


def precision_recall_ndcg_at_k(recs: list[int], truth: set[int], k: int) -> tuple[float, float, float]:
    if not truth:
        return 0.0, 0.0, 0.0

    hits = [1 if item in truth else 0 for item in recs[:k]]
    hit_count = float(sum(hits))
    precision = hit_count / float(k)
    recall = hit_count / float(len(truth))

    dcg = 0.0
    for rank, hit in enumerate(hits):
        if hit:
            dcg += 1.0 / np.log2(rank + 2.0)
    ideal_hits = min(len(truth), k)
    idcg = sum(1.0 / np.log2(rank + 2.0) for rank in range(ideal_hits))
    ndcg = (dcg / idcg) if idcg > 0 else 0.0
    return precision, recall, ndcg


def evaluate(
    name: str,
    recommender: Callable[[int, int], list[int]],
    eval_users: list[int],
    truth: dict[int, set[int]],
    k: int,
) -> tuple[str, float, float, float]:
    precisions: list[float] = []
    recalls: list[float] = []
    ndcgs: list[float] = []

    for user_idx in eval_users:
        recs = recommender(user_idx, k)
        p, r, n = precision_recall_ndcg_at_k(recs, truth[user_idx], k)
        precisions.append(p)
        recalls.append(r)
        ndcgs.append(n)

    return (
        name,
        float(np.mean(precisions)) if precisions else 0.0,
        float(np.mean(recalls)) if recalls else 0.0,
        float(np.mean(ndcgs)) if ndcgs else 0.0,
    )


def print_results(results: list[tuple[str, float, float, float]]) -> None:
    print("\nEvaluation on TEST (@10)")
    print(f"{'Model':<12} {'Precision@10':>14} {'Recall@10':>12} {'NDCG@10':>10}")
    print("-" * 52)
    for name, p, r, n in results:
        print(f"{name:<12} {p:>14.4f} {r:>12.4f} {n:>10.4f}")


def save_metrics_artifacts(
    artifacts_dir: Path,
    results: list[tuple[str, float, float, float]],
    k: int,
) -> None:
    rows = []
    for model, precision, recall, ndcg in results:
        rows.append(
            {
                "model": model,
                "k": int(k),
                "precision_at_k": round(float(precision), 3),
                "recall_at_k": round(float(recall), 3),
                "ndcg_at_k": round(float(ndcg), 3),
            }
        )

    metrics_df = pd.DataFrame(
        rows,
        columns=["model", "k", "precision_at_k", "recall_at_k", "ndcg_at_k"],
    )
    metrics_df.to_csv(artifacts_dir / "results_metrics.csv", index=False, float_format="%.3f")

    md_lines = [
        "| Model | Precision@10 | Recall@10 | NDCG@10 |",
        "|---|---:|---:|---:|",
    ]
    for row in rows:
        md_lines.append(
            f"| {row['model']} | {row['precision_at_k']:.3f} | {row['recall_at_k']:.3f} | {row['ndcg_at_k']:.3f} |"
        )

    with (artifacts_dir / "results_metrics.md").open("w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")


def main() -> None:
    set_seed(SEED)

    project_root = Path(__file__).resolve().parents[1]
    data_dir = project_root / "data"
    artifacts_dir = project_root / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    interactions, items = load_inputs(data_dir)
    filtered = iterative_filter(interactions, MIN_INTERACTIONS)
    train, test = time_split(filtered, TRAIN_RATIO)

    user2idx, item2idx, idx2user, idx2item = build_mappings(filtered)
    save_mappings(artifacts_dir, user2idx, item2idx, idx2user, idx2item)

    # Keep only item metadata still present after filtering.
    filtered_items = items[items["item_id"].isin(set(idx2item))].copy()
    filtered_items = filtered_items.set_index("item_id").reindex(idx2item).reset_index()
    filtered_items = filtered_items.dropna(subset=["title", "category"])
    _ = filtered_items  # Metadata loaded and aligned for consistency checks/debugging.

    train_encoded = encode_interactions(train, user2idx, item2idx)
    test_encoded = encode_interactions(test, user2idx, item2idx)

    n_users = len(idx2user)
    n_items = len(idx2item)
    train_grouped, user_item, item_user = build_train_matrix(train_encoded, n_users, n_items)

    popularity_scores = save_popularity(artifacts_dir, train_grouped, idx2item)
    neighbors = save_itemknn(artifacts_dir, item_user, KNN_NEIGHBORS)
    mf_user_factors, mf_item_factors = train_als(artifacts_dir, item_user, SEED)

    train_user_item, test_truth, eval_users = prepare_eval_data(train_encoded, test_encoded, n_users, n_items)
    if not eval_users:
        raise ValueError("No eligible users for evaluation after preprocessing/split.")

    global_pop_rank = np.argsort(-popularity_scores)

    def recommend_popularity(user_idx: int, k: int) -> list[int]:
        seen = set(train_user_item[user_idx].indices.tolist())
        recs: list[int] = []
        for item_idx in global_pop_rank:
            if item_idx not in seen:
                recs.append(int(item_idx))
                if len(recs) == k:
                    break
        return recs

    def recommend_itemknn(user_idx: int, k: int) -> list[int]:
        row = train_user_item[user_idx]
        seen_items = row.indices
        seen_values = row.data
        if seen_items.size == 0:
            return recommend_popularity(user_idx, k)

        scores = np.zeros(n_items, dtype=np.float32)
        for item_idx, strength in zip(seen_items, seen_values):
            neigh = neighbors[item_idx]
            valid = neigh[:, 0] >= 0
            if not np.any(valid):
                continue
            neigh_idx = neigh[valid, 0].astype(np.int32)
            neigh_sim = neigh[valid, 1]
            scores[neigh_idx] += neigh_sim * float(strength)

        scores[seen_items] = -np.inf
        if not np.isfinite(scores).any() or np.nanmax(scores) <= 0:
            return recommend_popularity(user_idx, k)

        recs = top_k_from_scores(scores, k)
        if len(recs) < k:
            existing = set(recs)
            for item_idx in global_pop_rank:
                if item_idx in existing or item_idx in set(seen_items.tolist()):
                    continue
                recs.append(int(item_idx))
                if len(recs) == k:
                    break
        return recs

    def recommend_mf(user_idx: int, k: int) -> list[int]:
        seen = train_user_item[user_idx].indices
        if seen.size == 0:
            return recommend_popularity(user_idx, k)

        user_vec = mf_user_factors[user_idx]
        scores = mf_item_factors @ user_vec
        scores = scores.astype(np.float32, copy=False)
        scores[seen] = -np.inf

        if not np.isfinite(scores).any():
            return recommend_popularity(user_idx, k)
        return top_k_from_scores(scores, k)

    results = [
        evaluate("popularity", recommend_popularity, eval_users, test_truth, TOP_K),
        evaluate("itemknn", recommend_itemknn, eval_users, test_truth, TOP_K),
        evaluate("mf_als", recommend_mf, eval_users, test_truth, TOP_K),
    ]
    print_results(results)
    save_metrics_artifacts(artifacts_dir, results, TOP_K)


if __name__ == "__main__":
    main()
