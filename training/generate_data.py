from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 20260304
N_USERS = 2000
N_ITEMS = 1500
N_INTERACTIONS = 120000
LOOKBACK_DAYS = 180
END_TIMESTAMP = datetime(2026, 3, 4, 0, 0, 0, tzinfo=timezone.utc)

CATEGORIES = [
    "Electronics",
    "Fashion",
    "Home",
    "Beauty",
    "Sports",
    "Books",
    "Toys",
    "Groceries",
    "Automotive",
    "Pets",
]

BRANDS = [
    "Nova",
    "Apex",
    "Zenith",
    "Luma",
    "Orbit",
    "Summit",
    "Pulse",
    "Harbor",
    "Urban",
    "Prime",
]

ADJECTIVES = [
    "Smart",
    "Classic",
    "Deluxe",
    "Essential",
    "Premium",
    "Compact",
    "Eco",
    "Ultra",
    "Flex",
    "Everyday",
]

CATEGORY_NOUNS = {
    "Electronics": ["Headphones", "Tablet", "Speaker", "Camera", "Monitor"],
    "Fashion": ["Jacket", "Sneakers", "Backpack", "Hoodie", "Jeans"],
    "Home": ["Lamp", "Mixer", "Chair", "Organizer", "Kettle"],
    "Beauty": ["Serum", "Cleanser", "Moisturizer", "Palette", "Shampoo"],
    "Sports": ["Dumbbell", "Mat", "Gloves", "Bottle", "Tracker"],
    "Books": ["Guide", "Workbook", "Novel", "Manual", "Anthology"],
    "Toys": ["Puzzle", "Drone", "Blocks", "Plush", "Robot"],
    "Groceries": ["Coffee", "Snack Box", "Olive Oil", "Tea Set", "Granola"],
    "Automotive": ["Charger", "Dash Cam", "Air Pump", "Seat Cover", "Toolkit"],
    "Pets": ["Leash", "Feeder", "Toy Ball", "Bed", "Carrier"],
}


def build_items(rng: np.random.Generator) -> tuple[pd.DataFrame, np.ndarray]:
    item_ids = np.array([f"item_{i:04d}" for i in range(1, N_ITEMS + 1)])
    category_mix = rng.dirichlet(np.ones(len(CATEGORIES)) * 1.2)
    item_category_idx = rng.choice(len(CATEGORIES), size=N_ITEMS, p=category_mix)
    item_categories = np.array(CATEGORIES)[item_category_idx]

    titles: list[str] = []
    for category in item_categories:
        brand = rng.choice(BRANDS)
        adjective = rng.choice(ADJECTIVES)
        noun = rng.choice(CATEGORY_NOUNS[category])
        titles.append(f"{brand} {adjective} {noun}")

    items_df = pd.DataFrame(
        {
            "item_id": item_ids,
            "title": titles,
            "category": item_categories,
        }
    )

    # Power-law rank weights to create a long-tail popularity distribution.
    ranks = np.arange(1, N_ITEMS + 1, dtype=np.float64)
    rank_weights = 1.0 / np.power(ranks, 1.15)
    rank_weights /= rank_weights.sum()
    permutation = rng.permutation(N_ITEMS)
    popularity = np.empty(N_ITEMS, dtype=np.float64)
    popularity[permutation] = rank_weights
    return items_df, popularity


def build_user_preferences(
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    user_ids = np.array([f"user_{i:04d}" for i in range(1, N_USERS + 1)])
    base = np.full((N_USERS, len(CATEGORIES)), 0.08, dtype=np.float64)
    favorite_mask = np.zeros((N_USERS, len(CATEGORIES)), dtype=bool)

    for user_idx in range(N_USERS):
        fav_count = int(rng.integers(2, 4))
        favorites = rng.choice(len(CATEGORIES), size=fav_count, replace=False)
        favorite_mask[user_idx, favorites] = True
        boosts = rng.uniform(0.7, 1.2, size=fav_count)
        base[user_idx, favorites] += boosts

    preference_probs = base / base.sum(axis=1, keepdims=True)
    return user_ids, preference_probs, favorite_mask


def generate_interactions(
    rng: np.random.Generator,
    items_df: pd.DataFrame,
    item_popularity: np.ndarray,
    user_ids: np.ndarray,
    user_category_probs: np.ndarray,
    user_favorite_mask: np.ndarray,
) -> pd.DataFrame:
    user_idx = rng.integers(0, N_USERS, size=N_INTERACTIONS)
    selected_probs = user_category_probs[user_idx]
    category_draw = rng.random(N_INTERACTIONS)
    category_cdf = np.cumsum(selected_probs, axis=1)
    interaction_category_idx = (category_draw[:, None] > category_cdf).sum(axis=1)

    category_lookup = {name: idx for idx, name in enumerate(CATEGORIES)}
    item_category_idx = items_df["category"].map(category_lookup).to_numpy()
    sampled_item_idx = np.empty(N_INTERACTIONS, dtype=np.int64)

    for cat_idx in range(len(CATEGORIES)):
        row_mask = interaction_category_idx == cat_idx
        if not np.any(row_mask):
            continue
        candidate_items = np.where(item_category_idx == cat_idx)[0]
        candidate_weights = item_popularity[candidate_items]
        candidate_weights = candidate_weights / candidate_weights.sum()
        sampled_item_idx[row_mask] = rng.choice(
            candidate_items,
            size=int(row_mask.sum()),
            replace=True,
            p=candidate_weights,
        )

    is_favorite_category = user_favorite_mask[user_idx, interaction_category_idx]
    event_draw = rng.random(N_INTERACTIONS)
    view_cutoff = np.where(is_favorite_category, 0.74, 0.88)
    cart_cutoff = np.where(is_favorite_category, 0.92, 0.98)
    event_type = np.where(
        event_draw < view_cutoff,
        "view",
        np.where(event_draw < cart_cutoff, "cart", "purchase"),
    )

    values = np.where(event_type == "view", 1.0, np.where(event_type == "cart", 3.0, 10.0))

    # Beta distribution keeps events spread across 180 days with slight recency bias.
    day_offsets = rng.beta(2.0, 5.0, size=N_INTERACTIONS) * LOOKBACK_DAYS
    intra_day_seconds = rng.integers(0, 24 * 60 * 60, size=N_INTERACTIONS)
    total_offset_seconds = (day_offsets * 24 * 60 * 60).astype(np.int64) + intra_day_seconds
    timestamps = pd.Timestamp(END_TIMESTAMP) - pd.to_timedelta(total_offset_seconds, unit="s")

    interactions = pd.DataFrame(
        {
            "user_id": user_ids[user_idx],
            "item_id": items_df["item_id"].to_numpy()[sampled_item_idx],
            "event_type": event_type,
            "value": values.astype(float),
            "timestamp": timestamps,
            "category": items_df["category"].to_numpy()[sampled_item_idx],
            "title": items_df["title"].to_numpy()[sampled_item_idx],
        }
    ).sort_values("timestamp")

    interactions["timestamp"] = interactions["timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    return interactions.reset_index(drop=True)


def print_stats(interactions: pd.DataFrame) -> None:
    unique_users = interactions["user_id"].nunique()
    unique_items = interactions["item_id"].nunique()
    unique_pairs = interactions[["user_id", "item_id"]].drop_duplicates().shape[0]
    sparsity = 1.0 - (unique_pairs / float(N_USERS * N_ITEMS))
    top_categories = interactions["category"].value_counts().head(5)

    print(f"#users: {unique_users}")
    print(f"#items: {unique_items}")
    print(f"sparsity: {sparsity:.6f}")
    print("top categories:")
    for category, count in top_categories.items():
        print(f"  {category}: {count}")


def main() -> None:
    rng = np.random.default_rng(SEED)

    items_df, item_popularity = build_items(rng)
    user_ids, user_category_probs, user_favorite_mask = build_user_preferences(rng)
    interactions = generate_interactions(
        rng=rng,
        items_df=items_df,
        item_popularity=item_popularity,
        user_ids=user_ids,
        user_category_probs=user_category_probs,
        user_favorite_mask=user_favorite_mask,
    )

    event_counts = interactions["event_type"].value_counts()
    if event_counts.get("purchase", 0) >= event_counts.get("view", 0):
        raise RuntimeError("Purchase events must be rarer than view events.")

    project_root = Path(__file__).resolve().parents[1]
    data_dir = project_root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    interactions_out = interactions[["user_id", "item_id", "value", "timestamp"]]
    items_out = items_df[["item_id", "title", "category"]]

    interactions_out.to_parquet(data_dir / "interactions.parquet", index=False)
    items_out.to_parquet(data_dir / "items.parquet", index=False)

    print_stats(interactions)


if __name__ == "__main__":
    main()
