from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def _plot_metric(df: pd.DataFrame, metric_col: str, title: str, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(df["model"], df[metric_col])
    ax.set_xlabel("model")
    ax.set_ylabel("metric value")
    ax.set_title(title)
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    artifacts_dir = project_root / "artifacts"
    metrics_path = artifacts_dir / "results_metrics.csv"

    if not metrics_path.exists():
        raise FileNotFoundError(f"Missing metrics file: {metrics_path}")

    df = pd.read_csv(metrics_path)
    required_cols = {"model", "precision_at_k", "recall_at_k", "ndcg_at_k"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"results_metrics.csv is missing required columns: {sorted(missing)}")

    _plot_metric(
        df=df,
        metric_col="precision_at_k",
        title="Precision@10 by Model",
        output_path=artifacts_dir / "precision_at_10.png",
    )
    _plot_metric(
        df=df,
        metric_col="recall_at_k",
        title="Recall@10 by Model",
        output_path=artifacts_dir / "recall_at_10.png",
    )
    _plot_metric(
        df=df,
        metric_col="ndcg_at_k",
        title="NDCG@10 by Model",
        output_path=artifacts_dir / "ndcg_at_10.png",
    )

    print("Saved plots:")
    print(f"- {artifacts_dir / 'precision_at_10.png'}")
    print(f"- {artifacts_dir / 'recall_at_10.png'}")
    print(f"- {artifacts_dir / 'ndcg_at_10.png'}")


if __name__ == "__main__":
    main()
