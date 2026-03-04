from __future__ import annotations

import hashlib
from pathlib import Path


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def size_kb(path: Path) -> float:
    return path.stat().st_size / 1024.0


def gather_files(project_root: Path) -> list[tuple[str, Path | None]]:
    required = [
        ("data/interactions.parquet", project_root / "data" / "interactions.parquet"),
        ("data/items.parquet", project_root / "data" / "items.parquet"),
        ("artifacts/mappings.json", project_root / "artifacts" / "mappings.json"),
        (
            "artifacts/popularity_top_items.json",
            project_root / "artifacts" / "popularity_top_items.json",
        ),
        ("artifacts/itemknn_neighbors.npy", project_root / "artifacts" / "itemknn_neighbors.npy"),
        ("artifacts/mf_user_factors.npy", project_root / "artifacts" / "mf_user_factors.npy"),
        ("artifacts/mf_item_factors.npy", project_root / "artifacts" / "mf_item_factors.npy"),
        ("artifacts/results_metrics.csv", project_root / "artifacts" / "results_metrics.csv"),
        ("artifacts/results_metrics.md", project_root / "artifacts" / "results_metrics.md"),
    ]

    png_files = sorted((project_root / "artifacts").glob("*.png"))
    if png_files:
        required.extend((f"artifacts/{p.name}", p) for p in png_files)
    else:
        required.append(("artifacts/*.png", None))
    return required


def build_report_lines(files: list[tuple[str, Path | None]]) -> list[str]:
    lines = []
    header = f"{'relative_path':<45} {'size_kb':>10}  {'sha256'}"
    separator = "-" * len(header)
    lines.append("Evidence Pack")
    lines.append(header)
    lines.append(separator)

    for rel, file_path in files:
        if file_path is not None and file_path.exists():
            kb = f"{size_kb(file_path):.2f}"
            checksum = sha256_file(file_path)
        else:
            kb = "MISSING"
            checksum = "MISSING"
        lines.append(f"{rel:<45} {kb:>10}  {checksum}")

    return lines


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    artifacts_dir = project_root / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    files = gather_files(project_root)
    lines = build_report_lines(files)
    text = "\n".join(lines) + "\n"

    print(text, end="")

    output_path = artifacts_dir / "evidence_pack.txt"
    output_path.write_text(text, encoding="utf-8")
    print(f"Wrote: {output_path.relative_to(project_root).as_posix()}")


if __name__ == "__main__":
    main()
