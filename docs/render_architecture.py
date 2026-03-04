from __future__ import annotations

from pathlib import Path


def main() -> None:
    docs_dir = Path(__file__).resolve().parent
    source_path = docs_dir / "architecture.mmd"
    output_path = docs_dir / "architecture.md"

    if not source_path.exists():
        raise FileNotFoundError(f"Missing Mermaid source: {source_path}")

    mermaid_code = source_path.read_text(encoding="utf-8").strip()

    markdown = (
        "# System Architecture\n\n"
        "This diagram describes the end-to-end recommendation workflow and serving path.\n\n"
        "```mermaid\n"
        f"{mermaid_code}\n"
        "```\n"
    )

    output_path.write_text(markdown, encoding="utf-8")
    print(f"Wrote: {output_path}")


if __name__ == "__main__":
    main()
