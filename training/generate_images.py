from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

IMAGE_SIZE = (400, 400)
TITLE_MAX_WIDTH = 360
TITLE_MAX_LINES = 4


def color_from_item_id(item_id: str) -> tuple[int, int, int]:
    """Derive a deterministic background color from the item id hash."""
    digest = hashlib.sha256(item_id.encode("utf-8")).digest()
    # Keep colors readable by constraining to mid brightness range.
    r = 64 + (digest[0] % 128)
    g = 64 + (digest[1] % 128)
    b = 64 + (digest[2] % 128)
    return int(r), int(g), int(b)


def pick_text_color(bg: tuple[int, int, int]) -> tuple[int, int, int]:
    luminance = 0.299 * bg[0] + 0.587 * bg[1] + 0.114 * bg[2]
    return (20, 20, 20) if luminance > 150 else (245, 245, 245)


def load_fonts() -> tuple[ImageFont.ImageFont, ImageFont.ImageFont, ImageFont.ImageFont]:
    """Load fonts once to avoid repeated font initialisation overhead."""
    try:
        title_font = ImageFont.truetype("DejaVuSans-Bold.ttf", 30)
        category_font = ImageFont.truetype("DejaVuSans.ttf", 20)
        label_font = ImageFont.truetype("DejaVuSans.ttf", 14)
    except OSError:
        # Fallback keeps script functional even if truetype fonts are unavailable.
        title_font = ImageFont.load_default()
        category_font = ImageFont.load_default()
        label_font = ImageFont.load_default()
    return title_font, category_font, label_font


def wrap_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.ImageFont,
    max_width: int,
    max_lines: int,
) -> list[str]:
    words = text.split()
    if not words:
        return [""]

    lines: list[str] = []
    current: list[str] = []
    remaining_words = words[:]

    while remaining_words:
        word = remaining_words.pop(0)
        trial = " ".join(current + [word])
        if draw.textlength(trial, font=font) <= max_width:
            current.append(word)
            continue

        if current:
            lines.append(" ".join(current))
            current = [word]
        else:
            # Single very long token fallback.
            lines.append(word[:20] + "...")
            current = []

        if len(lines) >= max_lines:
            break

    if len(lines) < max_lines and current:
        lines.append(" ".join(current))

    if len(lines) > max_lines:
        lines = lines[:max_lines]

    if len(lines) == max_lines and remaining_words:
        if not lines[-1].endswith("..."):
            lines[-1] = lines[-1].rstrip() + "..."

    return lines


def make_image(
    item_id: str,
    title: str,
    category: str,
    output_path: Path,
    title_font: ImageFont.ImageFont,
    category_font: ImageFont.ImageFont,
    label_font: ImageFont.ImageFont,
    measure_draw: ImageDraw.ImageDraw,
) -> None:
    bg = color_from_item_id(item_id)
    text_color = pick_text_color(bg)
    image = Image.new("RGB", IMAGE_SIZE, color=bg)
    draw = ImageDraw.Draw(image)

    draw.text((20, 16), "demo product", fill=text_color, font=label_font)

    title_lines = wrap_text(
        draw=measure_draw,
        text=title if title else item_id,
        font=title_font,
        max_width=TITLE_MAX_WIDTH,
        max_lines=TITLE_MAX_LINES,
    )

    line_height = int(title_font.size * 1.25) if hasattr(title_font, "size") else 18
    block_height = line_height * len(title_lines)
    start_y = max(70, int((IMAGE_SIZE[1] - block_height) * 0.42))

    for idx, line in enumerate(title_lines):
        line_width = draw.textlength(line, font=title_font)
        x = max(20, int((IMAGE_SIZE[0] - line_width) / 2))
        y = start_y + idx * line_height
        draw.text((x, y), line, fill=text_color, font=title_font)

    category_text = f"Category: {category if category else 'Unknown'}"
    cat_width = draw.textlength(category_text, font=category_font)
    cat_x = max(20, int((IMAGE_SIZE[0] - cat_width) / 2))
    draw.text((cat_x, IMAGE_SIZE[1] - 44), category_text, fill=text_color, font=category_font)

    image.save(output_path, format="PNG", optimize=True)


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    items_path = project_root / "data" / "items.parquet"
    images_dir = project_root / "data" / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    if not items_path.exists():
        raise FileNotFoundError(f"Missing items file: {items_path}")

    items_df = pd.read_parquet(items_path)
    required_cols = {"item_id", "title", "category"}
    missing_cols = required_cols - set(items_df.columns)
    if missing_cols:
        raise ValueError(f"items.parquet missing required columns: {sorted(missing_cols)}")

    title_font, category_font, label_font = load_fonts()
    measure_draw = ImageDraw.Draw(Image.new("RGB", (1, 1), color=(255, 255, 255)))

    image_paths: list[str] = []
    generated = 0
    for row in items_df.itertuples(index=False):
        item_id = str(getattr(row, "item_id"))
        title = str(getattr(row, "title")) if pd.notna(getattr(row, "title")) else item_id
        category = str(getattr(row, "category")) if pd.notna(getattr(row, "category")) else "Unknown"

        out_path = images_dir / f"{item_id}.png"
        make_image(
            item_id=item_id,
            title=title,
            category=category,
            output_path=out_path,
            title_font=title_font,
            category_font=category_font,
            label_font=label_font,
            measure_draw=measure_draw,
        )
        image_paths.append(f"data/images/{item_id}.png")
        generated += 1

    items_df["image_path"] = image_paths
    items_df.to_parquet(items_path, index=False)

    print(f"Generated {generated} images.")


if __name__ == "__main__":
    main()
