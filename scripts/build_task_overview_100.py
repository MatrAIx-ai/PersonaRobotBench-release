"""Build the 100-task background overview from existing previews on CPU.

Requires Pillow and DejaVu Sans. No simulator or model calls are performed.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys

from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.task_registry import ALL_TASKS

OUT = ROOT / "previews/task_overview_100"
PAPER, INK, MUTED = "#f2f4ee", "#22372d", "#60715f"
LINE, ACCENT = "#ced6c8", "#b96943"


def digest(path: Path) -> str:
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def font(size: int, *, bold: bool = False):
    return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)


def title_lines(text: str, width: int):
    """Wrap complete task titles without ellipsis or clipped characters."""
    for size in range(27, 21, -1):
        face = font(size, bold=True)
        lines: list[str] = []
        for word in text.split():
            if face.getlength(word) > width:
                break
            if lines and face.getlength(lines[-1] + " " + word) <= width:
                lines[-1] += " " + word
            else:
                lines.append(word)
        else:
            if 1 <= len(lines) <= 2:
                return lines, face
    raise ValueError(f"Task title does not fit: {text}")


def main() -> None:
    selection_path = OUT / "selection.json"
    selection = json.loads(selection_path.read_text())
    entries = selection["tasks"]
    registry = {number: folder for number, _, folder in ALL_TASKS}
    assert list(sorted(registry)) == list(range(1, 101)), "Expected release IDs 1–100"
    assert len(entries) == 100 and [e["task_id"] for e in entries] == list(range(1, 101))
    for entry in entries:
        assert registry[entry["task_id"]] == entry["folder"], "Stale task binding"
        assert digest(ROOT / entry["image"]) == entry["image_sha256"], entry["image"]

    columns = rows = 10
    canvas_width, tile_width, picture_height, caption_height = 6400, 612, 344, 96
    gap, header, footer = 16, 196, 100
    tile_height = picture_height + caption_height
    grid_width = columns * tile_width + (columns - 1) * gap
    left = (canvas_width - grid_width) // 2
    grid_height = rows * tile_height + (rows - 1) * gap
    canvas = Image.new("RGB", (canvas_width, header + grid_height + footer), PAPER)
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((left, 46, left + 12, 117), fill=ACCENT)
    draw.text((left + 36, 44), "PersonaRobotBench", font=font(70, bold=True), fill=INK, anchor="lt")
    draw.text((left + 38, 130), "Same task. Different people.  /  The complete release task suite", font=font(26), fill=MUTED, anchor="lt")

    records = []
    total_personas = 0
    for index, entry in enumerate(entries):
        number, folder = entry["task_id"], entry["folder"]
        config = json.loads((ROOT / "tasks" / folder / "config/task.json").read_text())
        personas = json.loads((ROOT / "tasks" / folder / "config/personas.json").read_text())
        total_personas += len(personas)
        title = config.get("title", folder).replace("_", " ")
        title = re.sub(r"^Personalized\s+", "", title)
        title = title[:1].upper() + title[1:]
        lines, face = title_lines(title, tile_width - 32)
        x = left + (index % columns) * (tile_width + gap)
        y = header + (index // columns) * (tile_height + gap)
        draw.rectangle((x, y, x + tile_width - 1, y + tile_height - 1), fill="#ffffff", outline=LINE, width=1)
        draw.rectangle((x + 1, y + 1, x + tile_width - 2, y + picture_height - 1), fill="#e0e5db")
        source_path = ROOT / entry["image"]
        with Image.open(source_path) as original:
            source_size = original.size
            box = tuple(round(value * source_size[axis % 2]) for axis, value in enumerate(entry["crop_normalized"]))
            assert 0 <= box[0] < box[2] <= source_size[0] and 0 <= box[1] < box[3] <= source_size[1]
            cropped = original.convert("RGB").crop(box)
            tile = ImageOps.contain(cropped, (tile_width - 2, picture_height - 2), Image.Resampling.LANCZOS)
            canvas.paste(tile, (x + (tile_width - tile.width) // 2, y + (picture_height - tile.height) // 2))
            del cropped, tile
        # Labels belong to this overview; the original image files stay intact.
        number_width = 70
        draw.rounded_rectangle((x + 13, y + 12, x + 13 + number_width, y + 52), radius=5, fill="#f5f5ef")
        draw.text((x + 24, y + 20), f"{number:03}", font=font(25, bold=True), fill=INK, anchor="lt")
        for line_number, line in enumerate(lines):
            draw.text((x + 16, y + picture_height + 12 + line_number * 31), line, font=face, fill=INK, anchor="lt")
        draw.text((x + 17, y + picture_height + 75), f"{len(personas)} PERSONA CASES", font=font(17), fill=MUTED, anchor="lt")
        source_tag = "FURNISHED" if entry["background_kind"] == "furnished" else "NATIVE SCENE"
        tag_face = font(16)
        draw.text((x + tile_width - 17, y + picture_height + 75), source_tag, font=tag_face, fill=MUTED, anchor="rt")
        records.append({"task_id": number, "folder": folder, "title": config.get("title", folder),
                        "display_title": title, "persona_count": len(personas), "image": entry["image"],
                        "image_sha256": entry["image_sha256"], "renderer": entry["renderer"],
                        "background_kind": entry["background_kind"], "background_scene": entry["background_scene"],
                        "capture_manifest": entry["capture_manifest"], "crop_normalized": entry["crop_normalized"],
                        "crop_pixels": box, "source_resolution": source_size,
                        "tile_bounds": [x, y, tile_width, tile_height], "title_lines": lines,
                        "title_font_size": face.size, "notes": entry["notes"]})

    count_text = f"100 TASKS    /    {total_personas} PERSONA CASES"
    draw.text((canvas_width - left, 53), count_text, font=font(36, bold=True), fill=INK, anchor="rt")
    draw.text((canvas_width - left, 118), "01—100  ·  Unitree G1  ·  Static reference previews", font=font(24), fill=MUTED, anchor="rt")
    base_y = header + grid_height + 31
    draw.text((left, base_y), "85 furnished backgrounds  +  15 task-native scenes", font=font(23, bold=True), fill=INK, anchor="lt")
    renderers = " / ".join(dict.fromkeys(item["renderer"] for item in records))
    draw.text((canvas_width - left, base_y), f"{renderers}  ·  Historical captures included  ·  Not rollout results", font=font(21), fill=MUTED, anchor="rt")

    png, jpg = OUT / "overview.png", OUT / "overview.jpg"
    canvas.save(png, compress_level=6, dpi=(300, 300))
    preview = canvas.resize((3200, round(canvas.height / 2)), Image.Resampling.LANCZOS)
    preview.save(jpg, quality=93, subsampling=0, optimize=True, progressive=True)
    outputs = {path.name: {"resolution": size, "bytes": path.stat().st_size, "sha256": digest(path)}
               for path, size in ((png, canvas.size), (jpg, preview.size))}
    report = {"schema_version": 1, "scope": selection["scope"], "source_main": selection["source_main"],
              "task_count": 100, "persona_cases": total_personas, "columns": columns, "rows": rows,
              "background_counts": dict(Counter(item["background_kind"] for item in records)),
              "renderer_counts": dict(Counter(item["renderer"] for item in records)),
              "selection_sha256": digest(selection_path), "generator_sha256": digest(Path(__file__)),
              "operation": "Cropped/resized existing static previews into a numbered grid; no source images, scenes or task configurations changed.",
              "outputs": outputs, "tasks": records}
    (OUT / "manifest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({key: report[key] for key in ("task_count", "persona_cases", "background_counts", "renderer_counts", "outputs")}, indent=2))


if __name__ == "__main__":
    main()
