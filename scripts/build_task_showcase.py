"""Assemble the README showcase from published scene renders; no simulator needed."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.task_registry import ALL_TASKS

OUTPUT = ROOT / "previews/showcase"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fitted_font(text: str, size: int, width: int, *, bold: bool = False):
    face = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    while size >= 20:
        font = ImageFont.truetype(face, size)
        if font.getlength(text) <= width:
            return font
        size -= 1
    raise ValueError(f"Caption is too long: {text}")


def main() -> None:
    selection = OUTPUT / "selection.json"
    entries = json.loads(selection.read_text())["tasks"]
    registry = {number: folder for number, _, folder in ALL_TASKS}
    if len(entries) != 20 or len({entry["task_id"] for entry in entries}) != 20:
        raise ValueError("The showcase must contain 20 distinct tasks")

    columns, margin, gap = 4, 32, 16
    width, picture_height, caption_height = 772, 434, 98
    height = picture_height + caption_height
    canvas = Image.new("RGB", (3200, margin * 2 + height * 5 + gap * 4), "#eef2f5")
    draw = ImageDraw.Draw(canvas)
    records, table = [], []
    for index, entry in enumerate(entries):
        number, folder = entry["task_id"], entry["folder"]
        if registry.get(number) != folder or entry["layout"] != "initial":
            raise ValueError(f"Invalid task binding or layout: {entry}")
        source = ROOT / entry["image"]
        if entry.get("capture_manifest"):
            capture = json.loads((ROOT / entry["capture_manifest"]).read_text())["captures"]["initial"]
            if capture["image_sha256"] != digest(source) or capture["task_id"] != number:
                raise ValueError(f"Capture provenance does not match the selected image: {entry}")
        left, top, right, bottom = entry["crop_normalized"]
        if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
            raise ValueError(f"Invalid crop: {entry}")
        with Image.open(source) as image:
            original_size = image.size
            crop = tuple(round(value * original_size[axis % 2]) for axis, value in enumerate((left, top, right, bottom)))
            tile = ImageOps.contain(image.convert("RGB").crop(crop), (width, picture_height), Image.Resampling.LANCZOS)

        x = margin + (index % columns) * (width + gap)
        y = margin + (index // columns) * (height + gap)
        draw.rectangle((x, y, x + width - 1, y + height - 1), fill="#ffffff")
        draw.rectangle((x, y, x + width - 1, y + picture_height - 1), fill="#e4e9ed")
        canvas.paste(tile, (x + (width - tile.width) // 2, y + (picture_height - tile.height) // 2))
        title = f"{number:02d}  {entry['title']}"
        draw.text((x + 16, y + picture_height + 7), title, fill="#152b40", font=fitted_font(title, 41, width - 32, bold=True))
        caption = entry["persona_contrast"]
        draw.text((x + 16, y + picture_height + 55), caption, fill="#476075", font=fitted_font(caption, 34, width - 32))
        renderer = entry.get("renderer", "Isaac Sim")
        records.append({**entry, "renderer": renderer, "source_resolution": original_size, "source_sha256": digest(source), "crop_pixels": crop, "tile_bounds": [x, y, width, height]})
        table.append(f"| {number} | [{entry['title']}](../../tasks/{folder}/README.md) | {caption} | [{renderer} initial render](../../{entry['image']}) · [Persona configuration](../../tasks/{folder}/config/personas.json) |")

    output = OUTPUT / "task_diversity.jpg"
    canvas.save(output, quality=93, subsampling=0, optimize=True)
    report = {
        "schema_version": 1,
        "scope": "Cropped/resized published initial-scene renders; the source renderer is recorded per task. Captions summarize authored preferences, not executed behavior.",
        "selection_sha256": digest(selection),
        "builder_sha256": digest(Path(__file__)),
        "output": str(output.relative_to(ROOT)),
        "resolution": canvas.size,
        "output_sha256": digest(output),
        "tasks": records,
    }
    (OUTPUT / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    (OUTPUT / "README.md").write_text(
        "# Twenty tasks from PersonaRobotBench\n\n"
        "A selection spanning organization, food, assistance, music, tabletop interactions and worksites. Each tile shows a rendered **initial scene** and a short description of how its persona cases differ. The source table identifies the renderer used. The captions describe task requirements; static renders do not demonstrate robot completion. A/B/C are task-local cases.\n\n"
        "[Full-size image](task_diversity.jpg) · [All tasks](../../docs/tasks.md) · [Source and crop manifest](manifest.json)\n\n"
        "![Twenty tasks with different persona configurations](task_diversity.jpg)\n\n"
        "| ID | Task | Example persona differences | Source files |\n|---:|---|---|---|\n"
        + "\n".join(table)
        + "\n\n## Rebuild\n\n"
        "Run `python3 scripts/build_task_showcase.py` from the repository root with Pillow and the DejaVu Sans fonts installed. The [selection](selection.json) controls the 20 tasks, captions and crops. No new simulator capture is performed; source images and task packages are left unchanged. The manifest records source hashes, crop rectangles and output dimensions.\n\n"
        "The furnished captures originate from the [4K gallery](../../home_backgrounds/previews/4k/README.md); other captures use the task-local previews linked in the table above. Crops focus the task workspace, and all tiles preserve the source aspect ratio without stretching.\n"
    )
    print(json.dumps({"tasks": len(records), "image": str(output.relative_to(ROOT)), "resolution": canvas.size, "bytes": output.stat().st_size}, indent=2))


if __name__ == "__main__":
    main()
