"""Compose captured native-context initial/persona frames on CPU, without rendering."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.task_registry import ALL_TASKS, resolve_task

DEFAULT_TASKS = (14, 25, 30, 33, 34, 51, 89)


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def assemble(number: int, folder: str) -> dict:
    task = ROOT / "tasks" / folder
    output = task / "previews"
    manifest_path = output / "context_capture_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("status") not in ("captured_pending_visual_review", "captured_reviewed"):
        raise ValueError("Capture cohort is incomplete: " + folder)
    config = json.loads((task / "config/task.json").read_text())
    personas = json.loads((task / "config/personas.json").read_text())
    layouts = ["initial", *personas]
    captures = manifest["captures"]
    if set(captures) != set(layouts):
        raise ValueError("Expected the initial scene and every persona: " + folder)
    images, sources = [], []
    try:
        for layout in layouts:
            record = captures[layout]
            source = ROOT / record["image"]
            if (record.get("status") != "captured" or record.get("physics_steps") != 0
                    or record.get("capture_backend") != "viewport_rgb_buffer"
                    or digest(source) != record["image_sha256"]):
                raise ValueError("Unverified paused viewport capture: " + str(source))
            with Image.open(source) as original:
                image = original.convert("RGB")
            if images and image.size != images[0].size:
                raise ValueError("Capture dimensions differ within task " + str(number))
            images.append(image)
            sources.append({"layout": layout, "image": record["image"], "image_sha256": record["image_sha256"],
                            "scene": record["scene"], "scene_sha256": record["scene_sha256"]})
        width, height = images[0].size
        gap, header, labels, footer = 12, 100, 52, 64
        canvas = Image.new("RGB", (width * len(images) + gap * (len(images) - 1), header + labels + height + footer), "#f2f4ee")
        draw = ImageDraw.Draw(canvas)
        font = lambda size, bold=False: ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)
        title = f"Task {number:03} · {config.get('title', folder)}"
        draw.text((24, 20), title, font=font(34, True), fill="#22372d", anchor="lt")
        draw.text((24, 65), "Native room context · shared initial scene and authored reference layouts", font=font(21), fill="#60715f", anchor="lt")
        for index, (layout, image) in enumerate(zip(layouts, images)):
            x = index * (width + gap)
            label = "Shared initial scene" if layout == "initial" else f"Persona {layout} · authored reference"
            draw.text((x + width / 2, header + 13), label, font=font(23, True), fill="#22372d", anchor="mt")
            canvas.paste(image, (x, header + labels))
        draw.text((24, header + labels + height + 20),
                  "Static Isaac Sim RTX captures · physics paused · authored references are not robot execution or completion evidence",
                  font=font(20), fill="#60715f", anchor="lt")
        target = output / "context_persona_comparison.jpg"
        canvas.save(target, quality=93, subsampling=0, optimize=True, progressive=True)
        result = {"schema_version": 1, "task_id": number, "folder": folder,
                  "scope": "Shared initial scene and authored persona reference captures; not robot execution",
                  "operation": "Captured RGB frames pasted without resizing or cropping; labels outside frames; JPEG encoding is lossy",
                  "source_capture_manifest": str(manifest_path.relative_to(ROOT)), "source_capture_manifest_sha256": digest(manifest_path),
                  "generator_sha256": digest(Path(__file__)), "sources": sources,
                  "image": str(target.relative_to(ROOT)), "image_sha256": digest(target), "resolution": list(canvas.size),
                  "visual_review_status": "pending"}
        (output / "context_comparison_manifest.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps({"task_id": number, "layouts": len(layouts), "image": result["image"], "resolution": result["resolution"]}))
        return result
    finally:
        for image in images:
            image.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", nargs="+", default=[str(n) for n in DEFAULT_TASKS])
    args = parser.parse_args()
    by_folder = {folder: number for number, _, folder in ALL_TASKS}
    folders = [resolve_task(value) for value in args.task]
    if len(set(folders)) != len(folders):
        parser.error("Duplicate tasks")
    for folder in folders:
        assemble(by_folder[folder], folder)


if __name__ == "__main__":
    main()
