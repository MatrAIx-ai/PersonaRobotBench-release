"""Create the published initial-scene overview from verified Isaac Sim images."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import textwrap

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.task_registry import EXPANSION_TASKS


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assemble(manifest_path):
    from PIL import Image, ImageDraw, ImageFont
    manifest_path = Path(manifest_path).resolve()
    manifest = json.loads(manifest_path.read_text())
    numbers = {folder: number for number, _, folder in EXPANSION_TASKS}
    jobs = [j for j in manifest["jobs"] if j["layout"] == "initial" and j["camera_name"] == "overview"
            and j["folder"] in numbers]
    if len(jobs) != len(numbers) or {j["folder"] for j in jobs} != set(numbers):
        raise ValueError("Expected one initial Overview capture for each expansion package")
    jobs.sort(key=lambda j: numbers[j["folder"]])
    font = ImageFont.truetype("DejaVuSans.ttf", 16)
    title = ImageFont.truetype("DejaVuSans-Bold.ttf", 22)
    width, height, margin, gutter = 360, 225, 20, 12
    sheet = Image.new("RGB", (4 * (width + gutter) - gutter + 2 * margin,
                              82 + math.ceil(len(jobs) / 4) * (height + 58 + gutter)), "#f3f5f7")
    draw = ImageDraw.Draw(sheet)
    draw.text((margin, 16), "Additional tasks · Shared initial scenes", font=title, fill="#17344f")
    draw.text((margin, 48), "Actual Isaac Sim 6 RTX captures · Physics paused", font=font, fill="#586978")
    sources = []
    for index, job in enumerate(jobs):
        path = manifest_path.parent / job["image"]
        if job["status"] != "captured" or digest(path) != job["image_sha256"]:
            raise ValueError("Unverified capture: " + job["id"])
        x, y = margin + index % 4 * (width + gutter), 82 + index // 4 * (height + 58 + gutter)
        with Image.open(path) as source:
            thumbnail = source.convert("RGB")
        thumbnail.thumbnail((width, height), Image.Resampling.LANCZOS)
        sheet.paste(thumbnail, (x, y))
        number = numbers[job["folder"]]
        label = f'{number} · {job["title"].removeprefix("Personalized ")}'
        draw.multiline_text((x, y + height + 7), "\n".join(textwrap.wrap(label, width=38)), font=font, fill="#17344f", spacing=3)
        sources.append({"task_id": number, "captured_task_id": job["task_id"], "package": job["folder"],
                        "image": str(path.relative_to(ROOT)), "image_sha256": job["image_sha256"],
                        "scene": job["scene"], "scene_sha256": job["scene_sha256"]})
    output = ROOT / "previews/expansion_tasks.png"
    output.parent.mkdir(exist_ok=True)
    sheet.save(output)
    report = {"scope": "Overview of verified initial static captures; no robot execution implied", "sources": sources,
              "output": str(output.relative_to(ROOT)), "output_sha256": digest(output),
              "capture_manifest": str(manifest_path.relative_to(ROOT)),
              "task_number_migration": "validation/task_number_migration.json"}
    (ROOT / "previews/expansion_tasks_manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    assemble(parser.parse_args().manifest)
