"""Build compact overview sheets from verified Isaac Sim RGB captures."""
import hashlib
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.task_registry import NEW_TASKS
from scripts.repository_paths import repository_path

BASE_TASKS = [
    (1, "Shared desk", "shared_desk"), (2, "Glass organization", "glass_organization"),
    (3, "Lift table", "lift_table"), (4, "Travel packing", "travel_packing"),
    (5, "Coffee station", "coffee_station"), (6, "Kitchen organization", "kitchen_organization"),
    (7, "Shoe storage", "shoe_storage"), (8, "Laundry organization", "laundry_organization"),
    (9, "Dining table", "dining_table"), (10, "Bedside table", "bedside_table"),
    (11, "Mug handover", "mug_handover"), (12, "Living room", "living_room"),
]


def font(size):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def configured_tasks():
    tasks = []
    for number, _alias, folder in NEW_TASKS:
        title = json.loads((ROOT / "tasks" / folder / "config/task.json").read_text())["title"]
        tasks.append((number, title.replace("Personalized ", ""), folder))
    return tasks


def assemble(tasks, filename, heading):
    columns = 3
    card_w, card_h, margin, head, foot = 780, 357, 20, 92, 62
    rows = (len(tasks) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * card_w + (columns + 1) * margin,
                              head + rows * card_h + (rows + 1) * margin + foot), "#eef2f4")
    draw = ImageDraw.Draw(sheet)
    draw.text((sheet.width // 2, 20), heading, font=font(38), fill="#14233b", anchor="mt")
    draw.text((sheet.width // 2, 64),
              "One initial scene  ·  Persona-specific preferences and example outcomes",
              font=font(23), fill="#415773", anchor="mt")
    sources = []
    for index, (number, title, folder) in enumerate(tasks):
        row, col = divmod(index, columns)
        x = margin + col * (card_w + margin)
        y = head + margin + row * (card_h + margin)
        draw.rounded_rectangle((x, y, x + card_w, y + card_h), radius=14,
                               fill="white", outline="#cad4de", width=2)
        draw.text((x + 16, y + 15), f"Task {number}  ·  {title}", font=font(25), fill="#14233b")
        manifest = json.loads((ROOT / "tasks" / folder / "previews/isaac_capture_manifest.json").read_text())
        personas=tuple(json.loads((ROOT / "tasks" / folder / "config/personas.json").read_text()))
        keys=("initial",*personas)
        gap=10
        thumb_w=(card_w-32-gap*(len(keys)-1))//len(keys)
        for j, key in enumerate(keys):
            record = manifest["captures"][key]
            path = repository_path(record["image"], ROOT)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != record["image_sha256"]:
                raise RuntimeError("Capture hash mismatch: " + str(path))
            sources.append({"task": folder, "layout": key, "image": record["image"], "sha256": digest})
            with Image.open(path) as original:
                thumb = ImageOps.fit(original.convert("RGB"), (thumb_w, 250), method=Image.Resampling.LANCZOS)
            thumb_x=x+16+j*(thumb_w+gap)
            sheet.paste(thumb, (thumb_x, y + 57))
            draw.text((thumb_x+thumb_w/2, y + 318),
                      "Initial" if key=="initial" else f"User {key}",
                      font=font(19), fill="#415773", anchor="mt")
    draw.text((sheet.width // 2, sheet.height - 43),
              "Isaac Sim RTX captures · Source versions are recorded per task · Goals are authored examples, not robot rollouts",
              font=font(20), fill="#415773", anchor="mt")
    out = ROOT / "previews"
    out.mkdir(exist_ok=True)
    image = out / filename
    sheet.save(image, optimize=True)
    manifest = {
        "image": str(image.relative_to(ROOT)),
        "image_sha256": hashlib.sha256(image.read_bytes()).hexdigest(),
        "source": f"Contact sheet made from {len(tasks)} tasks' verified Isaac Sim RGB captures; thumbnails resized for display.",
        "sources": sources,
    }
    (out / filename.replace(".png", "_manifest.json")).write_text(json.dumps(manifest, indent=2) + "\n")
    print("Assembled", image.relative_to(ROOT), sheet.size)


def main():
    assemble(BASE_TASKS, "all_tasks.png", "PersonaRobotBench  ·  Original 12 tasks")
    new_tasks = configured_tasks()
    assemble(new_tasks, "new_tasks.png", "PersonaRobotBench  ·  Added task packages")


if __name__ == "__main__":
    main()
