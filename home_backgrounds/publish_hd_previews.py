"""Publish reviewed 4K background renders and verify them without local outputs.

Use Python with Pillow installed; publication does not launch Isaac Sim. PNG captures
remain in ignored outputs; publication uses full-resolution JPEG quality 95,
4:4:4 sampling. Contact sheets are explicitly separate, resized derivatives.
"""
import argparse
from functools import lru_cache
import hashlib
import html
import json
import math
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from home_backgrounds.task_scope import BACKGROUND_TASKS, BACKGROUND_EXCLUSIONS
from home_backgrounds.capture_provenance import capture_hash_matches
from scripts.task_preview_docs import with_furnished_preview

OUT = ROOT / "home_backgrounds/previews/4k"
REPORT = ROOT / "validation/background_4k_publication_report.json"
RESOLUTION = (3840, 2160)
ENCODING = {"format": "JPEG", "quality": 95, "subsampling": 0,
            "chroma_sampling": "4:4:4", "progressive": True, "optimize": True,
            "resize": False,
            "operation": "Lossy JPEG encoding of the original RGB capture; no resizing, cropping, retouching or added pixels."}
TASK_LOCAL_NOTE = "Packages with independently maintained previews are outside this shared gallery; use the task index for their scene images. Open these packages without --home."


def native_render_settings(record):
    aa = record.get("anti_aliasing_settings", {})
    return (record.get("native_resolution_requested") is True
            and aa.get("/rtx-transient/dlssg/enabled") is False
            and ((record.get("renderer") == "PathTracing" and aa.get("/rtx/pathtracing/spp", 0) >= 64
                  and aa.get("/rtx/pathtracing/totalSpp", 0) >= 64)
                 or (record.get("renderer") == "RealTimePathTracing" and aa.get("/rtx/post/aa/op") in (0, 1, 2, 4))))


def verified_render_settings(record):
    aa = record.get("anti_aliasing_settings", {})
    return native_render_settings(record) or (
        record.get("renderer") == "RealTimePathTracing"
        and record.get("native_resolution_requested") is False
        and aa.get("/rtx/post/aa/op") == 3 and aa.get("/rtx/post/dlss/execMode") == 2
        and aa.get("/rtx-transient/dlssg/enabled") is False)


def reviewed_capture(record, image_sha256):
    """Bind a named visual review to the exact PNG pixels that were inspected."""
    review = record.get("visual_review", {})
    return (record.get("visual_review_status") == "reviewed"
            and review.get("reviewed_image_sha256") == image_sha256
            and bool(image_sha256)
            and all(isinstance(review.get(field), str) and review[field].strip()
                    for field in ("reviewer", "method", "findings")))


@lru_cache(maxsize=None)
def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def relative(path):
    return str(Path(path).resolve().relative_to(ROOT))


def repository_path(value):
    path = Path(value)
    result = (path if path.is_absolute() else ROOT / path).resolve()
    if not result.is_relative_to(ROOT):
        raise ValueError("Published source dependency is outside the repository: " + str(value))
    return result


def checked_hashes(values, kind):
    if not values:
        raise ValueError("Capture has no " + kind + " hashes")
    result = {}
    for name, expected in values.items():
        path = repository_path(name)
        if digest(path) != expected:
            raise ValueError("Stale " + kind + ": " + name)
        result[relative(path)] = expected
    return result


def load_reviewed(manifests):
    jobs = {}
    for path in manifests:
        path = path.resolve()
        manifest = json.loads(path.read_text())
        for job in manifest["jobs"]:
            if job["folder"] in BACKGROUND_EXCLUSIONS:
                raise ValueError(BACKGROUND_EXCLUSIONS[job["folder"]])
            if job.get("camera_name", "overview") != "overview":
                continue
            key = job["folder"], job["layout"]
            if key in jobs:
                raise ValueError("Duplicate capture: " + str(key))
            jobs[key] = job, manifest, path
    return jobs


def prepare(manifests):
    """Verify every capture before creating or updating any published artifact."""
    from PIL import Image

    jobs = load_reviewed(manifests)
    pending, packages = [], {}
    for number, alias, folder in BACKGROUND_TASKS:
        root = ROOT / "tasks" / folder
        config = json.loads((root / "config/task.json").read_text())
        personas = json.loads((root / "config/personas.json").read_text())
        layouts = ["initial", *personas]
        packages[folder] = {"task_id": number, "alias": alias, "title": config.get("title", folder.replace("_", " ").title()), "layouts": layouts}
        for layout in layouts:
            job, manifest, review = jobs[(folder, layout)]
            label = folder + "/" + layout
            if job.get("status") != "captured" or not reviewed_capture(job, job.get("image_sha256")):
                raise ValueError("Capture lacks a visual review of its current image: " + label)
            legacy_desk_id = folder == "shared_desk" and config["task_id"] == "shared_desk_personalization_v1"
            if job["task_id"] != number or (config["task_id"] != number and not legacy_desk_id):
                raise ValueError("Task numbering does not match the current registry: " + label)
            if (job.get("physics_steps") != 0 or
                    abs(job["timeline_after"] - job["timeline_before"]) > 1e-9):
                raise ValueError("Capture was not a static layout: " + label)
            if not verified_render_settings(job):
                raise ValueError("Capture lacks verified render settings: " + label)
            scene = repository_path(job["scene"])
            if scene != ROOT / "home_backgrounds" / f"{folder}_home_{layout}.usda":
                raise ValueError("Capture does not show the requested furnished scene: " + label)
            if digest(scene) != job["scene_sha256"]:
                raise ValueError("Furnished scene changed since capture: " + label)
            layers = checked_hashes(job["source_layer_hashes"], "source layer")
            textures = checked_hashes({**manifest.get("external_texture_hashes", {}),
                                       **job.get("external_texture_hashes", {})}, "external texture")
            source = (review.parent / job["image"]).resolve()
            if not source.is_relative_to(review.parent):
                raise ValueError("Capture is outside its review directory: " + label)
            if digest(source) != job["image_sha256"]:
                raise ValueError("Capture image hash changed: " + label)
            with Image.open(source) as image:
                if image.format != "PNG" or image.mode != "RGB" or image.size != RESOLUTION or list(image.size) != job["resolution"]:
                    raise ValueError("Expected a 3840×2160 RGB PNG capture: " + label)
                image.verify()
            destination = OUT / f"{folder}_{layout}.jpg"
            record = dict(job)
            record.update({"scene": relative(scene), "source_layer_hashes": layers,
                           "external_texture_hashes": textures, "image": relative(destination),
                           "runtime": job.get("runtime", manifest.get("runtime", {})), "encoding": ENCODING,
                           "texture_provenance": job.get("texture_provenance", manifest.get("texture_provenance", {})),
                           "native_resolution": job.get("native_resolution", manifest.get("native_resolution", {})),
                           "source_png": {"image": relative(source), "image_sha256": job["image_sha256"],
                                          "resolution": list(RESOLUTION), "availability": "Local ignored render output"},
                           "review_manifest": {"path": relative(review), "sha256": digest(review)}})
            record.pop("image_sha256", None)
            pending.append((source, destination, record))
    expected = {(folder, layout) for folder, package in packages.items() for layout in package["layouts"]}
    if set(jobs) != expected:
        raise ValueError(f"Review captures do not exactly match the {len(BACKGROUND_TASKS)} in-scope furnished tasks and their configured layouts")
    return pending, packages


def font(size):
    from PIL import ImageFont
    for name in ("DejaVuSans.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def contact_sheet(items, destination, *, columns, width):
    from PIL import Image, ImageDraw

    height = width * 9 // 16
    label_height, heading = 60, 85
    sheet = Image.new("RGB", (columns * width, heading + math.ceil(len(items) / columns) * (height + label_height)), "#f1f3f4")
    draw = ImageDraw.Draw(sheet)
    draw.text((22, 15), "PersonaRobotBench · Furnished initial scenes", fill="#18222d", font=font(27))
    draw.text((22, 49), "Resized overview · Full 3840 × 2160 images linked in the gallery", fill="#435567", font=font(19))
    for index, (folder, package) in enumerate(items):
        x, y = index % columns * width, heading + index // columns * (height + label_height)
        with Image.open(OUT / f"{folder}_initial.jpg") as image:
            sheet.paste(image.resize((width, height), Image.Resampling.LANCZOS), (x, y))
        title = f"{package['task_id']} · {package['title']}"
        label_font = font(18 if width < 400 else 22)
        while draw.textlength(title, font=label_font) > width - 20:
            title = title[:-2] + "…"
        draw.text((x + 10, y + height + 15), title, fill="#18222d", font=label_font)
    sheet.save(destination, quality=95, subsampling=0, optimize=True, progressive=True)
    return {"path": relative(destination), "sha256": digest(destination), "resolution": list(sheet.size),
            "operation": "Published 4K initial images resized with Lanczos into a labeled contact sheet; original full-size images retained separately.",
            "packages": [folder for folder, _ in items]}


def gallery(packages, rendering_note):
    items = list(packages.items())
    artifacts = [contact_sheet(items, OUT / "overview.jpg", columns=6, width=320)]
    for index, start in enumerate(range(0, len(items), 16), 1):
        artifacts.append(contact_sheet(items[start:start + 16], OUT / f"contact_sheet_{index:02}.jpg", columns=4, width=640))
    historical = ""
    if (OUT / "historical_manifest_before_industrial_revision.json").is_file():
        historical = "The [pre-revision manifest](historical_manifest_before_industrial_revision.json) preserves the original 104-package capture record. The old Task 83–87 images remain historical; their removed background scene paths do not describe the current packages. Retained individual images have unchanged pixels and source records."
    cards, rows = [], []
    for folder, package in items:
        title = f"{package['task_id']} · {package['title']}"
        images = []
        links = []
        for layout in package["layouts"]:
            name = f"{folder}_{layout}.jpg"
            label = "Initial" if layout == "initial" else "Persona " + layout
            images.append(f'<figure><a href="{name}"><img loading="lazy" src="{name}" width="3840" height="2160" alt="{html.escape(title + ': ' + label)}"></a><figcaption>{label}</figcaption></figure>')
            links.append(f"[{label}]({name})")
        cards.append(f'<section id="{folder}" data-search="{html.escape(title.lower(), quote=True)}"><h2>{html.escape(title)}</h2><div class="layouts">{"".join(images)}</div><a href="../../../tasks/{folder}/README.md">Task details</a></section>')
        rows.append(f"| [{title}](../../../tasks/{folder}/README.md) | {' · '.join(links)} |")
    content = '''<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>PersonaRobotBench · 4K furnished scenes</title>
<style>body{margin:0 auto;padding:28px;max-width:1800px;background:#eef1f4;color:#19242e;font:16px system-ui}a{color:#145c91}header{margin-bottom:28px}input{font:inherit;padding:12px;width:min(92%,600px);border:1px solid #aeb8c0;border-radius:8px}section{background:white;padding:20px;border-radius:12px;margin:24px 0}.layouts{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:16px}figure{margin:0}img{width:100%;height:auto;border-radius:6px}figcaption{padding:8px 0;color:#435567}[hidden]{display:none}</style>
<header><h1>Furnished task scenes in 4K</h1><p>''' + str(len(packages)) + ''' furnished tasks · Initial and persona reference layouts · 3840 × 2160 Isaac Sim RTX renders.</p><p>''' + html.escape(TASK_LOCAL_NOTE) + ''' <a href="../../../docs/tasks.md">All task previews</a>.</p><p>Click any image for full resolution. JPEG quality 95, 4:4:4; no resizing of individual views. These static reference layouts do not establish robot execution.</p><p>''' + html.escape(rendering_note) + '''</p><p><a href="manifest.json">Capture and encoding provenance</a> · <a href="README.md">Task index</a></p><input id="search" type="search" placeholder="Find a task by number or name" aria-label="Find a task"></header>
''' + "\n".join(cards) + '''
<script>document.getElementById('search').addEventListener('input',function(){const term=this.value.trim().toLowerCase();for(const section of document.querySelectorAll('section'))section.hidden=!section.dataset.search.includes(term)});</script></html>
'''
    if historical:
        content = content.replace("<input id=", '<p><a href="historical_manifest_before_industrial_revision.json">Pre-revision capture manifest</a>: original 104-package record. Removed Task 83–87 backgrounds are historical; retained individual images and source records are unchanged.</p><input id=')
    path = OUT / "index.html"
    path.write_text(content)
    artifacts.append({"path": relative(path), "sha256": digest(path), "kind": "HTML gallery"})
    sheet_links = " · ".join(f"[Group {i}](contact_sheet_{i:02}.jpg)" for i in range(1, math.ceil(len(items) / 16) + 1))
    index = "\n".join([
        "# Furnished scenes in 4K", "", f"{len(packages)} task packages in the shared background scope, with full-resolution initial and persona reference images.", "",
        TASK_LOCAL_NOTE + " [All task previews](../../../docs/tasks.md).", "",
        "![All furnished initial scenes](overview.jpg)", "", sheet_links, "",
        "[Interactive local gallery](index.html) · [Capture provenance](manifest.json) · [Publication checks](../../../validation/background_4k_publication_report.json)", "",
        "Individual images are 3840 × 2160 JPEGs encoded at quality 95 with 4:4:4 sampling, without resizing. Contact sheets are labeled, resized derivatives. Original PNG captures remain in ignored local render output. Persona layouts are direct reference placements, not robot execution.", "",
        rendering_note, "", historical, "",
        "| Task | Full-resolution views |", "|---|---|", *rows, "",
    ])
    path = OUT / "README.md"
    path.write_text(index)
    artifacts.append({"path": relative(path), "sha256": digest(path), "kind": "Markdown gallery index"})
    return artifacts


def update_docs(packages, image_count, rendering_note):
    for folder in packages:
        if folder in BACKGROUND_EXCLUSIONS:
            raise ValueError(BACKGROUND_EXCLUSIONS[folder])
    for folder in packages:
        path = ROOT / "tasks" / folder / "README.md"
        path.write_text(with_furnished_preview(path.read_text(), path.parent))
    path = ROOT / "README.md"
    section = f'''## Furnished backgrounds in 4K

**{len(packages)} task packages** · **{image_count} initial and persona views** · **3840 × 2160**. Browse the [4K background gallery](home_backgrounds/previews/4k/README.md).

![Furnished initial scenes in the shared background scope](home_backgrounds/previews/4k/overview.jpg)

Authored reference layouts illustrate task configurations; they do not establish robot execution. See the [background package](home_backgrounds/README.md) for supported tasks, usage, and capture details.

<details>
<summary>More reference previews</summary>

[Original scene comparisons](previews/all_tasks.png) · [Additional task comparisons](previews/new_tasks.png) · [Tasks 95–107](previews/expansion_tasks.png)

</details>

'''
    text, count = re.subn(r"(?ms)^## Furnished (?:home views|backgrounds in 4K)\n.*?(?=^## |\Z)", section, path.read_text())
    if count != 1:
        raise ValueError("Expected one furnished background section in README.md")
    # Keep earlier original-scene and historical-background sets accessible;
    # the single embedded overview should show the current delivered rooms.
    text = re.sub(r"!\[[^\]]*\]\(previews/expansion_tasks\.png\)",
                  "[Original-scene initial views for tasks 95–107](previews/expansion_tasks.png)", text)
    text = re.sub(r"!\[[^\]]*\]\(home_backgrounds/previews/all_tasks_home\.png\)",
                  "[Historical furnished initial and User A/B views for the original twelve tasks](home_backgrounds/previews/all_tasks_home.png)", text)
    text = text.replace("The overview above and its [source manifest](previews/expansion_tasks_manifest.json)",
                        "The original-scene overview and its [source manifest](previews/expansion_tasks_manifest.json)")
    text = text.replace("The overview below shows the original twelve tasks' furnished common initial scenes and different example outcomes for User A and User B.",
                        "The historical furnished overview links the original twelve tasks' common initial scenes and example outcomes for User A and User B. These images predate the current 4K backgrounds.")
    path.write_text(text)
    home = f'''# Furnished task backgrounds

The **{len(packages)} packages in this shared background scope** have furnished initial and configured persona layers. The original task scenes are composed underneath visual room scenery appropriate to a home, office, studio, service area or workshop. Added furnishings are visual only; task objects and physics remain in their original layers.

Tasks 82–87 use independently maintained industrial worksites and task-local previews. Open these tasks without `--home`; [task_scope.py](task_scope.py) records the exclusions. [Task 87, painter speaker volume](../tasks/painter_speaker_volume/README.md), was previously numbered 108 and replaces the retired fastener-sorting task.

![All furnished initial scenes](previews/4k/overview.jpg)

The [4K gallery and task index](previews/4k/README.md) links all **{image_count} 3840 × 2160 images**. Open the [HTML gallery](previews/4k/index.html) locally for search and side-by-side persona views. Each covered package README also embeds its initial background preview.

## Open a furnished task

From the repository root:

```bash
bash open_task.sh --task 13 --home
bash open_task.sh --task 46 --home --scene B
bash open_task.sh --task 96 --home --scene C
bash run_task.sh --task 100 --home --persona A --mode inspect
```

The furnished viewer accepts any task number or alias covered by this package. Each `<folder>_home_initial.usda` or `<folder>_home_<persona>.usda` includes the matching original task layout and robot. `--home` also works with `run_task.sh` for policy rollouts. Static preview images show authored initial/reference layouts; they do not establish successful physical task execution.

## Resolution and provenance

Individual published views are encoded from actual Isaac Sim RTX RGB captures as JPEG quality 95 with 4:4:4 sampling, without resizing, cropping or retouching. JPEG encoding is lossy. Original lossless PNGs remain in ignored local `outputs/background_4k_review/` directories. The [publication manifest](previews/4k/manifest.json) records original and published image hashes, renderer and camera settings, reviewed source layers, external texture hashes, and the encoding operation. Labeled overview/contact sheets are explicitly resized derivatives.

{rendering_note}

Floor, wood and stone surfaces use 4K PBR maps; the window image is 8K and HDR lighting is 4K. The upgraded assets are listed in [hd_texture_sources.json](hd_texture_sources.json), including their original licenses and resolutions. Wall paint uses procedural solid colors. Retained older assets are recorded separately in [texture_sources.json](texture_sources.json). Texture quality and output image dimensions are recorded independently.

## Rebuild and validate

The original builders are `build_home_rooms.py`, `build_kitchen_home.py`, `make_home_layouts.py` and `build_new_task_rooms.py`. `build_missing_backgrounds.py` covers the remaining in-scope packages; `upgrade_background_materials.py` applies the shared HD materials. Rendering and publication are separate so only visually reviewed captures become published previews.

```bash
bash scripts/usd_python.sh home_backgrounds/validate_backgrounds.py
bash scripts/isaac_python.sh home_backgrounds/render_backgrounds.py
python3 home_backgrounds/publish_hd_previews.py --manifest outputs/background_4k_review/<run>/manifest.json
python3 home_backgrounds/publish_hd_previews.py --check
```

Publication and publication checks require Python with Pillow; they do not launch Isaac Sim or require a GPU.

The render command processes all tasks in this background scope sequentially, starting a fresh Isaac Sim process for each task's 3–4 layouts. Images, child logs/checkpoints, and an aggregate manifest are kept beneath one unique output directory. A one-task command such as `--task 98` runs that package directly; `--layout initial` or a configured persona selects individual views for a retry. Capturing never marks a view visually reviewed, and publication requires the completed visual review. `--dry-run` writes a complete plan without launching the simulator.

The default backend copies the viewport's RGB buffer after at least 30 render warmup frames. Grid, axes, selection highlights and HUD overlays are hidden, and the timeline remains paused. Each image records its actual backend and renderer settings; `--capture-backend replicator` retains the alternate Replicator path for reproducing earlier captures.

The [background composition and clearance report](../validation/home_backgrounds_report.json) checks the delivered scene layers. Publication validates all source-image, scene, composed-layer and texture hashes before writing files. The [publication report](../validation/background_4k_publication_report.json) can be regenerated from a clone without local capture outputs. It checks all image dimensions/hashes, source dependencies, package coverage, and README/gallery links.

## Historical previews

Older images remain available for comparison: [original twelve furnished layouts](previews/all_tasks_home.png), [original initial contact sheet](previews/all_twelve_home_contact_sheet.png), [original capture record](previews/all_twelve_render_manifest.json), and [tasks 46–65 capture record](previews/new_tasks_home_manifest.json). These predate the upgraded backgrounds and 4K capture set; use the current gallery above for the delivered backgrounds.
'''
    (ROOT / "home_backgrounds/README.md").write_text(home)


def publish(manifests):
    from PIL import Image

    pending, packages = prepare(manifests)
    OUT.mkdir(parents=True, exist_ok=True)
    records = []
    for source, destination, record in pending:
        with Image.open(source) as image:
            image.save(destination, "JPEG", quality=95, subsampling=0, progressive=True, optimize=True)
        record["image_sha256"] = digest(destination)
        records.append(record)
    native_count = sum(native_render_settings(record) for record in records)
    rendering_note = ("Renderer settings are recorded per image. " +
                      ("DLSS Quality reconstructs the 4K output inside the renderer for "
                       f"{len(records) - native_count} views; these are not native-resolution ray samples. "
                       if native_count < len(records) else "All views use native-resolution rendering. ") +
                      "Published individual images are not resized after capture.")
    manifest = {"schema_version": 1, "path_base": "repository root", "package_count": len(packages),
                "capture_count": len(records), "resolution": list(RESOLUTION), "encoding": ENCODING,
                "scope": "Reviewed static furnished initial and persona reference layouts; no robot execution claim",
                "background_exclusions": BACKGROUND_EXCLUSIONS,
                "rendering_summary": {"native_resolution_views": native_count, "dlss_quality_views": len(records) - native_count, "note": rendering_note},
                "packages": packages, "images": records, "artifacts": gallery(packages, rendering_note)}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    update_docs(packages, len(records), rendering_note)
    digest.cache_clear()


def validate():
    from PIL import Image, JpegImagePlugin

    manifest = json.loads((OUT / "manifest.json").read_text())
    checks = {}

    @lru_cache(maxsize=None)
    def source_matches(path, expected):
        path = repository_path(path)
        if path.is_file() and digest(path) == expected:
            return True
        return ("task_directory_relocation" in manifest
                and capture_hash_matches(path, expected))

    def check(name, value):
        checks[name] = bool(value)

    expected = {}
    for number, _, folder in BACKGROUND_TASKS:
        expected[folder] = (number, ["initial", *json.loads((ROOT / "tasks" / folder / "config/personas.json").read_text())])
    check("all_in_scope_background_packages", set(manifest["packages"]) == set(expected))
    check("background_exclusions_recorded", manifest.get("background_exclusions") == BACKGROUND_EXCLUSIONS)
    check("published_package_count", manifest["package_count"] == len(expected))
    records = {(record["folder"], record["layout"]): record for record in manifest["images"]}
    expected_keys = {(folder, layout) for folder, (_, layouts) in expected.items() for layout in layouts}
    check("complete_layout_coverage", set(records) == expected_keys)
    check("no_duplicate_images", len(records) == len(manifest["images"]) == manifest["capture_count"])
    check("4k_encoding", manifest["resolution"] == list(RESOLUTION) and manifest["encoding"] == ENCODING)
    if "task_directory_relocation" in manifest:
        relocation = manifest["task_directory_relocation"]
        path = repository_path(relocation["manifest"])
        check("task_directory_relocation_manifest", path.is_file() and digest(path) == relocation["sha256"])
    html_text = (OUT / "index.html").read_text()
    markdown = (OUT / "README.md").read_text()
    for folder, (number, layouts) in expected.items():
        readme = (ROOT / "tasks" / folder / "README.md").read_text()
        check(folder + "/initial_preview_embedded", f"](../../home_backgrounds/previews/4k/{folder}_initial.jpg)" in readme)
        check(folder + "/managed_preview_once", readme.count("<!-- furnished-preview:start -->") == 1)
        check(folder + "/provenance_link", "](../../home_backgrounds/previews/4k/manifest.json)" in readme)
        check(folder + "/gallery_anchor", f'id="{folder}"' in html_text)
        for layout in layouts:
            name = folder + "/" + layout
            record = records.get((folder, layout))
            if record is None:
                check(name + "/present", False)
                continue
            path = repository_path(record["image"])
            check(name + "/task_id", record["task_id"] == number)
            check(name + "/published_hash", path.is_file() and digest(path) == record["image_sha256"])
            with Image.open(path) as image:
                check(name + "/4k_jpeg", image.format == "JPEG" and image.mode == "RGB" and image.size == RESOLUTION and record["resolution"] == list(RESOLUTION))
                check(name + "/full_chroma_sampling", JpegImagePlugin.get_sampling(image) == 0)
            scene = repository_path(record["scene"])
            check(name + "/scene_hash", source_matches(scene, record["scene_sha256"]))
            for field in ("source_layer_hashes", "external_texture_hashes"):
                hashes = record.get(field, {})
                check(name + "/" + field, bool(hashes) and all(source_matches(p, h) for p, h in hashes.items()))
            check(name + "/reviewed_static", record["visual_review_status"] == "reviewed" and record["physics_steps"] == 0 and abs(record["timeline_after"] - record["timeline_before"]) < 1e-9)
            check(name + "/review_matches_source_png", reviewed_capture(record, record["source_png"]["image_sha256"]))
            check(name + "/render_settings_recorded", verified_render_settings(record))
            check(name + "/source_png_recorded", bool(re.fullmatch(r"[0-9a-f]{64}", record["source_png"]["image_sha256"])) and record["source_png"]["resolution"] == list(RESOLUTION))
            check(name + "/encoding_recorded", record["encoding"] == ENCODING)
            check(name + "/readme_link", f"](../../home_backgrounds/previews/4k/{path.name})" in readme)
            check(name + "/gallery_links", f'href="{path.name}"' in html_text and f"]({path.name})" in markdown)
    for index, artifact in enumerate(manifest["artifacts"]):
        path = repository_path(artifact["path"])
        check(f"gallery_artifact_{index}/hash", path.is_file() and digest(path) == artifact["sha256"])
    check("root_gallery_link", "](home_backgrounds/previews/4k/README.md)" in (ROOT / "README.md").read_text())
    check("background_gallery_link", "](previews/4k/README.md)" in (ROOT / "home_backgrounds/README.md").read_text())
    failed = [name for name, passed in checks.items() if not passed]
    report = {"scope": manifest["scope"], "package_count": len(expected), "captured_images": len(records),
              "resolution": list(RESOLUTION), "manifest": relative(OUT / "manifest.json"),
              "manifest_sha256": digest(OUT / "manifest.json"), "passed": len(checks) - len(failed),
              "failed": failed, "checks": checks}
    if "task_directory_relocation" in manifest:
        report["task_directory_relocation"] = manifest["task_directory_relocation"]
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2) + "\n")
    print(f"4K backgrounds: {len(expected)} packages, {len(records)} images; {report['passed']} checks passed, {len(failed)} failed")
    if failed:
        raise AssertionError("Failed publication checks: " + ", ".join(failed))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", nargs="+", type=Path, help="Reviewed capture manifests covering every task/layout in the shared background scope")
    parser.add_argument("--check", action="store_true", help="Verify tracked publication artifacts without local original captures")
    args = parser.parse_args()
    if not args.check and not args.manifest:
        parser.error("--manifest is required for publication")
    if not args.check:
        publish(args.manifest)
    validate()


if __name__ == "__main__":
    main()
