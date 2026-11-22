"""Publish reviewed Isaac Sim captures in task packages using task 1's format.

This copies original RGB files; it does not render or alter any USD stage.
Use --check on a fresh clone to validate published files without local outputs.
"""
import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.task_registry import DOCUMENT_TASKS, EXPANSION_TASKS, resolve_task
from scripts.repository_paths import repository_path as relocated_path
from scripts.task_number_migration import RECORD as MIGRATION_RECORD, captured_layer_matches

TASKS = sorted(DOCUMENT_TASKS + EXPANSION_TASKS)
DEFAULT_MANIFESTS = [ROOT / "outputs/isaac6_visual_review/review-20261004/manifest.json",
                     ROOT / "outputs/expansion_visual_review/review-20261004/manifest.json"]


@lru_cache(maxsize=None)
def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def repository_path(relative):
    path = relocated_path(relative, ROOT).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError("Capture dependency is outside this repository: " + str(relative))
    return path


def captured_hash_matches(relative, expected):
    path = repository_path(relative)
    return captured_layer_matches(path, expected, current_sha256=digest(path))


def select_tasks(selectors):
    if not selectors:
        return TASKS
    folders = {resolve_task(value) for value in selectors}
    if folders - {folder for _, _, folder in TASKS}:
        raise ValueError("This publisher covers the retained document and expansion packages")
    return [entry for entry in TASKS if entry[2] in folders]


def reviewed_jobs(manifests):
    jobs = {}
    for manifest_path in manifests:
        manifest_path = Path(manifest_path).resolve()
        manifest = json.loads(manifest_path.read_text())
        for job in manifest["jobs"]:
            if job["camera_name"] != "overview":
                continue
            key = job["folder"], job["layout"]
            if key in jobs:
                raise ValueError("Duplicate reviewed capture: " + str(key))
            jobs[key] = (job, manifest, manifest_path)
    return jobs


def publish(tasks, manifests):
    from PIL import Image
    from scripts.assemble_isaac_previews import main as assemble
    from scripts.task_preview_docs import with_task_previews

    jobs = reviewed_jobs(manifests)
    originals = {}
    pending = []
    for number, _, folder in tasks:
        root = ROOT / "tasks" / folder
        personas = json.loads((root / "config/personas.json").read_text())
        captures = {}
        for layout in ("initial", *personas):
            job, review, review_path = jobs[(folder, layout)]
            if job["status"] != "captured" or job.get("visual_review_status") != "reviewed":
                raise ValueError("Capture has not been visually reviewed: " + job["id"])
            image_path = (review_path.parent / job["image"]).resolve()
            if not image_path.is_relative_to(review_path.parent):
                raise ValueError("Image is outside its capture directory")
            if digest(image_path) != job["image_sha256"] or not captured_hash_matches(job["scene"], job["scene_sha256"]):
                raise ValueError("Stale capture/image hash: " + job["id"])
            raw = job
            runtime = review["runtime"]
            if not job.get("source_layer_hashes"):
                source = repository_path(job["source_capture_manifest"])
                expected = job.get("source_capture_manifest_sha256")
                if expected and digest(source) != expected:
                    raise ValueError("Changed source capture manifest: " + str(source))
                if source not in originals:
                    originals[source] = json.loads(source.read_text())
                source_record = originals[source]
                raw = next(record for record in source_record["jobs"] if record["id"] == job["id"])
                runtime = source_record["runtime"]
                if raw["image_sha256"] != job["image_sha256"] or raw["scene_sha256"] != job["scene_sha256"]:
                    raise ValueError("Review and raw capture disagree: " + job["id"])
            for path, expected in raw["source_layer_hashes"].items():
                if not captured_hash_matches(path, expected):
                    raise ValueError("Changed composed layer: " + path)
            with Image.open(image_path) as image:
                if list(image.size) != job["resolution"] or image.mode != "RGB":
                    raise ValueError("Unexpected image format: " + job["id"])
            filename = "isaac_initial.png" if layout == "initial" else "isaac_goal_" + layout + ".png"
            destination = root / "previews" / filename
            pending.append((image_path, destination))
            captures[layout] = {
                "scene": job["scene"], "scene_sha256": job["scene_sha256"],
                "image": str(destination.relative_to(ROOT)), "image_sha256": job["image_sha256"],
                "resolution": job["resolution"], "renderer": "Isaac Sim " + runtime["version"] + " " + job["renderer"],
                "rt_subframes": job["rt_subframes"], "camera": job["camera"],
                "camera_settings": raw["camera_settings"], "source_layer_hashes": raw["source_layer_hashes"],
                "physics_warmup_steps": 0, "physics_steps": job["physics_steps"],
                "timeline_delta_seconds": job["timeline_after"] - job["timeline_before"],
                "layout_scope": "shared initial scene" if layout == "initial" else "directly authored reference layout; not robot execution",
                "visual_review_status": "reviewed", "visual_review_notes": job.get("visual_review_notes", ""),
                "provenance": {"review_manifest": str(review_path.relative_to(ROOT)),
                               "review_manifest_sha256": digest(review_path), "source_image": str(image_path.relative_to(ROOT)),
                               "publication_operation": "Original PNG copied byte-for-byte; no pixel changes."},
            }
        manifest = {"schema_version": 2, "task_id": number,
                         "capture_source": "Reviewed Isaac Sim RTX RGB annotator captures of the delivered USD scenes",
                         "path_base": "repository root", "captures": captures,
                         "visual_review_report": review.get("visual_review_report",
                             "validation/isaac6_visual_review_report.json" if number <= 87 else "validation/expansion_visual_review_report.json")}
        if job["task_id"] != number:
            manifest.update({"captured_task_id": job["task_id"],
                             "task_number_migration": MIGRATION_RECORD})
        pending.append((manifest, root / "previews/isaac_capture_manifest.json"))
    # Validate the entire requested batch before publishing any of its files.
    for source, destination in pending:
        destination.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(source, dict):
            destination.write_text(json.dumps(source, indent=2) + "\n")
        else:
            shutil.copyfile(source, destination)
    assemble({folder for _, _, folder in tasks})
    for _, _, folder in tasks:
        path = ROOT / "tasks" / folder / "README.md"
        path.write_text(with_task_previews(path.read_text(), path.parent))
    digest.cache_clear()


def validate(tasks):
    from PIL import Image, ImageChops
    checks, packages = {}, {}

    def check(name, value):
        checks[name] = bool(value)

    for number, _, folder in tasks:
        root = ROOT / "tasks" / folder
        manifest = json.loads((root / "previews/isaac_capture_manifest.json").read_text())
        config = json.loads((root / "config/task.json").read_text())
        personas = json.loads((root / "config/personas.json").read_text())
        layouts = ["initial", *personas]
        readme = (root / "README.md").read_text()
        check(folder + "/public_task_id", manifest["task_id"] == config["task_id"] == number)
        check(folder + "/complete_layout_set", list(manifest["captures"]) == layouts)
        check(folder + "/initial_embedded", "![Initial scene rendered in Isaac Sim](previews/isaac_initial.png)" in readme)
        check(folder + "/comparison_link", "](previews/isaac_persona_comparison.png)" in readme)
        comparison = repository_path(manifest["comparison"]["image"])
        check(folder + "/comparison_hash", digest(comparison) == manifest["comparison"]["image_sha256"])
        with Image.open(comparison) as sheet:
            width, height = manifest["captures"]["initial"]["resolution"]
            check(folder + "/sheet_labels_outside_images", sheet.size == (width * len(layouts), height + 240))
            for index, layout in enumerate(layouts):
                record = manifest["captures"][layout]
                name = folder + "/" + layout
                path = repository_path(record["image"])
                check(name + "/image_hash", digest(path) == record["image_sha256"])
                check(name + "/scene_hash", captured_hash_matches(record["scene"], record["scene_sha256"]))
                check(name + "/composed_layer_hashes", all(captured_hash_matches(p, h) for p, h in record["source_layer_hashes"].items()))
                check(name + "/reviewed_static", record["visual_review_status"] == "reviewed" and record["physics_steps"] == 0 and record["timeline_delta_seconds"] == 0)
                with Image.open(path) as original:
                    width, height = original.size
                    crop = sheet.crop((index * width, 170, (index + 1) * width, 170 + height)).convert("RGB")
                    check(name + "/comparison_original_pixels", ImageChops.difference(original.convert("RGB"), crop).getbbox() is None)
        packages[folder] = {"task_id": number, "captures": len(layouts), "comparison": str(comparison.relative_to(ROOT))}
    failed = [name for name, passed in checks.items() if not passed]
    report = {"scope": "Published copies of previously reviewed static Isaac Sim captures; no new simulation or physics execution",
              "package_count": len(tasks), "captured_images": sum(p["captures"] for p in packages.values()),
              "comparison_sheets": len(tasks), "passed": len(checks) - len(failed), "failed": failed,
              "checks": checks, "packages": packages}
    (ROOT / "validation/task_preview_publication_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Published previews: {report['package_count']} packages, {report['captured_images']} captures, {report['comparison_sheets']} comparisons; {report['passed']} checks passed, {len(failed)} failed")
    if failed:
        raise AssertionError("Failed preview checks: " + ", ".join(failed))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", nargs="+")
    parser.add_argument("--manifest", nargs="+", type=Path, default=DEFAULT_MANIFESTS)
    parser.add_argument("--check", action="store_true", help="Validate published copies without requiring local capture outputs")
    args = parser.parse_args()
    try:
        tasks = select_tasks(args.task)
    except (KeyError, ValueError) as error:
        parser.error(str(error))
    if not args.check:
        publish(tasks, args.manifest)
    validate(tasks)
