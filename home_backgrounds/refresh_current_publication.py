"""Refresh gallery membership after registry changes, preserving capture records.

No rendering, individual image editing, or source-hash replacement is performed.
The complete preceding publication remains available as historical evidence.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from home_backgrounds import publish_hd_previews as publisher
from home_backgrounds.task_scope import BACKGROUND_TASKS, BACKGROUND_EXCLUSIONS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history-name", default="historical_manifest_before_task_replacements.json",
                        help="Filename for the preceding publication manifest, preserved unchanged")
    args = parser.parse_args()
    if Path(args.history_name).name != args.history_name or not args.history_name.endswith(".json"):
        parser.error("--history-name must be a JSON filename")
    path = publisher.OUT / "manifest.json"
    manifest = json.loads(path.read_text())
    historical = publisher.OUT / args.history_name
    if not historical.exists():
        historical.write_bytes(path.read_bytes())
    wanted = {folder: number for number, _, folder in BACKGROUND_TASKS}
    packages = {folder: dict(package) for folder, package in manifest["packages"].items() if folder in wanted}
    if set(packages) != set(wanted):
        raise ValueError("Current background scope includes a package without published captures")
    for folder, package in packages.items():
        if package["task_id"] != wanted[folder]:
            raise ValueError("Retained capture has a different task number: " + folder)
    packages = dict(sorted(packages.items(), key=lambda item: item[1]["task_id"]))
    records = [record for record in manifest["images"] if record["folder"] in packages]
    native_count = sum(publisher.native_render_settings(record) for record in records)
    note = ("Renderer settings are recorded per image. "
            f"DLSS Quality reconstructs the 4K output inside the renderer for {len(records) - native_count} views; "
            "these are not native-resolution ray samples. Published individual images are not resized after capture.")
    manifest.update({"packages": packages, "package_count": len(packages), "images": records,
                     "capture_count": len(records), "background_exclusions": BACKGROUND_EXCLUSIONS,
                     "rendering_summary": {"native_resolution_views": native_count,
                                           "dlss_quality_views": len(records) - native_count, "note": note},
                     "historical_publication": {"manifest": str(historical.relative_to(ROOT)),
                                                "sha256": publisher.digest(historical)},
                     "artifacts": publisher.gallery(packages, note)})
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    publisher.digest.cache_clear()
    print(json.dumps({"packages": len(packages), "images": len(records), "manifest": str(path.relative_to(ROOT))}))


if __name__ == "__main__":
    main()
