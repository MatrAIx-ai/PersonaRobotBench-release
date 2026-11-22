#!/usr/bin/env python3
"""Compose visually reviewed, source-specific ActionSense SAM2 masks on CPU."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

SOURCE_RGB_SHA256 = "248ad195217942fac30c39e6b11d6dac180dcbd55f624a3da41ceaf8a2946d03"
# Author traced visible coiled glove cables and the small back sensor protrusion.
# These narrow image-space exclusions are preprocessing, not annotations.
CABLE_POLYLINES = [
    {"points": [[986, 351], [1007, 360], [1036, 366], [1064, 374], [1099, 379], [1131, 388], [1147, 402]], "width_px": 13},
    {"points": [[955, 551], [975, 552], [996, 542], [1014, 531], [1035, 512]], "width_px": 13},
    {"points": [[778, 455], [799, 459], [823, 466]], "width_px": 11},
]
EQUIPMENT_POLYGONS = [
    {"label": "shoulder_sensor_edge", "points": [[832, 225], [841, 201], [855, 205], [849, 230]]},
    {"label": "eyewear_edge", "points": [[1064, 209], [1076, 183], [1089, 180], [1077, 217]]},
]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def asset(p: Path) -> dict:
    return {"path": str(p.resolve()), "sha256": sha(p)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--mask-directory", type=Path, required=True)
    p.add_argument("--output", type=Path, help="Optional new composition directory; candidate masks remain untouched")
    args = p.parse_args()
    root = args.root.resolve()
    input_dir = args.mask_directory.resolve()
    out = args.output.resolve() if args.output else input_dir
    if args.output:
        out.mkdir(parents=True, exist_ok=False)
    target = out / "mask_evidence.json"
    if target.exists():
        raise FileExistsError("Preserve previously reviewed output; use a new mask attempt")
    candidates_path = input_dir / "segmentation_candidates.json"
    candidates = json.loads(candidates_path.read_text())
    source = Path(candidates["source_rgb"])
    if sha(source) != SOURCE_RGB_SHA256 or candidates["source_rgb_sha256"] != SOURCE_RGB_SHA256:
        raise ValueError("This authored review only applies to the exact inspected source image")
    rgb = cv2.cvtColor(cv2.imread(str(source)), cv2.COLOR_BGR2RGB)
    if rgb.shape != (1200, 1600, 3):
        raise ValueError("Unexpected RGB dimensions")

    rows = {r["label"]: r for r in candidates["prompts"]}
    selected = {label: r["initial_score_selected"] for label, r in rows.items()}

    def load(label: str) -> np.ndarray:
        row = rows[label]["candidates"][selected[label]]
        path = Path(row["path"])
        if sha(path) != row["sha256"]:
            raise ValueError(f"Changed segmentation candidate: {label}")
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if mask.shape != rgb.shape[:2]:
            raise ValueError("Candidate resolution mismatch")
        return mask > 0

    base = np.zeros(rgb.shape[:2], dtype=bool)
    for label, row in rows.items():
        if row["group"] == "foreground":
            base |= load(label)
    cable = np.zeros(rgb.shape[:2], np.uint8)
    for row in CABLE_POLYLINES:
        cv2.polylines(cable, [np.asarray(row["points"], np.int32)], False, 255, row["width_px"], cv2.LINE_8)
    for row in EQUIPMENT_POLYGONS:
        cv2.fillPoly(cable, [np.asarray(row["points"], np.int32)], 255)
    base |= cable > 0
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    foreground = cv2.dilate(base.astype(np.uint8), kernel) > 0
    original_path = root / "data/processed/source_scene_pilot/actionsense/S00_split2_label008/mask_attempt02/foreground_mask.png"
    original = cv2.imread(str(original_path), cv2.IMREAD_GRAYSCALE) > 0
    restored = original & ~foreground
    newly_excluded = foreground & ~original

    def save(name: str, mask: np.ndarray) -> Path:
        path = out / name
        if path.exists():
            raise FileExistsError(path)
        cv2.imwrite(str(path), mask.astype(np.uint8) * 255)
        return path

    fg_path = save("foreground_mask.png", foreground)
    save("restored_observed_pixels.png", restored)
    save("newly_excluded_pixels.png", newly_excluded)
    save("authored_cable_exclusion.png", cable > 0)
    overlay = rgb.copy()
    overlay[foreground] = (overlay[foreground] * .45 + np.array([255, 0, 0]) * .55).astype(np.uint8)
    cv2.imwrite(str(out / "mask_overlay.png"), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    restoration = rgb.copy()
    restoration[restored] = (restoration[restored] * .45 + np.array([0, 255, 0]) * .55).astype(np.uint8)
    restoration[newly_excluded] = [255, 0, 255]
    cv2.imwrite(str(out / "restoration_overlay.png"), cv2.cvtColor(restoration, cv2.COLOR_RGB2BGR))
    unknown = rgb.copy()
    unknown[foreground] = [45, 45, 45]
    cv2.imwrite(str(out / "visible_background_unknown_gray.png"), cv2.cvtColor(unknown, cv2.COLOR_RGB2BGR))

    # The table mask contains observed tabletop only, not a filled rectangle.
    static_occluders = load("cutting_board") | load("table_red_tool") | load("table_black_tool")
    object_exclusion = cv2.dilate(static_occluders.astype(np.uint8), kernel) > 0
    table = load("visible_tabletop") & ~foreground & ~object_exclusion
    table = cv2.erode(table.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))) > 0
    table_path = save("visible_tabletop_mask.png", table)
    table_overlay = rgb.copy()
    table_overlay[table] = (table_overlay[table] * .45 + np.array([0, 190, 255]) * .55).astype(np.uint8)
    cv2.imwrite(str(out / "visible_tabletop_overlay.png"), cv2.cvtColor(table_overlay, cv2.COLOR_RGB2BGR))
    common = {k: candidates[k] for k in ["dataset", "sample_id", "user_id", "camera_id", "local_frame_index",
              "original_source_frame_index", "source_rgb", "source_rgb_sha256", "source_video", "source_video_sha256"]}
    report = dict(common, status="PENDING_FINAL_OVERLAY_REVIEW", foreground_mask=str(fg_path),
                  foreground_mask_sha256=sha(fg_path), segmentation_candidates=asset(candidates_path),
                  previous_foreground_mask=asset(original_path), composition_script=asset(Path(__file__)),
                  candidate_selection=selected, authored_cable_polylines=CABLE_POLYLINES,
                  authored_equipment_polygons=EQUIPMENT_POLYGONS,
                  foreground_dilation_radius_px=3, foreground_dilation_kernel="7x7 ellipse",
                  old_broad_person_polygon_used=False, old_whole_workspace_rectangle_used=False,
                  excluded_pixels=int(foreground.sum()), previous_excluded_pixels=int(original.sum()),
                  restored_observed_pixels=int(restored.sum()), newly_excluded_pixels=int(newly_excluded.sum()),
                  retained_fraction=float((~foreground).mean()), hidden_geometry_filled=False,
                  review_basis="Individual selected source-bound masks inspected before combination; final overlays require review",
                  limitations=["Predicted masks and authored prompts/cable margins are not released ground truth.",
                               "Only original frame 0 observed RGB/geometry is recovered; hidden background remains unknown.",
                               "No generative image fill or estimated hidden room surfaces are supplied.",
                               "Dark clothing, thin cables and motion-boundary pixels remain uncertain at fine scale.",
                               "This is a single-frame scene mask, not temporally complete segmentation."])
    target.write_text(json.dumps(report, indent=2) + "\n")
    table_report = dict(common, status="PENDING_FINAL_OVERLAY_REVIEW", mask=asset(table_path),
                        segmentation_candidates=asset(candidates_path), candidate_label="visible_tabletop", candidate_index=2,
                        foreground_mask=asset(fg_path), composition_script=asset(Path(__file__)), pixels=int(table.sum()),
                        semantics="Only visible wooden tabletop surface; no amodal/invisible extent",
                        exclusions=["people/gloves/cables/held knife/cucumber", "cutting board", "red and black tools"],
                        boundary_erosion_radius_px=1, hidden_surface_filled=False,
                        limitations=["Model-estimated visual mask, not released object annotation.",
                                     "Table underside, legs, hidden tabletop and physical dimensions are not provided by this mask.",
                                     "Any fitted support plane/box is an explicit geometric approximation, not measured ground truth."])
    (out / "table_mask_evidence.json").write_text(json.dumps(table_report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ["status", "excluded_pixels", "restored_observed_pixels", "newly_excluded_pixels", "retained_fraction"]}))


if __name__ == "__main__":
    main()
