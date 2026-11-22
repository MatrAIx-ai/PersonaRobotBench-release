#!/usr/bin/env python3
"""Source-bound ActionSense frame-0 segmentation; no image or depth synthesis.

The prompts below are authored after inspecting the exact source image. Masks
are estimated preprocessing, never dataset ground truth. All candidate masks
are retained so the score-selected result can be visually reviewed on CPU.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

os.environ.setdefault("LIDRA_SKIP_INIT", "1")

SOURCE_RGB_SHA256 = "248ad195217942fac30c39e6b11d6dac180dcbd55f624a3da41ceaf8a2946d03"
REVISION = "665f8e2ad61cf5f53d65644ff27c8ee525124610"
PROMPTS = [
    {"label": "main_person", "group": "foreground", "box": [755, 16, 1181, 922],
     "points": [[987, 98], [925, 317], [879, 624], [846, 851], [935, 735], [1117, 674], [1018, 613]],
     "labels": [1, 1, 1, 1, 1, 0, 0]},
    {"label": "background_person", "group": "foreground", "box": [398, 0, 589, 153],
     "points": [[475, 63], [551, 97], [574, 169]], "labels": [1, 1, 0]},
    {"label": "upper_glove", "group": "foreground", "box": [1027, 365, 1162, 477],
     "points": [[1082, 405], [1120, 443], [1155, 403]], "labels": [1, 1, 0]},
    {"label": "lower_glove", "group": "foreground", "box": [986, 464, 1130, 544],
     "points": [[1061, 499], [1093, 484], [1154, 535]], "labels": [1, 1, 0]},
    {"label": "held_knife", "group": "foreground", "box": [1074, 469, 1199, 529],
     "points": [[1184, 491], [1146, 505], [1164, 547]], "labels": [1, 1, 0]},
    {"label": "whole_cucumber", "group": "foreground", "box": [1101, 447, 1177, 520],
     "points": [[1139, 481], [1152, 500], [1186, 547]], "labels": [1, 1, 0]},
    {"label": "cut_cucumber_1", "group": "foreground", "box": [1107, 514, 1139, 546],
     "points": [[1125, 530]], "labels": [1]},
    {"label": "cut_cucumber_2", "group": "foreground", "box": [1125, 528, 1163, 562],
     "points": [[1144, 548]], "labels": [1]},
    {"label": "cut_cucumber_3", "group": "foreground", "box": [1150, 524, 1183, 549],
     "points": [[1166, 537]], "labels": [1]},
    {"label": "cut_cucumber_4", "group": "foreground", "box": [1152, 548, 1183, 579],
     "points": [[1166, 563]], "labels": [1]},
    {"label": "cut_cucumber_5", "group": "foreground", "box": [1171, 537, 1210, 567],
     "points": [[1190, 551]], "labels": [1]},
    {"label": "visible_tabletop", "group": "static_object", "box": [978, 277, 1494, 790],
     "points": [[1350, 650], [1278, 456], [1182, 639], [1254, 395], [1214, 732], [1024, 308],
                [1091, 407], [1070, 495], [1155, 567], [930, 505], [1434, 899]],
     "labels": [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0]},
    {"label": "cutting_board", "group": "static_object", "box": [1017, 462, 1241, 598],
     "points": [[1094, 574], [1214, 574], [1150, 542], [1140, 650]], "labels": [1, 1, 0, 0]},
    {"label": "table_red_tool", "group": "static_object", "box": [1061, 293, 1172, 326],
     "points": [[1107, 308]], "labels": [1]},
    {"label": "table_black_tool", "group": "static_object", "box": [998, 312, 1124, 347],
     "points": [[1060, 329]], "labels": [1]},
]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    import cv2
    import numpy as np
    import torch
    from huggingface_hub import hf_hub_download
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    source = root / "data/v2d/rgb_first/S00_split2_label008"
    rgb_path = source / "moge_frame000000_run01/source_frame000000.png"
    if sha(rgb_path) != SOURCE_RGB_SHA256:
        raise ValueError("This authored prompt set only applies to the exact reviewed source image")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    candidate_dir = output / "candidates"
    candidate_dir.mkdir()
    rgb = cv2.cvtColor(cv2.imread(str(rgb_path)), cv2.COLOR_BGR2RGB)
    if rgb.shape != (1200, 1600, 3):
        raise ValueError("Unexpected source image dimensions")
    cp = Path(hf_hub_download("facebook/sam2.1-hiera-large", "sam2.1_hiera_large.pt",
                            revision=REVISION, local_files_only=True))
    start = time.monotonic()
    predictor = SAM2ImagePredictor(build_sam2("configs/sam2.1/sam2.1_hiera_l.yaml", str(cp), device="cuda"))
    rows = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        predictor.set_image(rgb)
        for prompt in PROMPTS:
            masks, scores, _ = predictor.predict(
                point_coords=np.array(prompt["points"], dtype=np.float32),
                point_labels=np.array(prompt["labels"], dtype=np.int32),
                box=np.array(prompt["box"], dtype=np.float32), multimask_output=True)
            row = dict(prompt)
            row.update(scores=scores.tolist(), initial_score_selected=int(np.argmax(scores)), candidates=[])
            for index, mask in enumerate(masks > 0):
                path = candidate_dir / f"{prompt['label']}_{index}.png"
                cv2.imwrite(str(path), mask.astype(np.uint8) * 255)
                overlay = rgb.copy()
                overlay[mask] = (overlay[mask] * .45 + np.array([255, 0, 0]) * .55).astype(np.uint8)
                overlay_path = candidate_dir / f"{prompt['label']}_{index}_overlay.jpg"
                cv2.imwrite(str(overlay_path), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
                row["candidates"].append({"index": index, "path": str(path), "sha256": sha(path),
                                          "pixels": int(mask.sum()), "overlay": str(overlay_path)})
            rows.append(row)
    report = {
        "status": "PREDICTED_REQUIRES_VISUAL_REVIEW", "dataset": "actionsense",
        "sample_id": "S00_split2_label008", "user_id": "S00", "camera_id": "C01",
        "local_frame_index": 0, "original_source_frame_index": 12820,
        "source_rgb": str(rgb_path), "source_rgb_sha256": sha(rgb_path),
        "source_video": str(source / "S00_split2_label008_C01.mp4"),
        "source_video_sha256": sha(source / "S00_split2_label008_C01.mp4"),
        "shape_hw": list(rgb.shape[:2]), "model": "facebook/sam2.1-hiera-large",
        "revision": REVISION, "checkpoint_sha256": sha(cp),
        "script": str(Path(__file__).resolve()), "script_sha256": sha(Path(__file__)),
        "prompt_origin": "Assistant-authored point/box prompts from the exact source image; not dataset ground truth",
        "prompts": rows, "elapsed_seconds": time.monotonic() - start,
        "limitations": ["Segmentation is predicted and needs visual review, not pixel-perfect ground truth.",
                        "Only first-frame observed surfaces; no hidden pixels or geometry are synthesized.",
                        "Table object mask must exclude foreground and visible non-table objects after review."]}
    (output / "segmentation_candidates.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"output": str(output), "elapsed_seconds": report["elapsed_seconds"], "prompts": len(rows)}))


if __name__ == "__main__":
    main()
