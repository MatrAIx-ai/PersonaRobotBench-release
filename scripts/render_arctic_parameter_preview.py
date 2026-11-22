#!/usr/bin/env python3
"""Private all-frame plots of hash-verified released ARCTIC parameters.

MANO trans is the model translation parameter, not a decoded wrist position.
Object translation columns4:7 are converted from millimeters to meters;
articulation column0 remains radians. No MANO weights or reconstruction run.
"""
from __future__ import annotations

import argparse
from functools import lru_cache
import hashlib
import io
import json
from pathlib import Path
import re
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from persona_robot_bench.datasets.gait3d import _NumpyOnlyUnpickler

COLORS = {"left": (71, 214, 212), "right": (255, 192, 85), "object": (191, 148, 249)}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def logical(root, path):
    path = path.resolve()
    if path.is_relative_to(root):
        return path.relative_to(root).as_posix()
    return "data/" + path.relative_to((root / "data").resolve()).as_posix()


def checked_source(root, relative, evidence):
    path = (root / relative).resolve()
    if Path(relative).is_absolute() or not path.is_relative_to((root / "data").resolve()):
        raise ValueError("Source must remain inside the local data directory")
    digest = sha256(path)
    if digest != evidence.get("sha256") or path.stat().st_size != evidence.get("bytes", path.stat().st_size):
        raise ValueError("Source manifest SHA256/size mismatch")
    return path, {"local_path": relative, "sha256": digest, "bytes": path.stat().st_size}


def read_mano(path):
    payload = Path(path).read_bytes()
    if len(payload) > 32 * 1024**2:
        raise ValueError("Unexpectedly large selected MANO parameter file")
    stream = io.BytesIO(payload)
    version = np.lib.format.read_magic(stream)
    if version == (1, 0):
        shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
    elif version == (2, 0):
        shape, _, dtype = np.lib.format.read_array_header_2_0(stream)
    else:
        raise ValueError("Unsupported MANO NPY version")
    if shape != () or not dtype.hasobject:
        raise ValueError("Expected released scalar dictionary wrapper")
    result = _NumpyOnlyUnpickler(stream).load()
    if not isinstance(result, np.ndarray) or result.shape != () or not isinstance(result.item(), dict):
        raise ValueError("Invalid released MANO wrapper")
    return result.item()


def parameter_arrays(hands, objects):
    objects = np.asarray(objects)
    if (objects.ndim != 2 or objects.shape[1] != 7 or len(objects) < 2
            or objects.dtype.kind not in "fi" or not np.isfinite(objects).all()):
        raise ValueError("Require finite released object [frames,7] parameters")
    count = len(objects)
    positions = {}
    for side in ("left", "right"):
        value = np.asarray(hands[side]["trans"])
        if value.shape != (count, 3) or value.dtype.kind not in "fi" or not np.isfinite(value).all():
            raise ValueError("MANO trans must be finite [frames,3] with the object frame count")
        positions[side] = value.astype(np.float64)
    positions["object"] = objects[:, 4:7].astype(np.float64) / 1000.0
    return positions, objects[:, 0].astype(np.float64)


def load_sample(root, record):
    evidence = {e["local_path"]: e for e in record["provenance"]["source_files"] if "local_path" in e}
    files, checked = {}, []
    for key in ("motion", "articulated_object_motion"):
        relative = record["files"][key]
        if relative not in evidence:
            raise ValueError(f"Source lacks manifest hash evidence: {relative}")
        files[key], item = checked_source(root, relative, evidence[relative])
        checked.append({**item, "role": key})
    positions, articulation = parameter_arrays(read_mano(files["motion"]),
                                               np.load(files["articulated_object_motion"], allow_pickle=False))
    timing = record["provenance"]["timing"]
    count = len(articulation)
    if timing["frame_count"] != count or timing["frame_range_zero_based_half_open"] != [0, count]:
        raise ValueError("Released parameter rows differ from manifest frame range")
    return positions, articulation, checked


@lru_cache(maxsize=12)
def font(size):
    for candidate in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            pass
    return ImageFont.load_default()


def axes(draw, box, limits, xlabel, ylabel):
    x, y, w, h = box
    lo, hi = np.asarray(limits[0]), np.asarray(limits[1])
    draw.rectangle((x, y, x + w, y + h), fill=(18, 29, 47), outline=(69, 89, 115), width=1)
    for fraction in np.linspace(0, 1, 5):
        xx, yy = x + fraction * w, y + (1 - fraction) * h
        draw.line((xx, y, xx, y + h), fill=(40, 57, 78))
        draw.line((x, yy, x + w, yy), fill=(40, 57, 78))
        tx = f"{lo[0] + fraction * (hi[0] - lo[0]):.3g}"
        ty = f"{lo[1] + fraction * (hi[1] - lo[1]):.3g}"
        draw.text((xx, y + h + 9), tx, font=font(14), fill=(179, 198, 220), anchor="mt")
        draw.text((x - 9, yy), ty, font=font(14), fill=(179, 198, 220), anchor="rm")
    draw.text((x + w / 2, y + h + 33), xlabel, font=font(16), fill=(218, 230, 245), anchor="mt")
    draw.text((x, y - 27), ylabel, font=font(16), fill=(218, 230, 245))

    def project(values):
        points = (np.asarray(values) - lo) / (hi - lo)
        return np.column_stack((x + points[:, 0] * w, y + (1 - points[:, 1]) * h))
    return project


def endpoint(draw, xy, color, last=False):
    x, y = map(float, xy)
    box = (x - 5, y - 5, x + 5, y + 5)
    if last:
        draw.rectangle(box, fill=color, outline=(245, 249, 255), width=1)
    else:
        draw.ellipse(box, fill=(10, 17, 30), outline=color, width=3)


def equal_limits(values, width, height):
    lo, hi = values.min(axis=0), values.max(axis=0)
    center = (lo + hi) / 2
    scale = max(float((hi[0] - lo[0]) / width), float((hi[1] - lo[1]) / height), 1e-5) * 1.14
    span = np.array([width, height]) * scale
    return center - span / 2, center + span / 2


def render(record, positions, articulation, sources):
    count = len(articulation)
    image = Image.new("RGB", (1280, 1040), (10, 17, 30))
    draw = ImageDraw.Draw(image)
    draw.text((30, 20), "ARCTIC | released parameter trajectories", font=font(28), fill=(240, 245, 255))
    draw.text((30, 63), f"{record['sample_id']}    |    {record['action']}    |    {count:,} source rows (0 to {count - 1})",
              font=font(20), fill=(161, 193, 228))
    draw.text((30, 101), "MANO trans = model translation origin, not decoded wrist. Object trans: source millimeters / 1000.",
              font=font(17), fill=(195, 210, 230))
    for x, key, label in ((30, "left", "left MANO trans"), (295, "right", "right MANO trans"), (575, "object", "object trans")):
        draw.line((x, 148, x + 33, 148), fill=COLORS[key], width=3)
        draw.text((x + 44, 137), label, font=font(17), fill=COLORS[key])
    endpoint(draw, (852, 148), (232, 239, 250))
    draw.text((867, 137), "first row", font=font(16), fill=(203, 216, 235))
    endpoint(draw, (1010, 148), (232, 239, 250), last=True)
    draw.text((1025, 137), "last row", font=font(16), fill=(203, 216, 235))
    plot_limits = []
    for box, dims in (((83, 217, 510, 330), (0, 1)), ((723, 217, 510, 330), (0, 2))):
        all_values = np.concatenate([values[:, dims] for values in positions.values()])
        limits = equal_limits(all_values, box[2], box[3])
        project = axes(draw, box, limits, "X translation (m)", f"{'YZ'[dims[1] - 1]} translation (m)")
        for key, value in positions.items():
            xy = project(value[:, dims])
            draw.line([tuple(p) for p in xy], fill=COLORS[key], width=2)
            endpoint(draw, xy[0], COLORS[key])
            endpoint(draw, xy[-1], COLORS[key], last=True)
        plot_limits.append({"axes": ["x", "yz"[dims[1] - 1]], "limits_m": [a.tolist() for a in limits],
                            "equal_spatial_scale": True})
    draw.text((30, 608), "Object articulation | original column 0 in radians", font=font(22), fill=(232, 241, 253))
    low, high = float(articulation.min()), float(articulation.max())
    padding = max((high - low) * .10, 0.002)
    project = axes(draw, (83, 681, 1150, 218), ((0, low - padding), (count - 1, high + padding)),
                   "Source parameter row index (no capture time inferred)", "Articulation (rad)")
    xy = project(np.column_stack((np.arange(count), articulation)))
    draw.line([tuple(p) for p in xy], fill=COLORS["object"], width=2)
    endpoint(draw, xy[0], COLORS["object"])
    endpoint(draw, xy[-1], COLORS["object"], last=True)
    draw.text((30, 965), "Every source row plotted; no smoothing. Parameter plots only: no RGB, decoded mesh, robot or execution result.",
              font=font(16), fill=(181, 200, 223))
    draw.text((30, 994), f"MANO SHA256: {sources[0]['sha256']}", font=font(13), fill=(139, 161, 188))
    draw.text((30, 1015), f"Object SHA256: {sources[1]['sha256']}", font=font(13), fill=(139, 161, 188))
    return image, plot_limits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--manifest", type=Path, default=Path("manifests/arctic.json"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/arctic/preview100"))
    parser.add_argument("--sample-id", action="append")
    args = parser.parse_args()
    root = args.root.resolve()
    manifest = root / args.manifest
    output = (root / args.output).resolve()
    if not output.is_relative_to((root / "data/processed/arctic").resolve()):
        raise ValueError("Private parameter previews must stay under data/processed/arctic")
    records = json.loads(manifest.read_text())["samples"]
    ids = {r["sample_id"] for r in records}
    if len(ids) != len(records) or args.sample_id and not set(args.sample_id).issubset(ids):
        raise ValueError("Duplicate manifest IDs or unknown selected sample")
    rows = []
    for record in records:
        sid = record["sample_id"]
        if args.sample_id and sid not in args.sample_id:
            continue
        if not re.fullmatch(r"s\d+/[a-z]+_(?:grab|use)_\d+", sid) or sid.split("/")[0] != record["user_id"]:
            raise ValueError("Invalid source sample/identity path")
        positions, articulation, sources = load_sample(root, record)
        image, limits = render(record, positions, articulation, sources)
        destination = output / sid / "parameters.png"
        destination.parent.mkdir(parents=True, exist_ok=True)
        image.save(destination)
        with Image.open(destination) as checked:
            checked.load()
            if checked.size != (1280, 1040):
                raise ValueError("Saved plot dimensions mismatch")
        row = {"sample_id": sid, "user_id": record["user_id"], "action": record["action"],
               "image": logical(root, destination), "sha256": sha256(destination), "bytes": destination.stat().st_size,
               "frames": len(articulation), "source_frame_range_zero_based_half_open": [0, len(articulation)],
               "source_frame_semantics": "Rows of the released parameter arrays, not independently aligned RGB frame IDs",
               "all_source_rows_plotted": True, "source_files": sources, "plot_limits": limits,
               "units": {"mano_trans": "meters unchanged; model translation origin, not decoded wrist",
                         "object_trans": "source columns4:7 millimeters divided by1000 to meters",
                         "object_articulation": "source column0 radians unchanged"},
               "coordinate_transform": "None: original translation axes; only object mm-to-m unit conversion",
               "object_articulation_range_radians": [float(articulation.min()), float(articulation.max())],
               "preview_kind": "released_parameter_trajectory_and_articulation_plot",
               "decoded_mesh": False, "new_inference": False, "robot_execution_evidence": False}
        (destination.parent / "preview.json").write_text(json.dumps(row, indent=2) + "\n")
        rows.append(row)
        print(json.dumps({"sample_id": sid, "frames": len(articulation), "status": "PASS"}), flush=True)
    summary = {"schema_version": 1, "status": "PASS", "sample_count": len(rows),
               "manifest": logical(root, manifest), "manifest_sha256": sha256(manifest),
               "renderer": "scripts/render_arctic_parameter_preview.py", "renderer_sha256": sha256(__file__),
               "scope": "Authorized local source-parameter plots; no RGB/fullmesh/robot/success claims", "samples": rows}
    output.mkdir(parents=True, exist_ok=True)
    (output / "preview_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
