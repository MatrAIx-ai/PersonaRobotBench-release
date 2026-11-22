#!/usr/bin/env python3
"""Render verified local Gait3D predictions and independent parsing-label previews.

No reconstruction, model weights, faces, or capture timing are inferred. The
source frame numbers remain visible; only stored observations are rendered at a
nominal display rate. Outputs belong under ignored data/processed, not Git.
"""
from __future__ import annotations

import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from persona_robot_bench.datasets.gait3d import Gait3DDataset, _read_source_results
from gait3d_g1_retarget import SMPL24_NAMES, display_coordinates

WIDTH, HEIGHT, FPS = 960, 720, 30
# Parent indices in the released SMPL24 order; no additional inferred joints.
PARENTS = (-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21)
PALETTE = np.array([(18, 25, 39), (255, 194, 76), (92, 218, 222), (231, 109, 145),
                    (125, 148, 255), (123, 219, 135), (238, 142, 83), (192, 136, 232),
                    (244, 220, 133), (112, 174, 197), (216, 211, 239), (180, 225, 164)], dtype=np.uint8)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def repo_relative(root, path):
    path = Path(path).resolve()
    if path.is_relative_to(root):
        return path.relative_to(root).as_posix()
    # This workspace keeps ignored data on a separate, symlinked local volume.
    return "data/" + path.relative_to((root / "data").resolve()).as_posix()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


@lru_cache(maxsize=16)
def font(size):
    for candidate in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            pass
    return ImageFont.load_default()


def base_canvas(title, sid, subtitle):
    canvas = Image.new("RGB", (WIDTH, HEIGHT), (10, 16, 28))
    draw = ImageDraw.Draw(canvas)
    draw.text((28, 22), title, font=font(28), fill=(239, 244, 255))
    draw.text((28, 65), sid, font=font(19), fill=(159, 190, 224))
    draw.text((28, 99), subtitle, font=font(16), fill=(175, 188, 208))
    return canvas


def checked_path(root, relative, expected_hash):
    candidate = Path(relative)
    path = (root / candidate).resolve()
    allowed = path.is_relative_to(root.resolve())
    if candidate.parts and candidate.parts[0] == "data":
        allowed = allowed or path.is_relative_to((root / "data").resolve())
    if candidate.is_absolute() or not allowed or not path.is_file():
        raise ValueError(f"Require an existing repository-relative source: {relative}")
    if not expected_hash or sha256(path) != expected_hash:
        raise ValueError(f"Manifest source SHA256 mismatch: {relative}")
    return path


def load_sample(root, record):
    index_path = checked_path(root, record["files"]["smpl_sequence_index"],
                              record["provenance"]["sequence_index_sha256"])
    descriptor = json.loads(index_path.read_text())
    source = Gait3DDataset.read_smpl_sequence(index_path)
    count = len(source["frame_indices"])
    if (descriptor["status"] != "DOWNLOADED_VERIFIED" or descriptor["expected_frames"] != count
            or record["num_frames"] != count
            or source["frame_indices"].tolist() != record["source_frame_indices"]):
        raise ValueError("Manifest/index frame count or original frame IDs differ")
    for key in ("sample_id", "user_id"):
        if source[key] != record[key]:
            raise ValueError("Manifest/index identity mismatch")
    vertices = []
    for entry in descriptor["frames"]:
        # Recheck this source just before decoding vertices; the shared reader
        # uses a NumPy-only restricted unpickler, never np.load(allow_pickle).
        frame_path = checked_path(index_path.parent, entry["file"], entry["sha256"])
        value = np.asarray(_read_source_results(frame_path)["verts"])
        if value.shape != (6890, 3) or value.dtype.kind != "f" or not np.isfinite(value).all():
            raise ValueError("Require finite released SMPL verts [6890,3]")
        vertices.append(value.astype(np.float64))
    joints, rotation = display_coordinates(source["joints"])
    vertices = (np.stack(vertices) - source["joints"].astype(np.float64)[:, :1]) @ rotation.T
    detail = record["metadata"]["human_parsing"]
    parsing_path = checked_path(root, record["files"]["parsing_index"], detail["parsing_index_sha256"])
    parsing = Gait3DDataset.read_parsing_sequence(parsing_path)
    if (parsing["sample_id"] != record["sample_id"] or parsing["user_id"] != record["user_id"]
            or parsing["source_sha256"] != detail["sha256"]):
        raise ValueError("Parsing manifest identity/hash mismatch")
    return source, joints, vertices, rotation, parsing, index_path, parsing_path


def view_mapping(points, joints, azimuth, elevation, rectangle):
    a, e = np.deg2rad([azimuth, elevation])
    camera = np.array([[np.sin(a), -np.cos(a), 0],
                       [-np.sin(e) * np.cos(a), -np.sin(e) * np.sin(a), np.cos(e)],
                       [np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)]])
    cloud = points @ camera.T
    bones = joints @ camera.T
    low = np.minimum(cloud.min(axis=(0, 1)), bones.min(axis=(0, 1)))
    high = np.maximum(cloud.max(axis=(0, 1)), bones.max(axis=(0, 1)))
    x, y, w, h = rectangle
    scale = min((w - 56) / max(high[0] - low[0], 1e-9),
                (h - 70) / max(high[1] - low[1], 1e-9))
    center = (low + high) / 2

    def project(values):
        pixels = np.empty(values.shape[:-1] + (2,), dtype=np.int32)
        pixels[..., 0] = np.rint(x + w / 2 + (values[..., 0] - center[0]) * scale)
        pixels[..., 1] = np.rint(y + h / 2 - (values[..., 1] - center[1]) * scale)
        if (pixels[..., 0].min() <= x or pixels[..., 0].max() >= x + w
                or pixels[..., 1].min() <= y or pixels[..., 1].max() >= y + h):
            raise ValueError("Projected source would be cropped")
        return pixels

    return project(cloud), project(bones), cloud[..., 2], {"azimuth_degrees": azimuth,
        "elevation_degrees": elevation, "pixels_per_source_unit": float(scale),
        "bounds_all_frames": [low.tolist(), high.tolist()], "fixed_for_sequence": True}


def source_frames(record, source, joints, vertices):
    rectangles = [(24, 141, 444, 463), (492, 141, 444, 463)]
    views = [view_mapping(vertices, joints, a, e, box)
             for (a, e), box in zip(((0, 0), (55, 12)), rectangles)]
    depth_ranges = [(float(view[2].min()), max(float(np.ptp(view[2])), 1e-9)) for view in views]
    template = base_canvas("Released SMPL prediction | points + 24 joints", record["sample_id"],
                           "Fixed rotation + pelvis center; no smoothing, interpolation or mesh faces")
    draw = ImageDraw.Draw(template)
    for box, label in zip(rectangles, ("FRONTAL DISPLAY VIEW", "OBLIQUE DISPLAY VIEW")):
        x, y, w, h = box
        draw.rounded_rectangle((x, y, x + w, y + h), radius=12, fill=(16, 26, 43), outline=(41, 61, 83))
        draw.text((x + 14, y + 13), label, font=font(13), fill=(159, 182, 211))
    draw.text((28, 619), "6,890 source vertices per frame  /  skeleton shown through points", font=font(16), fill=(172, 190, 211))
    ids = source["frame_indices"]
    total_gaps = int(ids[-1] - ids[0] + 1 - len(ids))
    draw.text((28, 683), f"30 fps nominal playback; capture FPS unknown. Missing source IDs: {total_gaps}; no frames inserted.",
              font=font(14), fill=(153, 172, 198))
    initial = np.asarray(template)

    def frames():
        for frame_no, original in enumerate(ids):
            pixels = initial.copy()
            for (point_pixels, _, depth, _), (depth_low, depth_span) in zip(views, depth_ranges):
                xy = point_pixels[frame_no]
                z = depth[frame_no]
                order = np.argsort(z)
                shade = (z - depth_low) / depth_span
                colors = np.column_stack((65 + shade * 70, 117 + shade * 75, 169 + shade * 64)).astype(np.uint8)
                # Small raster dots; these are not a triangle mesh or surface.
                for dx, dy in ((0, 0), (1, 0), (0, 1)):
                    pixels[xy[order, 1] + dy, xy[order, 0] + dx] = colors[order]
            image = Image.fromarray(pixels)
            draw = ImageDraw.Draw(image)
            for _, bones, _, _ in views:
                xy = bones[frame_no]
                for child, parent in enumerate(PARENTS):
                    if parent < 0:
                        continue
                    line = (tuple(xy[parent]), tuple(xy[child]))
                    draw.line(line, fill=(5, 12, 24), width=6)
                    color = (93, 231, 224) if SMPL24_NAMES[child].startswith("left") else (255, 194, 93)
                    draw.line(line, fill=color, width=3)
                for x, y in xy:
                    draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=(249, 250, 255), outline=(22, 40, 65))
            gap = int(original - ids[frame_no - 1] - 1) if frame_no else 0
            label = f"Stored observation {frame_no + 1}/{len(ids)}   |   original frame {original}"
            if gap:
                label += f"   |   skipped IDs: {gap}"
            draw.text((28, 649), label, font=font(19), fill=(237, 244, 255))
            yield image
    return frames(), [view[-1] for view in views]


def parsing_frames(record, masks):
    template = base_canvas("Released Parsing | original label masks", record["sample_id"],
                           "64 x 64 labels enlarged with nearest neighbor; colors identify IDs only")
    draw = ImageDraw.Draw(template)
    draw.text((28, 643), "Independent stream: original frame IDs and alignment to SMPL are unknown.", font=font(17), fill=(216, 225, 240))
    draw.text((28, 678), "30 fps nominal playback; capture FPS unknown. No semantic label names assumed.", font=font(15), fill=(154, 174, 201))
    for index, color in enumerate(PALETTE):
        x = 26 + index * 77
        draw.rectangle((x, 607, x + 22, 629), fill=tuple(int(c) for c in color), outline=(132, 150, 175))
        draw.text((x + 28, 607), str(index), font=font(16), fill=(218, 228, 242))
    for frame_no, mask in enumerate(masks):
        image = template.copy()
        image.paste(Image.fromarray(PALETTE[mask]).resize((448, 448), resample=Image.Resampling.NEAREST), (256, 141))
        ImageDraw.Draw(image).text((28, 148), f"Ordinal\n{frame_no + 1}/{len(masks)}", font=font(19), fill=(239, 244, 255))
        yield image


def encode_and_verify(frames, video, poster, expected):
    temporary = video.with_name(video.stem + ".pending.mp4")
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
               "-pixel_format", "rgb24", "-video_size", f"{WIDTH}x{HEIGHT}", "-framerate", str(FPS),
               "-i", "pipe:0", "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "23",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temporary)]
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    count = 0
    try:
        for image in frames:
            if count == 0:
                image.save(poster)
            process.stdin.write(np.asarray(image, dtype=np.uint8).tobytes())
            count += 1
        process.stdin.close()
        errors = process.stderr.read().decode()
        code = process.wait()
        if code or count != expected:
            raise RuntimeError(f"Encoding failed / source count mismatch: {code}, {count}/{expected}, {errors}")
        # ffprobe -count_frames decodes the complete stream, then ffmpeg's
        # strict full decode rejects any corrupt packet/decode errors.
        decoded = json.loads(subprocess.check_output([
            "ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries",
            "stream=nb_read_frames,width,height,avg_frame_rate", "-of", "json", str(temporary)]))["streams"][0]
        subprocess.run(["ffmpeg", "-hide_banner", "-v", "error", "-xerror", "-i", str(temporary),
                        "-map", "0:v:0", "-f", "null", "-"], check=True, capture_output=True)
        if int(decoded["nb_read_frames"]) != expected or (decoded["width"], decoded["height"]) != (WIDTH, HEIGHT):
            raise ValueError("Full-decoded preview frame count/dimensions differ from source")
        temporary.replace(video)
        return {"status": "PASS", "decoded_frames": expected, "full_decode": True,
                "width": WIDTH, "height": HEIGHT, "nominal_fps": FPS}
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        if temporary.exists():
            temporary.unlink()


def render_sample(root, output, record):
    source, joints, vertices, rotation, parsing, source_index, parsing_index = load_sample(root, record)
    directory = output / record["sample_id"]
    directory.mkdir(parents=True, exist_ok=True)
    paths = {"source_video": directory / "source.mp4", "source_poster": directory / "source_poster.png",
             "parsing_video": directory / "parsing.mp4", "parsing_poster": directory / "parsing_poster.png"}
    frames, cameras = source_frames(record, source, joints, vertices)
    source_check = encode_and_verify(frames, paths["source_video"], paths["source_poster"], len(joints))
    parsing_check = encode_and_verify(parsing_frames(record, parsing["masks"]), paths["parsing_video"],
                                      paths["parsing_poster"], len(parsing["masks"]))
    result = {"sample_id": record["sample_id"], "user_id": record["user_id"], "action": record["action"],
              "frames": len(joints), "parsing_frames": len(parsing["masks"]),
              **{key: repo_relative(root, path) for key, path in paths.items()},
              "artifacts": {key: {"sha256": sha256(path), "bytes": path.stat().st_size} for key, path in paths.items()},
              "source_frame_ids": source["frame_indices"].tolist(),
              "source_frame_sha256": source["source_frame_sha256"],
              "source_index": repo_relative(root, source_index), "source_index_sha256": sha256(source_index),
              "parsing_index": repo_relative(root, parsing_index), "parsing_index_sha256": sha256(parsing_index),
              "source_kind": "released_ROMP_SMPL_predictions_point_cloud_and_smpl24_skeleton",
              "source_vertices_per_frame": 6890, "mesh_faces_used": False, "new_inference": False,
              "display_rotation": rotation.tolist(), "pelvis_centered_per_frame": True,
              "skeleton_joint_names": list(SMPL24_NAMES), "skeleton_parents": list(PARENTS), "cameras": cameras,
              "nominal_display_fps": FPS, "capture_fps": None,
              "gap_handling": "Original frame IDs retained and jumps shown; one output per stored frame; no inserted/interpolated frames",
              "parsing_label_ids": list(range(12)), "parsing_palette_rgb": PALETTE.tolist(),
              "parsing_original_frame_ids": None, "parsing_alignment_to_smpl": "UNKNOWN_NOT_ASSUMED",
              "parsing_resampling": "nearest_neighbor", "validation": {"source": source_check, "parsing": parsing_check}}
    save(directory / "preview.json", result)
    return result


def reusable_preview(root, record, path):
    if not path.is_file():
        return None
    preview = json.loads(path.read_text())
    expected = record["provenance"]["sequence_index_sha256"]
    if (preview["sample_id"] != record["sample_id"] or preview["user_id"] != record["user_id"]
            or preview["source_index_sha256"] != expected
            or preview["source_frame_ids"] != record["source_frame_indices"]
            or preview["parsing_index_sha256"] != record["metadata"]["human_parsing"]["parsing_index_sha256"]):
        raise ValueError("Cached preview source binding changed; retain it and use a new output directory")
    checked_path(root, preview["source_index"], expected)
    checked_path(root, preview["parsing_index"], preview["parsing_index_sha256"])
    for key, evidence in preview["artifacts"].items():
        checked_path(root, preview[key], evidence["sha256"])
    for kind in ("source", "parsing"):
        if preview["validation"][kind]["status"] != "PASS" or not preview["validation"][kind]["full_decode"]:
            raise ValueError("Cached preview lacks complete decode verification")
    return preview


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--manifest", type=Path, default=Path("manifests/gait3d.json"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/gait3d/preview"))
    parser.add_argument("--sample-id", action="append", help="Limit this run to specified existing manifest IDs")
    parser.add_argument("--reuse-from", type=Path, help="Reuse hash-matching previews from the original pilot without copying media")
    args = parser.parse_args()
    root = args.root.resolve()
    manifest = (root / args.manifest).resolve()
    output = (root / args.output).resolve()
    if not output.is_relative_to((root / "data/processed/gait3d").resolve()):
        raise ValueError("Local human-source previews must stay under data/processed/gait3d")
    records = json.loads(manifest.read_text())["samples"]
    ids = {r["sample_id"] for r in records}
    if len(ids) != len(records) or args.sample_id and not set(args.sample_id).issubset(ids):
        raise ValueError("Duplicate manifest identity or unknown requested sample")
    selected = [r for r in records if not args.sample_id or r["sample_id"] in args.sample_id]
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for record in selected:
        cached = reusable_preview(root, record, output / record["sample_id"] / "preview.json")
        if cached is None and args.reuse_from:
            cached = reusable_preview(root, record, root / args.reuse_from / record["sample_id"] / "preview.json")
        rows.append(cached or render_sample(root, output, record))
        summary = {"schema_version": 1, "status": "PASS" if len(rows) == len(selected) else "IN_PROGRESS",
                   "manifest": manifest.relative_to(root).as_posix(), "manifest_sha256": sha256(manifest),
                   "renderer": Path(__file__).relative_to(ROOT).as_posix(), "renderer_sha256": sha256(__file__),
                   "sample_count": len(rows), "samples": rows,
                   "scope": "Authorized local preview only; no source RGB downloaded; predictions are not mocap ground truth",
                   "timing": "30fps is nominal; source capture FPS unknown; Parsing and SMPL play independently"}
        save(output / "preview_summary.json", summary)
        print(json.dumps({"sample_id": record["sample_id"], "source_frames": rows[-1]["frames"],
                          "parsing_frames": rows[-1]["parsing_frames"],
                          "status": "REUSED_VERIFIED" if cached else "PASS"}), flush=True)


if __name__ == "__main__":
    main()
