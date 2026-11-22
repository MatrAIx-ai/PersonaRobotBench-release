#!/usr/bin/env python3
"""Reproduce README frames from hash-bound local videos and a released skeleton.

Requires FFmpeg, NumPy and Matplotlib. Reads existing artifacts only; it does not
download data, reconstruct motion, start Isaac, or modify the public gallery.
"""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "previews/real_human"
sys.path.insert(0, str(ROOT))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    manifest = OUTPUT / "provenance.json"
    record = json.loads(manifest.read_text())
    # Verify every retained input before regenerating any illustration.
    for row in record["images"]:
        source = ROOT / row["source_file"]
        if sha256(source) != row["source_sha256"]:
            raise ValueError(f"Changed illustration source: {row['source_file']}")

    for row in record["images"]:
        if "source_stream" not in row:
            continue
        target = ROOT / row["image"]
        if target.parent != OUTPUT or target.suffix != ".jpg":
            raise ValueError("Frame outputs must remain in previews/real_human")
        index = row["decoded_frame_index_zero_based"]
        filters = [f"select=eq(n\\,{index})"]
        if row.get("crop_xywh"):
            x, y, width, height = row["crop_xywh"]
            stream = row["source_stream"]
            if not (0 <= x < x + width <= stream["width"]
                    and 0 <= y < y + height <= stream["height"]):
                raise ValueError("Detail crop exceeds the source frame")
            filters.append(f"crop={width}:{height}:{x}:{y}")
        filters.append("scale=min(640\\,iw):-2")
        command = ["ffmpeg", "-v", "error", "-nostdin", "-i", row["source_file"],
                   "-vf", ",".join(filters),
                   "-vsync", "0", "-frames:v", "1", "-q:v", "3",
                   "-map_metadata", "-1", "-y", row["image"]]
        subprocess.run(command, cwd=ROOT, check=True)
        row.update(ffmpeg_command=command, image_sha256=sha256(target),
                   image_bytes=target.stat().st_size)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import numpy as np
    from persona_robot_bench.datasets.ntu120 import NTU120Dataset

    source = ROOT / "data/raw/ntu120/skeletons/S018C003P008R001A061.skeleton"
    samples = json.loads((ROOT / "manifests/ntu120.json").read_text())["samples"]
    sample = next(s for s in samples if s["sample_id"] == "S018C003P008R001A061")
    if sha256(source) != sample["provenance"]["skeleton_sha256"]:
        raise ValueError("Skeleton differs from the selected source manifest")
    positions, states = NTU120Dataset.read_skeleton(source)
    frame = 60
    xyz, tracking = np.asarray(positions[frame]), np.asarray(states[frame])
    # Kinect's 25-joint topology; plot observed X/Y without fitting or smoothing.
    chains = [[0, 1, 20, 2, 3], [20, 4, 5, 6, 7, 21], [6, 22],
              [20, 8, 9, 10, 11, 23], [10, 24],
              [0, 12, 13, 14, 15], [0, 16, 17, 18, 19]]
    colors = {0: "#9ca3af", 1: "#d97706", 2: "#167a85"}
    fig, ax = plt.subplots(figsize=(6.4, 4.8), dpi=100)
    for chain in chains:
        ax.plot(xyz[chain, 0], xyz[chain, 1], color="#64748b", linewidth=2)
    for state, color in colors.items():
        mask = tracking == state
        ax.scatter(xyz[mask, 0], xyz[mask, 1], c=color, s=28, zorder=3)
    ax.set_aspect("equal")
    ax.set_xlabel("Camera X (m)")
    ax.set_ylabel("Camera Y (m)")
    ax.grid(alpha=0.18)
    ax.margins(0.15)
    ax.set_title("Released Kinect skeleton: 25 joints\nP008 / A061 / frame 60", fontsize=12)
    ax.legend(handles=[Line2D([], [], color=c, marker="o", linestyle="None", label=label)
                       for c, label in [(colors[2], "Tracked"), (colors[1], "SDK inferred"),
                                        (colors[0], "Not tracked")]],
              fontsize=8, loc="upper left", bbox_to_anchor=(1.02, 1))
    fig.text(0.5, 0.015, "X-Y projection of released 3D observations; not an RGB overlay",
             ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    target = OUTPUT / "ntu_annotation.png"
    fig.savefig(target, metadata={"Description": "Released NTU skeleton; no predicted joints"})
    plt.close(fig)
    plot = {"dataset": "ntu120", "sample_id": sample["sample_id"],
            "stage": "released_skeleton_xy_projection", "source_file": str(source.relative_to(ROOT)),
            "source_sha256": sha256(source), "source_frame_index_zero_based": frame,
            "image": str(target.relative_to(ROOT)), "image_sha256": sha256(target),
            "image_bytes": target.stat().st_size,
            "plot": "Camera X/Y in meters; all 25 positions and original tracking states; no smoothing",
            "generator": "scripts/build_readme_visuals.py"}
    record["images"] = [row for row in record["images"] if row["image"] != plot["image"]] + [plot]
    record["generator"] = {"path": "scripts/build_readme_visuals.py", "sha256": sha256(Path(__file__))}
    manifest.write_text(json.dumps(record, indent=2) + "\n")
    print(f"Reproduced {len(record['images'])} illustrations from retained artifacts.")


if __name__ == "__main__":
    main()
