#!/usr/bin/env python3
"""Fetch one author-released ARCTIC example and prepare V2D object assets.

Only the named sequence and one object are downloaded. MANO model weights are
not downloaded; their separate licensed files must be supplied for native FK.
Source files remain untouched, with loader-layout symlinks and a generated URDF.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import urllib.request
import xml.etree.ElementTree as ET

REVISION = "92fb30785da8938dc37328987f430eeaff0e9097"
BASE = f"https://raw.githubusercontent.com/zdchan/artigrasp/{REVISION}/"
FILES = [
    "README.md", "LICENSE.md",
    "rsc/mano_double/s7/box_grab_01.mano.npy",
    "rsc/arctic/box/s7/box_grab_01.object.npy",
    "rsc/arctic/box/box.urdf",
    *[f"rsc/arctic/box/{part}_watertight_tiny.{ext}"
      for part in ("top", "bottom") for ext in ("obj", "stl")],
]


def link_existing(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() or destination.is_symlink():
        if destination.resolve() != source.resolve():
            raise FileExistsError(destination)
    else:
        destination.symlink_to(source.resolve())


def prepare(root: Path) -> dict:
    raw = root / "raw" / "arctic_artigrasp"
    hmd = root / "v2d" / "direct3d_first" / "human_motion_data"
    records = []
    for name in FILES:
        path = raw / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            with urllib.request.urlopen(BASE + name, timeout=60) as response:
                payload = response.read()
            # Refuse pointers, HTML error pages, or empty payloads.
            if not payload or payload.startswith(b"version https://git-lfs"):
                raise ValueError(f"Not a real released asset: {name}")
            if name.endswith(".npy") and not payload.startswith(b"\x93NUMPY"):
                raise ValueError(f"Not NumPy data: {name}")
            temporary = path.with_suffix(path.suffix + ".partial")
            temporary.write_bytes(payload)
            temporary.replace(path)
        payload = path.read_bytes()
        records.append({"source_url": BASE + name, "source_path": name,
                        "local_path": str(path), "bytes": len(payload),
                        "sha256": hashlib.sha256(payload).hexdigest()})

    # Keep the released s7 spelling; do not silently assert the s07 mapping.
    ds = hmd / "arctic" / "dataset" / "s7"
    for suffix, src in (("mano", "rsc/mano_double/s7"),
                        ("object", "rsc/arctic/box/s7")):
        name = f"box_grab_01.{suffix}.npy"
        link_existing(raw / src / name, ds / name)
    assets = hmd / "arctic" / "object_assets"
    for part in ("bottom", "top"):
        for ext in ("obj", "stl"):
            name = f"{part}_watertight_tiny.{ext}"
            link_existing(raw / "rsc/arctic/box" / name,
                          assets / "meshes/arctic/box" / name)
    urdf = ET.parse(raw / "rsc/arctic/box/box.urdf")
    rel = "../../meshes/arctic/box"
    for mesh in urdf.findall(".//mesh"):
        mesh.set("filename", f"{rel}/{Path(mesh.attrib['filename']).name}")
    mj = ET.SubElement(urdf.getroot(), "mujoco")
    ET.SubElement(mj, "compiler", meshdir=rel)
    destination = assets / "urdfs/arctic/box.urdf"
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = ET.tostring(urdf.getroot(), encoding="unicode") + "\n"
    if destination.exists() and destination.read_text() != payload:
        raise FileExistsError(f"Generated URDF differs; preserve and inspect: {destination}")
    if not destination.exists():
        destination.write_text(payload)
    result = {
        "dataset": "ARCTIC", "distribution": "ArtiGrasp author release",
        "source_subject_id": "s7", "sample_id": "s7/box_grab_01",
        "semantic_action": "grab", "object": "box",
        "canonical_arctic_subject_mapping": "not asserted; source spelling preserved",
        "source_revision": REVISION,
        "license": "ARCTIC non-commercial scientific research; no redistribution",
        "license_url": "https://arctic.is.tue.mpg.de/license.html",
        "distribution_license_url": BASE + "LICENSE.md",
        "source_project_url": "https://eth-ait.github.io/artigrasp/",
        "notes": [
            "ArtiGrasp LICENSE retains original resource licenses; its code MIT license does not relicense ARCTIC data.",
            "Only one published hand/object parameter sequence and its box object were downloaded.",
            "No MANO model, body SMPL-X sequence, RGB, or inferred participant metadata is included.",
            "This record establishes acquired source artifacts, not completed retargeting or Isaac replay.",
        ],
        "hmd_root": str(hmd), "artifacts": records,
        "derived_urdf": {"path": str(destination),
                         "sha256": hashlib.sha256(payload.encode()).hexdigest(),
                         "transformation": "mesh path rewrite and MuJoCo meshdir only"},
    }
    (raw / "provenance.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path(__file__).resolve().parents[1] / "data")
    args = parser.parse_args()
    result = prepare(args.data_root.resolve())
    print(json.dumps({"sample_id": result["sample_id"], "files": len(result["artifacts"]),
                      "downloaded_or_cached_bytes": sum(r["bytes"] for r in result["artifacts"]),
                      "hmd_root": result["hmd_root"]}, indent=2))


if __name__ == "__main__":
    main()
