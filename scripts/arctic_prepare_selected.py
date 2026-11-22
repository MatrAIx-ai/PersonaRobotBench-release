#!/usr/bin/env python3
"""Prepare the ten selected ARCTIC sequences without copying licensed raw data.

Run with .venv-direct3d/bin/python after arctic_authorized_acquire.py. The optional
--update-manifest also validates the real parameter arrays and released per-ID
metadata before marking the nine new official examples as locally available.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import urllib.request
import xml.etree.ElementTree as ET

import numpy as np

REVISION = "92fb30785da8938dc37328987f430eeaff0e9097"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit_object_units(raw, author, objects):
    """Check author metric visual meshes against official millimeter templates."""
    import trimesh
    from scipy.spatial import cKDTree
    checks = []
    for obj in objects:
        tree = ET.parse(author / f"rsc/arctic/{obj}/{obj}.urdf")
        joint = tree.find("./joint[@name='rotation']")
        assert joint is not None
        axis = np.fromstring(joint.find("axis").attrib["xyz"], sep=" ")
        origin = np.fromstring(joint.find("origin").attrib["xyz"], sep=" ")
        assert np.array_equal(axis, [0, 0, -1]) and np.array_equal(origin, [0, 0, 0])
        for part in ("bottom", "top"):
            official = raw / f"meta/object_vtemplates/{obj}/{part}.obj"
            author_mesh = author / f"rsc/arctic/{obj}/{part}_watertight_tiny.stl"
            a = np.asarray(trimesh.load(official, process=False).vertices) / 1000.0
            b = np.asarray(trimesh.load(author_mesh, process=False).vertices)
            distances = cKDTree(b).query(a)[0]
            bounds_error = float(np.max(np.abs(np.stack([a.min(0), a.max(0)]) - np.stack([b.min(0), b.max(0)]))))
            assert bounds_error < 1e-6 and np.percentile(distances, 95) < 1e-6
            checks.append({"object": obj, "part": part,
                           "official_mesh_sha256": sha256(official), "author_visual_mesh_sha256": sha256(author_mesh),
                           "official_template_unit": "millimeter", "author_visual_mesh_unit": "meter",
                           "official_vertices": len(a), "author_stl_vertices_including_duplicates": len(b),
                           "bounds_max_difference_m": bounds_error,
                           "nearest_author_vertex_median_m": float(np.median(distances)),
                           "nearest_author_vertex_p95_m": float(np.percentile(distances, 95)),
                           "nearest_author_vertex_max_m": float(np.max(distances)),
                           "articulation_axis": axis.tolist(), "hinge_origin_m": origin.tolist(),
                           "status": "PASS"})
    return checks


def link(source, destination):
    if not source.is_file():
        raise FileNotFoundError(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() or destination.is_symlink():
        if destination.resolve() != source.resolve():
            raise FileExistsError(destination)
    else:
        destination.symlink_to(source.resolve())


def prepare(root, update_manifest=False):
    manifest_path = root / "manifests/arctic.json"
    manifest = json.loads(manifest_path.read_text())
    hmd = root / "data/v2d/arctic_authorized_pilot/human_motion_data"
    raw = root / "data/raw/arctic_authorized"
    author = root / "data/raw/arctic_artigrasp"
    selected = [r for r in manifest["samples"] if r["user_id"] in {"s01", "s02"}]
    object_names = sorted({r["sample_id"].split("/")[1].split("_")[0] for r in selected})
    assets = hmd / "arctic/object_assets"
    object_records = []
    for obj in object_names:
        for filename in [f"{obj}.urdf"] + [f"{p}_watertight_tiny.{e}" for p in ("bottom", "top") for e in ("obj", "stl")]:
            source = f"rsc/arctic/{obj}/{filename}"
            path = author / source
            url = f"https://raw.githubusercontent.com/zdchan/artigrasp/{REVISION}/{source}"
            if not path.exists():
                payload = urllib.request.urlopen(url, timeout=60).read()
                if not payload or payload.startswith(b"version https://git-lfs"):
                    raise ValueError(f"Invalid author asset: {source}")
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(payload)
            object_records.append({"source_url": url, "source_revision": REVISION,
                                   "source_path": source, "local_path": str(path.relative_to(root)),
                                   "bytes": path.stat().st_size, "sha256": sha256(path)})
            if path.suffix != ".urdf":
                link(path, assets / "meshes/arctic" / obj / filename)
        tree = ET.parse(author / f"rsc/arctic/{obj}/{obj}.urdf")
        meshdir = f"../../meshes/arctic/{obj}"
        for mesh in tree.findall(".//mesh"):
            mesh.set("filename", f"{meshdir}/{Path(mesh.attrib['filename']).name}")
        mj = ET.SubElement(tree.getroot(), "mujoco")
        ET.SubElement(mj, "compiler", meshdir=meshdir)
        destination = assets / f"urdfs/arctic/{obj}.urdf"
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = ET.tostring(tree.getroot(), encoding="unicode") + "\n"
        if destination.exists() and destination.read_text() != payload:
            raise FileExistsError(destination)
        if not destination.exists():
            destination.write_text(payload)
    (author / "authorized_pilot_objects_provenance.json").write_text(json.dumps(object_records, indent=2) + "\n")
    for side in ("LEFT", "RIGHT"):
        link(root / f"data/raw/licensed_models/mano_v1_2/models/MANO_{side}.pkl",
             hmd / f"mano/models/MANO_{side}.pkl")
    for suffix, subdir in (("mano", "mano_double"), ("object", "arctic/box")):
        link(author / f"rsc/{subdir}/s7/box_grab_01.{suffix}.npy",
             hmd / f"arctic/dataset/s7/box_grab_01.{suffix}.npy")
    ready = ["s7/box_grab_01"]
    for record in selected:
        sid = record["sample_id"]
        if all((raw / f"raw_seqs/{sid}.{suffix}.npy").is_file() for suffix in ("mano", "object")):
            for suffix in ("mano", "object"):
                link(raw / f"raw_seqs/{sid}.{suffix}.npy", hmd / f"arctic/dataset/{sid}.{suffix}.npy")
            ready.append(sid)
    if not update_manifest:
        return {"hmd_root": str(hmd), "ready_sequences": ready}
    if len(ready) != 10:
        raise RuntimeError(f"Expected exactly ten complete selected sequences; got {len(ready)}")
    acquisition = json.loads((raw / "acquisition.json").read_text())
    object_unit_checks = audit_object_units(raw, author, object_names)
    meta_path = raw / "meta/misc.json"
    meta = json.loads(meta_path.read_text())
    validation = []
    for record in selected:
        sid, uid = record["sample_id"], record["user_id"]
        obj_name = sid.split("/")[1].split("_")[0]
        paths = {kind: raw / f"raw_seqs/{sid}.{suffix}.npy" for kind, suffix in (
            ("motion", "mano"), ("articulated_object_motion", "object"),
            ("smplx_body_motion", "smplx"), ("ego_camera_calibration", "egocam.dist"))}
        hands = np.load(paths["motion"], allow_pickle=True).item()
        obj = np.load(paths["articulated_object_motion"], allow_pickle=False)
        body = np.load(paths["smplx_body_motion"], allow_pickle=True).item()
        camera = np.load(paths["ego_camera_calibration"], allow_pickle=True).item()
        n = len(obj)
        assert n > 1 and obj.shape == (n, 7) and np.isfinite(obj).all()
        for side in ("left", "right"):
            for key, expected in (("rot", (n, 3)), ("pose", (n, 45)), ("trans", (n, 3)), ("shape", (10,))):
                array = np.asarray(hands[side][key])
                assert array.shape == expected and np.isfinite(array).all(), (sid, side, key, array.shape)
            assert len(hands[side]["fitting_err"]) == n and np.isfinite(hands[side]["fitting_err"]).all()
        for key, array in body.items():
            arr = np.asarray(array)
            if np.issubdtype(arr.dtype, np.number):
                assert np.isfinite(arr).all(), (sid, "smplx", key)
        assert np.asarray(body["transl"]).shape == (n, 3)
        assert np.asarray(camera["R_k_cam_np"]).shape == (n, 3, 3)
        assert np.asarray(camera["T_k_cam_np"]).shape == (n, 3, 1)
        for key, value in camera.items():
            arr = np.asarray(value)
            if np.issubdtype(arr.dtype, np.number):
                assert np.isfinite(arr).all(), (sid, "camera", key)
        previous = record["provenance"].get("original_catalog_provenance") or {
            k: record[k] for k in ("source_file", "provenance")}
        selected_sources = [r for r in acquisition["files"] if any(r["local_path"] == str(path.relative_to(root)) for path in paths.values())]
        subject_template = raw / f"meta/subject_vtemplates/{uid}.obj"
        meta_sources = [r for r in acquisition["files"] if r["local_path"] in {
            str(meta_path.relative_to(root)), str(subject_template.relative_to(root))}
            or f"/object_vtemplates/{obj_name}/" in r["local_path"]]
        obj_sources = [r for r in object_records if f"/arctic/{obj_name}/" in r["local_path"]]
        assert len(selected_sources) == 4
        for item in selected_sources + meta_sources + obj_sources:
            assert sha256(root / item["local_path"]) == item["sha256"]
        files = {key: str(path.relative_to(root)) for key, path in paths.items()}
        files.update({"object_mesh_bottom": str((author / f"rsc/arctic/{obj_name}/bottom_watertight_tiny.obj").relative_to(root)),
                      "object_mesh_top": str((author / f"rsc/arctic/{obj_name}/top_watertight_tiny.obj").relative_to(root)),
                      "object_urdf": str((author / f"rsc/arctic/{obj_name}/{obj_name}.urdf").relative_to(root)),
                      "personalized_body_template": str(subject_template.relative_to(root)),
                      "subject_metadata": str(meta_path.relative_to(root))})
        subject_meta = meta[uid]
        gender = subject_meta.get("gender")
        if gender is not None:
            record["explicit_persona"] = {"demographics": {"gender": gender}}
            record["available_user_metadata"] = ["gender"]
            record["persona_evidence"] = {"demographics": {
                "source_url": next(r["archive_url"] for r in meta_sources if r["local_path"] == str(meta_path.relative_to(root))),
                "mapping": "participant_id", "source_subject_id": uid,
                "source_file": files["subject_metadata"], "sha256": sha256(meta_path),
                "json_path": f"$.{uid}.gender", "released_value": gender,
                "scope": "participant_level_released_metadata"}}
        record.update({"source_subject_id": uid, "source_file": files["motion"],
                       "start_time": 0.0, "end_time": n / 30.0,
                       "available_modalities": ["mano", "articulated_object_motion", "object_mesh", "smplx", "camera_calibration", "personalized_body_template"],
                       "media_status": "media_verified", "files": files,
                       "license": "ARCTIC non-commercial scientific research license; separate MANO/SMPL-X model licenses."})
        record["target"] = {"behavior": {"kind": "observed_human_object_manipulation", "semantic_action": record["action"]},
                            "motion": {"kind": "released_human_object_motion", "human_hand_parameters_file": files["motion"],
                                       "object_state_file": files["articulated_object_motion"], "retargeted": False}}
        record["metadata"] = {"source_kind": "released_human_data", "instruction_source": None}
        record["provenance"] = {
            "distribution": "Official authorized ARCTIC v1_0 release",
            "source_subject_id": uid, "source_sequence_name": sid.split("/")[1],
            "semantic_label_basis": "Official sequence filename object_intent_repetition; coarse grab/use label only.",
            "source_files": selected_sources + meta_sources + obj_sources,
            "source_acquisition": "data/raw/arctic_authorized/acquisition.json",
            "source_acquisition_sha256": sha256(raw / "acquisition.json"),
            "original_catalog_provenance": previous,
            "license_url": "https://arctic.is.tue.mpg.de/license.html",
            "units": {"mano_global_translation": "meters, consumed unchanged by official V2D loader",
                      "object_translation_columns_4_to_6": "millimeters; V2D divides by 1000",
                      "official_object_templates": "millimeters; ArtiGrasp loader templates are meters",
                      "object_articulation_and_axis_angle": "radians"},
            "timing": {"frame_count": n, "frame_range_zero_based_half_open": [0, n], "fps": 30.0,
                       "fps_source": "External V2D arctic_loader.py ARCTIC_FPS=30; nominal loader playback timing, not independently released capture timestamps",
                       "duration_seconds": n / 30.0, "duration_definition": "Half-open nominal playback duration frame_count/30"},
            "user_metadata_policy": "Only released per-subject misc.json gender mapping is used; no age, ethnicity, nationality, handedness or expertise inferred.",
            "object_template_units_validation": "reports/arctic_authorized_acquisition.json#object_template_checks",
            "explicit_persona_provenance": {"demographics.gender": {"file": files["subject_metadata"], "sha256": sha256(meta_path),
                                                                      "json_path": f"$.{uid}.gender", "value": gender}},
            "missing_modalities": ["rgb", "depth"],
            "validation": {"released_hand_object_body_parameters": "PASS", "frame_count": n,
                           "camera_pose_frame_count": n, "retarget": "separate grounding report", "isaac": "separate grounding report"}}
        validation.append({"sample_id": sid, "frames": n, "gender_mapping": gender,
                           "source_file_count": len(selected_sources + meta_sources + obj_sources), "status": "PASS"})
    manifest.update({"status": "media_verified", "indexed_count": 10, "media_verified_count": 10,
                     "access_notes": [
                         "Ten locally verified selected sequences: nine official authorized ARCTIC release samples plus the previously acquired author-distributed s7 example.",
                         "Selected members acquired via authenticated HTTP ranges; no full archive, images, or unselected sequences retained.",
                         "Official s01/s02 IDs and author-release s7 spelling are preserved; no s7-to-s07 alias is asserted.",
                         "Released meta/misc.json explicitly maps gender to s01/s02; only those actual mappings populate explicit_persona. s7 remains unlabelled.",
                         "MANO/SMPL-X parameter files are released motion; model weights are separately licensed. No new RGB reconstruction performed.",
                         "Retarget and Isaac execution are documented separately; local source availability does not imply physical contact validation."]})
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return {"status": "PASS", "hmd_root": str(hmd), "ready_sequences": ready,
            "validation": validation, "transfers": acquisition["transfers"],
            "object_template_checks": object_unit_checks,
            "selected_source_member_count": len(acquisition["files"]),
            "selected_source_bytes": sum(r["bytes"] for r in acquisition["files"]),
            "author_object_asset_bytes": sum(r["bytes"] for r in object_records)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--update-manifest", action="store_true")
    args = p.parse_args()
    result = prepare(args.root.resolve(), args.update_manifest)
    if args.update_manifest:
        (args.root / "reports/arctic_authorized_acquisition.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
