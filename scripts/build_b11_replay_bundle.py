#!/usr/bin/env python3
"""Export recorded NTU/Gait3D FK using CPU OpenUSD only.

Requires numpy, scipy and usd-core; never imports Isaac or runs a solver/model.
Use a fresh --output, or --append for new IDs in a verified existing bundle.
--compare-reference gates export against cohort59 samples.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Gf, Sdf, Usd, UsdGeom, UsdUtils


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "examples/real_human/ntu_g1_skeleton_cohort59"
TEMPLATE_ID = "S018C003P044R001A070"
TEMPLATE_SAMPLE = REFERENCE / "samples" / TEMPLATE_ID
DEFAULT_OUTPUT = ROOT / "examples/real_human/b11_replay_cohort20"
ARRAY_SOURCES = {
    "source_frame_indices": "source_frame_indices",
    "root_position_m": "root_position_m",
    "root_quaternion_wxyz": "root_quaternion_wxyz",
    "joint_positions_rad": "joint_positions_rad",
    "joint_names": "joint_names",
    "g1_link_names": "link_names",
    "g1_positions_m": "fk_link_positions_m",
    "g1_quaternions_wxyz": "fk_link_quaternions_wxyz",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(path, value):
    text = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    require("/home/" not in text, "Machine-specific path in output JSON")
    Path(path).write_text(text, encoding="utf-8")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def artifact(path):
    path = Path(path).resolve(strict=True)
    return {"path": path.relative_to(ROOT).as_posix(), "sha256": sha(path)}


def arrays(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key].copy() for key in archive.files}


def matrices(positions, quaternions):
    """Same WXYZ -> column-vector matrix convention as standalone_motion_reader."""
    q = np.asarray(quaternions)
    result = np.zeros(q.shape[:-1] + (4, 4))
    result[..., :3, :3] = Rotation.from_quat(
        q.reshape(-1, 4)[:, [1, 2, 3, 0]]
    ).as_matrix().reshape(q.shape[:-1] + (3, 3))
    result[..., :3, 3] = positions
    result[..., 3, 3] = 1
    return result


def open_recorded_scene(path):
    """Relocate old workstation references in memory, never on disk."""
    layer = Sdf.Layer.CreateAnonymous("recorded_source.usda")
    layer.TransferContent(Sdf.Layer.FindOrOpen(str(path)))

    def relocate(name):
        if not name:
            return name
        if name.startswith("/home/"):
            require("/data/" in name, "Unrecognized original asset root")
            candidate = ROOT / "data" / name.split("/data/", 1)[1]
        elif Path(name).is_absolute():
            candidate = Path(name)
        else:
            candidate = path.parent / name
        candidate = candidate.resolve(strict=True)
        require(candidate.is_relative_to(ROOT), "Source asset outside repository")
        return str(candidate)

    UsdUtils.ModifyAssetPaths(layer, relocate)
    stage = Usd.Stage.Open(layer)
    require(stage is not None, "Cannot compose recorded source scene")
    return stage


def mesh_signature(stage):
    """Compare actual robot geometry, excluding animated placement/physics."""
    result = {}
    for prim in stage.Traverse():
        if str(prim.GetPath()).startswith("/World/G1/") and prim.IsA(UsdGeom.Mesh):
            mesh = UsdGeom.Mesh(prim)
            result[str(prim.GetPath())] = tuple(str(attr.Get()) for attr in (
                mesh.GetPointsAttr(), mesh.GetFaceVertexCountsAttr(),
                mesh.GetFaceVertexIndicesAttr(), mesh.GetNormalsAttr(),
                mesh.GetSubdivisionSchemeAttr(), mesh.GetOrientationAttr(),
                mesh.GetDoubleSidedAttr(),
            ))
    require(bool(result), "Robot geometry is empty")
    return result


def validate_checksums(bundle):
    inventory = read(bundle / "checksums.json")
    require(inventory["algorithm"] == "sha256", "Wrong checksum algorithm")
    names = set()
    for item in inventory["files"]:
        name = item["path"]
        path = (bundle / name).resolve(strict=True)
        require(path.is_relative_to(bundle.resolve()) and not (bundle / name).is_symlink(),
                "Unsafe checksum path")
        require(name not in names and name != "checksums.json", "Duplicate checksum")
        names.add(name)
        require(path.stat().st_size == item["bytes"] and sha(path) == item["sha256"],
                "Checksum failed: " + name)
    actual = {p.relative_to(bundle).as_posix() for p in bundle.rglob("*") if p.is_file()}
    require(names == actual - {"checksums.json"}, "Incomplete checksum inventory")
    return len(names)


def source_inputs(number, index, manifest):
    require(number in index, "Unknown player number")
    row = index[number]
    dataset = row["dataset"]
    require(dataset in ("ntu120", "gait3d"), "Only recorded NTU/Gait3D inputs supported")
    matches = [m for m in manifest if m["sample_id"] == row["sample_id"]]
    require(len(matches) == 1, "Manifest identity is ambiguous")
    entry = matches[0]
    for key in ("sample_id", "user_id", "action"):
        require(entry[key] == row[key], "Index/manifest mismatch: " + key)
    sid = entry["sample_id"]
    fit_dir = ROOT / f"data/v2d/{dataset}/scale100" / sid / "current_quality_run01"
    replay_dir = ROOT / f"data/isaac/{dataset}_scale100" / sid / "current_quality_run01"
    paths = {
        "source_retarget": fit_dir / "retarget_result.json",
        "source_motion": fit_dir / "g1_motion.npz",
        "source_isaac_evidence": replay_dir / "replay_evidence.json",
        "source_scene": replay_dir / "replay_scene.usda",
        "source_video": replay_dir / "replay.mp4",
    }
    if dataset == "gait3d":
        paths.update(source_human_motion=fit_dir / "source_motion.npz",
                     source_sequence_index=fit_dir / "source_sequence_index.json",
                     visual_review=replay_dir / "visual_review.json")
    refs = {key: artifact(path) for key, path in paths.items()}
    fit, replay = read(paths["source_retarget"]), read(paths["source_isaac_evidence"])
    for record in (fit, replay):
        for key in ("sample_id", "user_id", "action"):
            require(record[key] == entry[key], "Source identity mismatch: " + key)
        require(record["source_frames"] == entry["num_frames"], "Source frame mismatch")
        require(record["nominal_playback_fps"] == 30.0, "Unexpected nominal clock")
        require(record["source_timestamps_available"] is False and
                record["timing_is_capture_timing"] is False, "Source clock changed")
    require(fit["status"] == "PASS_KINEMATIC_RETARGET" and
            fit["converged_frames"] == entry["num_frames"], "Incomplete retarget")
    require(replay["status"] == "PASS" and replay["full_sequence_replayed"] is True and
            replay["frames_written"] == entry["num_frames"], "Incomplete recorded replay")
    require(refs["source_retarget"]["sha256"] == replay["retarget_result_sha256"],
            "Retarget evidence binding failed")
    require(refs["source_motion"]["sha256"] == fit["motion_sha256"] == replay["motion_sha256"],
            "Motion evidence binding failed")
    require(refs["source_video"]["sha256"] == replay["video_sha256"], "Video binding failed")
    if dataset == "ntu120":
        require(fit["source_skeleton_sha256"] == replay["source_skeleton_sha256"] ==
                entry["provenance"]["skeleton_sha256"] == sha(ROOT / entry["files"]["skeleton"]),
                "Source skeleton binding failed")
    else:
        require(refs["source_human_motion"]["sha256"] == fit["source_motion_sha256"] ==
                replay["source_motion_sha256"], "Source human-motion binding failed")
        require(refs["source_sequence_index"]["sha256"] == fit["source_sequence_index_sha256"] ==
                replay["source_sequence_index_sha256"] == entry["provenance"]["sequence_index_sha256"] ==
                sha(ROOT / entry["files"]["smpl_sequence_index"]), "Sequence-index binding failed")
        sequence = read(paths["source_sequence_index"])
        for key in ("sample_id", "user_id", "action"):
            require(sequence[key] == entry[key], "Sequence-index identity mismatch: " + key)
        indices = arrays(paths["source_motion"])["source_frame_indices"]
        require(indices.tolist() == entry["source_frame_indices"] == fit["source_frame_indices"] ==
                replay["source_frame_indices"] == [f["frame_index"] for f in sequence["frames"]] ==
                arrays(paths["source_human_motion"])["frame_indices"].tolist(),
                "Original Gait3D frame IDs changed")
        gaps = [{"previous": int(a), "next": int(b)} for a, b in zip(indices[:-1], indices[1:])
                if b != a + 1]
        require(sequence["frame_count"] == len(indices) == entry["num_frames"] and
                np.all(np.diff(indices) > 0), "Invalid source sequence count/order")
        require(gaps == fit["source_frame_gaps"] == replay["source_frame_gaps"],
                "Source-frame gaps changed")
        source = arrays(paths["source_motion"])
        require(np.array_equal(source["source_to_display_rotation"], np.asarray(fit["source_to_display_rotation"])),
                "Display alignment changed")
        require(np.array_equal(source["root_position_m"],
                               np.repeat(source["root_position_m"][:1], len(indices), axis=0)),
                "Expected recorded fixed-root Gait3D motion")
    # Reuse only the explicitly reviewed recorded episode.
    report = read(ROOT / f"reports/{dataset}_expansion100_visual_review.json")
    reviewed = next(r for r in report["samples"] if r["sample_id"] == sid)
    review_path = replay_dir / "visual_review.json"
    review = read(review_path)
    require(reviewed["status"] == "PASS_SAMPLED_RENDER_VISIBILITY" and review["status"] == "PASS",
            "Recorded replay was not accepted by sampled visibility review")
    require(sha(review_path) == reviewed["visual_review"]["sha256"] and
            refs["source_isaac_evidence"]["sha256"] == reviewed["replay_evidence"]["sha256"] and
            refs["source_video"]["sha256"] == reviewed["video"]["sha256"] == review["video_sha256"],
            "Visual review binding failed")
    if dataset == "gait3d":
        require(review["source_frame_gaps"] == fit["source_frame_gaps"] and
                review["source_motion_sha256"] == fit["source_motion_sha256"] and
                review["source_sequence_index_sha256"] == fit["source_sequence_index_sha256"],
                "Gait3D review source binding failed")
    return entry, paths, refs, fit, replay


def export_arrays(source, template, frames, dataset="ntu120"):
    result = {dest: source[src].copy() for dest, src in ARRAY_SOURCES.items()}
    result["target_times_seconds"] = np.arange(frames) / 30.0
    require(set(result) == set(template), "Motion fields differ from 659")
    static = {"joint_names", "g1_link_names"}
    for key, value in result.items():
        expected = template[key]
        shape = expected.shape if key in static else (frames,) + expected.shape[1:]
        require(value.dtype == expected.dtype and value.shape == shape,
                "Motion dtype/shape differs from 659: " + key)
        if key in static:
            require(np.array_equal(value, expected), "Robot link/joint order changed")
        else:
            require(np.isfinite(value).all(), "Nonfinite motion: " + key)
    if dataset == "ntu120":
        require(np.array_equal(result["source_frame_indices"], np.arange(frames)),
                "Source frame order changed")
    else:
        require(dataset == "gait3d" and np.all(np.diff(result["source_frame_indices"]) > 0),
                "Invalid Gait3D source frame order")
        # Retain every original Gait3D array, dtype and shape. The three g1_*
        # aliases and nominal target times keep the standalone reader compatible.
        preserved = {key: value.copy() for key, value in source.items()}
        for key, value in result.items():
            require(key not in preserved or np.array_equal(preserved[key], value),
                    "Compatibility alias conflicts with recorded array: " + key)
            preserved[key] = value
        result = preserved
    return result


def export_scene(path, sample, motion, recorded):
    stage = Usd.Stage.CreateNew(str(path))
    stage.GetRootLayer().subLayerPaths = ["../../../shared/g1_template.usdc"]
    stage.GetRootLayer().documentation = (
        "Animation re-exported from the original hash-bound G1 FK arrays. "
        "CPU transform validation only; no new Isaac run."
    )
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(sample["frames"] - 1)
    stage.SetFramesPerSecond(sample["fps"])
    stage.SetTimeCodesPerSecond(sample["fps"])
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    transforms = matrices(motion["g1_positions_m"], motion["g1_quaternions_wxyz"])
    for link_index, name in enumerate(motion["g1_link_names"].tolist()):
        prim = stage.OverridePrim(sample["actor_prim_paths"]["g1"][name])
        xform = UsdGeom.Xformable(prim)
        op = xform.AddTransformOp(UsdGeom.XformOp.PrecisionDouble, "recordedWorld")
        xform.SetXformOpOrder([op], resetXformStack=True)
        for frame in range(sample["frames"]):
            op.Set(Gf.Matrix4d(transforms[frame, link_index].T.tolist()), Usd.TimeCode(frame))
    camera = UsdGeom.Camera(stage.OverridePrim(sample["camera_prim"]))
    original = UsdGeom.Camera(recorded.GetPrimAtPath(sample["camera_prim"]))
    require(bool(original), "Original replay camera missing")
    for getter in ("GetClippingRangeAttr", "GetFocalLengthAttr", "GetHorizontalApertureAttr",
                   "GetVerticalApertureAttr"):
        getattr(camera, getter)().Set(getattr(original, getter)().Get())
    op = camera.AddTransformOp(UsdGeom.XformOp.PrecisionDouble, "originalCamera")
    op.Set(original.GetLocalTransformation())
    camera.SetXformOpOrder([op])
    stage.GetRootLayer().Save()


def validate_scene(path, sample, motion, source_geometry, recorded):
    stage = Usd.Stage.Open(str(path))
    require(stage is not None, "Exported scene cannot be reopened")
    require(stage.GetStartTimeCode() == 0 and stage.GetEndTimeCode() == sample["frames"] - 1 and
            stage.GetTimeCodesPerSecond() == sample["fps"] and
            stage.GetFramesPerSecond() == sample["fps"] and
            UsdGeom.GetStageMetersPerUnit(stage) == 1 and
            UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.z, "Wrong stage clock/units")
    require(stage.GetRootLayer().subLayerPaths == ["../../../shared/g1_template.usdc"],
            "Wrong shared sublayer")
    expected = matrices(motion["g1_positions_m"], motion["g1_quaternions_wxyz"])
    maximum = 0.0
    for frame in range(sample["frames"]):
        cache = UsdGeom.XformCache(Usd.TimeCode(frame))
        for index, name in enumerate(motion["g1_link_names"].tolist()):
            prim = stage.GetPrimAtPath(sample["actor_prim_paths"]["g1"][name])
            xf = UsdGeom.Xformable(prim)
            require(xf.GetResetXformStack(), "World FK requires resetXformStack")
            attr = prim.GetAttribute("xformOp:transform:recordedWorld")
            require(attr.GetTimeSamples() == list(range(sample["frames"])), "Missing FK frames")
            actual = np.asarray(cache.GetLocalToWorldTransform(prim)).T
            maximum = max(maximum, float(np.max(np.abs(actual - expected[frame, index]))))
    require(maximum == 0.0, "Exported transforms differ from saved FK")
    require(mesh_signature(stage) == source_geometry, "Exported/source geometry differs")
    original_camera = UsdGeom.Xformable(recorded.GetPrimAtPath(sample["camera_prim"]))
    camera = UsdGeom.Xformable(stage.GetPrimAtPath(sample["camera_prim"]))
    require(np.array_equal(np.asarray(camera.GetLocalTransformation()),
                           np.asarray(original_camera.GetLocalTransformation())), "Camera changed")
    layers, assets, missing = UsdUtils.ComputeAllDependencies(Sdf.AssetPath(str(path)))
    bundle = path.parents[3].resolve()
    require(not assets and not missing and all(Path(layer.realPath).resolve().is_relative_to(bundle)
            for layer in layers), "External/unresolved exported dependency")
    require(not any("Physics" in str(schema) for prim in stage.Traverse()
                    for schema in prim.GetAppliedSchemas()), "Physics remains in portable animation")
    return maximum


def field_differences(left, right, path=""):
    if isinstance(left, dict) and isinstance(right, dict):
        result = []
        for key in sorted(left.keys() | right.keys()):
            here = path + "/" + key
            if key not in left or key not in right:
                result.append(here)
            else:
                result.extend(field_differences(left[key], right[key], here))
        return result
    return [] if left == right else [path]


def compare_reference(output, sid):
    old, new = REFERENCE / "samples" / sid, output / "samples" / sid
    require(old.is_dir(), "No reference sample for reproduction")
    result = {}
    for name in ("sample.json", "provenance.json"):
        differences = field_differences(read(old / name), read(new / name))
        require(not differences, name + " field differences: " + str(differences))
        result[name] = {"status": "PASS", "field_differences": differences,
                        "bytes_identical": sha(old / name) == sha(new / name)}
    before, after = arrays(old / "robot_motion.npz"), arrays(new / "robot_motion.npz")
    require(before.keys() == after.keys(), "Reproduction NPZ fields differ")
    for key in before:
        require(before[key].dtype == after[key].dtype and before[key].shape == after[key].shape
                and np.array_equal(before[key], after[key]), "Reproduction array differs: " + key)
    result["robot_motion.npz"] = {"status": "PASS", "arrays_identical": list(before),
                                 "bytes_identical": sha(old / "robot_motion.npz") == sha(new / "robot_motion.npz")}
    stages = [Usd.Stage.Open(str(p / "scene/replay.usda")) for p in (old, new)]
    sample = read(new / "sample.json")
    require(stages[0].GetEndTimeCode() == stages[1].GetEndTimeCode() == sample["frames"] - 1,
            "Reproduction frame count differs")
    maximum = 0.0
    for frame in range(sample["frames"]):
        caches = [UsdGeom.XformCache(Usd.TimeCode(frame)) for _ in stages]
        for path in sample["actor_prim_paths"]["g1"].values():
            for stage in stages:
                require(stage.GetPrimAtPath(path).GetAttribute(
                    "xformOp:transform:recordedWorld").GetTimeSamples() == list(range(sample["frames"])),
                    "Reference time samples differ")
            mats = [np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path)))
                    for cache, stage in zip(caches, stages)]
            maximum = max(maximum, float(np.max(np.abs(mats[0] - mats[1]))))
    require(maximum == 0.0, "Reproduced scene differs from reference transforms")
    require(mesh_signature(stages[0]) == mesh_signature(stages[1]), "Reference geometry differs")
    for attr in stages[0].GetPrimAtPath(sample["camera_prim"]).GetAttributes():
        if attr.GetName().startswith("xformOp:") and attr.GetName() != "xformOp:transform:originalCamera":
            continue  # Inherited unused template ops are covered by shared-file SHA256.
        other = stages[1].GetPrimAtPath(sample["camera_prim"]).GetAttribute(attr.GetName())
        require(attr.Get() == other.Get(), "Reference camera property differs: " + attr.GetName())
    result["scene/replay.usda"] = {"status": "PASS", "frames": sample["frames"],
                                   "all_frame_max_transform_error": maximum,
                                   "bytes_identical": sha(old / "scene/replay.usda") == sha(new / "scene/replay.usda")}
    for name in ("media/replay.mp4",):
        require(sha(old / name) == sha(new / name), "Reference media differs")
        result[name] = {"status": "PASS", "bytes_identical": True}
    result["shared/g1_template.usdc"] = {"status": "PASS", "bytes_identical":
        sha(REFERENCE / "shared/g1_template.usdc") == sha(output / "shared/g1_template.usdc")}
    return result


def build(numbers, output, compare=False, append=False):
    output = output.resolve()
    require(output.is_dir() if append else not output.exists(),
            "--append requires an existing bundle; otherwise use a fresh output")
    require(not output.is_relative_to(REFERENCE) and not REFERENCE.is_relative_to(output),
            "Output overlaps protected reference bundle")
    require(bool(numbers) and len(numbers) == len(set(numbers)), "Require distinct player numbers")
    validate_checksums(REFERENCE)
    index = {row["number"]: row for row in read(ROOT / "motion_player/index.json")["samples"]}
    manifests = {ds: read(ROOT / f"manifests/{ds}.json")["samples"] for ds in ("ntu120", "gait3d")}
    existing_validation = None
    if append:
        validate_checksums(output)
        existing_validation = read(output / "cpu_validation.json")
        require(existing_validation["status"] == "PASS_CPU_POSE_EXPORT_ONLY", "Existing bundle not validated")
        existing_numbers = [row["number"] for row in existing_validation["samples"]]
        require(not set(existing_numbers).intersection(numbers), "Cannot overwrite existing sample IDs")
        for number in numbers:
            require(number in index and not (output / "samples" / index[number]["sample_id"]).exists(),
                    "Unknown or already packaged sample")
    else:
        existing_numbers = []
    all_numbers = sorted(existing_numbers + numbers)
    template_sample, template_prov = read(TEMPLATE_SAMPLE / "sample.json"), read(TEMPLATE_SAMPLE / "provenance.json")
    template_arrays = arrays(TEMPLATE_SAMPLE / "robot_motion.npz")
    # Preflight every source before creating the output directory.
    inputs = [source_inputs(number, index, manifests[index[number]["dataset"]]) for number in numbers]
    template_geometry = mesh_signature(Usd.Stage.Open(str(REFERENCE / "shared/g1_template.usdc")))
    if not append:
        output.mkdir(parents=True)
        (output / "shared").mkdir()
        shutil.copyfile(REFERENCE / "shared/g1_template.usdc", output / "shared/g1_template.usdc")
    require(sha(output / "shared/g1_template.usdc") == sha(REFERENCE / "shared/g1_template.usdc"),
            "Shared template copy differs")
    if not append:
        shutil.copytree(REFERENCE / "licenses", output / "licenses")
    validation = {"status": "PASS_CPU_POSE_EXPORT_ONLY", "scope": (
        f"All {len(all_numbers)} complete animations match existing saved FK; geometry matches original replay; "
        "assets resolve within bundle. No new simulator or task-success trial."
    ), "samples": copy.deepcopy(existing_validation["samples"]) if append else []}
    audit = {"status": "PASS", "numbers": numbers, "model_inference_run": False,
             "new_isaac_run": False, "samples": [], "reference_comparison": {}}
    for number, (entry, paths, refs, fit, replay) in zip(numbers, inputs):
        dataset = index[number]["dataset"]
        manifest = manifests[dataset]
        sid, frames = entry["sample_id"], entry["num_frames"]
        directory = output / "samples" / sid
        (directory / "scene").mkdir(parents=True)
        (directory / "media").mkdir()
        motion = export_arrays(arrays(paths["source_motion"]), template_arrays, frames, dataset)
        np.savez_compressed(directory / "robot_motion.npz", **motion)
        shutil.copyfile(paths["source_video"], directory / "media/replay.mp4")
        require(sha(directory / "media/replay.mp4") == refs["source_video"]["sha256"], "Video copy differs")
        sample = copy.deepcopy(template_sample)
        sample.update(dataset=dataset, sample_id=sid, user_id=entry["user_id"],
            source_subject_id=entry["source_subject_id"], semantic_action=entry["action"],
            instruction=entry["instruction"], explicit_persona=entry["explicit_persona"],
            action_condition=entry["condition"], frames=frames,
            source_frame_indices=motion["source_frame_indices"].tolist(),
            user_history=[{"sample_id": m["sample_id"], "semantic_action": m["action"]}
                          for m in manifest if m["user_id"] == entry["user_id"] and m["sample_id"] != sid],
            motion=f"samples/{sid}/robot_motion.npz", animated_scene=f"samples/{sid}/scene/replay.usda",
            media=[{"path": f"samples/{sid}/media/replay.mp4", "sha256": refs["source_video"]["sha256"]}],
            limitations=replay["limitations"] + template_sample["limitations"][-2:])
        if dataset == "gait3d":
            sample["source_frame_gaps"] = copy.deepcopy(fit["source_frame_gaps"])
            sample["root_position_rule"] = fit["root_position_rule"]
        save(directory / "sample.json", sample)
        recorded = open_recorded_scene(paths["source_scene"])
        source_geometry = mesh_signature(recorded)
        require(source_geometry == template_geometry, "Source geometry differs from NTU59 template")
        export_scene(directory / "scene/replay.usda", sample, motion, recorded)
        error = validate_scene(directory / "scene/replay.usda", sample, motion, source_geometry, recorded)
        provenance = copy.deepcopy(template_prov)
        for key, ref in refs.items():
            provenance.setdefault(key, {}).update(ref)
        provenance["source_isaac_evidence"]["reported_status"] = replay["status"]
        if dataset == "ntu120":
            provenance["source_skeleton_sha256"] = fit["source_skeleton_sha256"]
        else:
            del provenance["source_skeleton_sha256"]
            provenance["source_motion_sha256"] = fit["source_motion_sha256"]
            provenance["source_sequence_index_sha256"] = fit["source_sequence_index_sha256"]
        provenance["source_robot_mjcf_sha256"] = replay["mjcf_sha256"]
        # Preserve the historical signature label only AFTER comparing the actual
        # mesh/topology/normals of this recorded scene to the hash-pinned template.
        provenance["geometry_signature"] = template_prov["geometry_signature"]
        save(directory / "provenance.json", provenance)
        validation["samples"].append({"number": number, "sample_id": sid, "frames": frames,
            "cpu_all_frame_max_transform_error": error, "geometry_signature_matches": True,
            "source_isaac_reported_status": replay["status"], "new_isaac_run": False,
            "task_success": "NOT_EVALUATED", "persona_success": "NOT_EVALUATED"})
        audit["samples"].append({"number": number, "sample_id": sid, "frames": frames,
            "source_frames": fit["source_frames"], "transforms_checked": frames * len(motion["g1_link_names"]),
            "all_frame_max_transform_error": error, "geometry_meshes_compared": len(source_geometry),
            "geometry_signature": provenance["geometry_signature"], "geometry_matches_source": True,
            "shared_template_sha256": sha(output / "shared/g1_template.usdc"),
            "video_sha256": sha(directory / "media/replay.mp4"), "video_copy_identical": True})
        if dataset == "gait3d":
            validation["samples"][-1].update(dataset=dataset,
                source_frame_gaps=copy.deepcopy(sample["source_frame_gaps"]))
            audit["samples"][-1].update(dataset=dataset, source_frame_indices=sample["source_frame_indices"],
                source_frame_gaps=sample["source_frame_gaps"], all_original_arrays_preserved=True,
                nominal_playback_fps=sample["fps"], root_position_rule=fit["root_position_rule"])
        if compare:
            audit["reference_comparison"][str(number)] = compare_reference(output, sid)
    validation["samples"].sort(key=lambda row: row["number"])
    save(output / "cpu_validation.json", validation)
    datasets = sorted({index[n]["dataset"] for n in all_numbers})
    (output / "README.md").write_text(
        "# B11 recorded G1 animation bundle\n\n"
        f"Player numbers: {', '.join(map(str, all_numbers))}. Contains {len(all_numbers)} recorded motion(s) "
        f"from {', '.join(datasets)}.\n\n"
        "Format follows ntu_g1_skeleton_cohort59. Saved FK poses are exported at nominal 30 Hz; "
        "source capture timestamps are unknown. The shared G1 template and original replay videos "
        "are copied byte for byte. Each scene references ../../../shared/g1_template.usdc.\n\n"
        + ("Gait3D uses a fixed robot root and nominal 30 Hz ordered playback, with no source scene, "
           "calibrated floor or measured world path. Original frame IDs and source_frame_gaps are retained; "
           "missing source frames are not interpolated or filled. source_to_display_rotation is archival; "
           "saved FK is already in display space and is not rotated again. All original Gait3D motion arrays "
           "are preserved, with standalone reader aliases and nominal target_times_seconds added.\n\n"
           if "gait3d" in datasets else "") +
        "CPU checks reopen every exported frame and compare every link world transform with saved FK, "
        "compare robot geometry to the recorded source scene, and verify internal asset resolution. "
        "No new Isaac run, retarget solve, rendering or model inference occurred. Task success, persona "
        "success, contact, balance, finger fidelity and source environment reconstruction are not evaluated.\n\n"
        "Source paths in provenance.json are repository relative. All delivered files except checksums.json "
        "are listed in checksums.json. Keep the entire bundle together. Source data access remains governed "
        "by the original NTU academic/Gait3D noncommercial research terms; Unitree notices are in licenses/.\n\n"
        "Build on CPU with NumPy, SciPy and usd-core:\n\n"
        f"    python scripts/build_b11_replay_bundle.py --numbers {' '.join(map(str, all_numbers))}\n\n"
        "Use --output with a fresh scratch directory and --compare-reference to reproduce an existing "
        "cohort59 sample. --append adds only new sample IDs to a verified existing bundle, preserves existing "
        "sample files, and updates the aggregate inventory, validation and README. The player index is never edited.\n",
        encoding="utf-8")
    inventory = {"algorithm": "sha256", "files": []}
    for path in sorted(output.rglob("*")):
        if path.is_file() and path.name != "checksums.json":
            require(b"/home/" not in path.read_bytes(), "Machine-specific path in delivered file")
            inventory["files"].append({"path": path.relative_to(output).as_posix(),
                                       "bytes": path.stat().st_size, "sha256": sha(path)})
    save(output / "checksums.json", inventory)
    audit["checksum_files_verified"] = validate_checksums(output)
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--numbers", nargs="+", type=int, required=True)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--compare-reference", action="store_true")
    parser.add_argument("--append", action="store_true", help="Add new IDs without rewriting existing samples")
    parser.add_argument("--audit-report", type=Path)
    args = parser.parse_args()
    if args.audit_report:
        target = args.audit_report.resolve()
        require(not target.exists() and not target.is_relative_to(REFERENCE),
                "Audit report must be new and outside protected reference")
        require(not target.is_relative_to(args.output.resolve()), "Audit report must be outside bundle")
    audit = build(args.numbers, args.output, args.compare_reference, args.append)
    if args.audit_report:
        args.audit_report.parent.mkdir(parents=True, exist_ok=True)
        save(args.audit_report, audit)
    print(json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
