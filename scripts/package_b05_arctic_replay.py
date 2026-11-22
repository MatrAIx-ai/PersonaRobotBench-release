#!/usr/bin/env python3
"""Package recorded ARCTIC hand/object replays for player numbers 401-403.

CPU only: numpy, scipy, pyarrow and OpenUSD. Never starts Isaac or a model.
Every input is bound to the internal pilot inventory, to the recorded replay
evidence and to the sample/user identity in the player index and the manifest.
The saved hand and object poses are checked against URDF forward kinematics of
the saved joint values and against the recorded simulator readback, then
exported unchanged. Every exported frame and link is reopened and compared.

The result shows two floating Sharpa Wave hands and the ARCTIC object. It has no
G1 body and no table, and it evaluates no physics, task or persona outcome.
The bundle derives from ARCTIC data and stays in the internal channel.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import xml.etree.ElementTree as ET

import numpy as np
import pyarrow.parquet as pq
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, UsdUtils
from scipy.spatial.transform import Rotation


ROOT = Path(__file__).resolve().parents[1]
BUNDLE_NAME = "b05_arctic_replay_cohort3"
DEFAULT_OUTPUT = ROOT / "examples/real_human" / BUNDLE_NAME
NUMBERS = (401, 402, 403)
STATUS = "PARTIAL_KINEMATIC_HAND_OBJECT_ONLY"
EMBODIMENT = "dual Sharpa Wave floating hands"
RECORDED_REPLAY = "data/isaac/arctic_authorized_pilot10"
GROUNDING = "data/v2d/arctic_authorized_pilot/grounding_run01"
OBJECT_URDFS = "data/v2d/arctic_authorized_pilot/human_motion_data/arctic/object_assets/urdfs/arctic"
HAND_URDFS = "examples/real_human/assets/urdfs/sharpawave"
HAND_NOTICES = ("LICENSE", "NOTICE", "README.md")
INVENTORY = "reports/internal_data_delivery/arctic_artifacts.json"
# Package gates, not task thresholds. Saved frames carry float32 precision (unit
# quaternions are off by up to 4.8e-8), which accumulates along a finger chain.
FK_POSITION_LIMIT = 1e-6
FK_ROTATION_LIMIT = 1e-5
READBACK_LIMIT = 1e-5
ARCTIC_NOTICE = """# ARCTIC data notice

The hand trajectories, object trajectories and object geometry in this bundle
derive from the ARCTIC dataset (https://arctic.is.tue.mpg.de/). ARCTIC terms
(https://arctic.is.tue.mpg.de/license.html) require written permission for
third-party distribution. See reports/published_artifacts.md and
docs/internal_pilot_data.md.

This bundle belongs to the internal pilot channel only. It is not cleared for
public hosting or for any third party. Whether derived ARCTIC media may be
committed to a branch outside the pilot channel is an open question for the
V2D lead.
"""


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
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def restored_hand_urdf_sha(path):
    """SHA256 of the URDF as recorded, before the declared packaging edit.

    The repository copy states its only change: one comment line and mesh
    references moved from ../meshes/ to ../../meshes/. Undoing exactly that must
    reproduce the hash in the recorded replay evidence.
    """
    data = Path(path).read_bytes()
    data, removed = re.subn(rb"<!-- PersonaRobotBench packaging modification[^\n]*-->\n", b"", data)
    require(removed == 1, "Hand URDF packaging comment changed")
    return hashlib.sha256(data.replace(b"../../meshes/", b"../meshes/")).hexdigest()


def clip_directory(sample_id):
    require(re.fullmatch(r"s\d\d/[a-z]+_(grab|use)_\d\d", sample_id) is not None,
            "Unexpected ARCTIC sample ID: " + sample_id)
    return sample_id.replace("/", "__")


def pose_matrices(positions, quaternions):
    """Same WXYZ to column-vector convention as standalone_motion_reader."""
    q = np.asarray(quaternions)
    result = np.zeros(q.shape[:-1] + (4, 4))
    result[..., :3, :3] = Rotation.from_quat(
        q.reshape(-1, 4)[:, [1, 2, 3, 0]]
    ).as_matrix().reshape(q.shape[:-1] + (3, 3))
    result[..., :3, 3] = positions
    result[..., 3, 3] = 1
    return result


def parse_urdf(path):
    tree = ET.parse(path).getroot()
    links = [node.get("name") for node in tree.findall("link")]
    joints = []
    for node in tree.findall("joint"):
        origin = node.find("origin")
        local = np.eye(4)
        if origin is not None:
            local[:3, 3] = [float(x) for x in origin.get("xyz", "0 0 0").split()]
            local[:3, :3] = Rotation.from_euler(
                "xyz", [float(x) for x in origin.get("rpy", "0 0 0").split()]).as_matrix()
        axis = node.find("axis")
        joints.append({"name": node.get("name"), "type": node.get("type"),
                       "parent": node.find("parent").get("link"), "child": node.find("child").get("link"),
                       "origin": local,
                       "axis": np.array([float(x) for x in axis.get("xyz").split()]) if axis is not None else None})
    children = {j["child"] for j in joints}
    roots = [name for name in links if name not in children]
    require(len(roots) == 1, "URDF must have one root link")
    return links, joints, roots[0]


def forward_kinematics(path, root_poses, joint_values):
    """All URDF link world matrices for a batch of root poses and joint values."""
    links, joints, root = parse_urdf(path)
    frames = len(root_poses)
    poses = {root: root_poses}
    pending = list(joints)
    while pending:
        ready = [j for j in pending if j["parent"] in poses]
        require(bool(ready), "Disconnected URDF joint tree")
        for joint in ready:
            pending.remove(joint)
            local = np.broadcast_to(joint["origin"], (frames, 4, 4)).copy()
            if joint["type"] in ("revolute", "continuous"):
                require(joint["name"] in joint_values, "No saved value for joint " + joint["name"])
                moved = np.broadcast_to(np.eye(4), (frames, 4, 4)).copy()
                moved[:, :3, :3] = Rotation.from_rotvec(
                    np.outer(joint_values[joint["name"]], joint["axis"])).as_matrix()
                local = local @ moved
            else:
                require(joint["type"] == "fixed", "Unsupported URDF joint type: " + joint["type"])
            poses[joint["child"]] = poses[joint["parent"]] @ local
    require(set(poses) == set(links), "URDF links unreachable")
    return poses


def rotation_difference(left, right):
    return float(np.max(np.abs(left[..., :3, :3] - right[..., :3, :3])))


def position_difference(left, right):
    return float(np.max(np.linalg.norm(left[..., :3, 3] - right[..., :3, 3], axis=-1)))


def load_motion(number, row, inventory):
    """Resolve and verify every recorded input for one player number."""
    sid = row["sample_id"]
    clip = clip_directory(sid)
    expected = {entry["path"]: entry for entry in inventory["files"]}
    consumed = {}

    def bound(relative):
        require(relative in expected, "Not in the internal pilot inventory: " + relative)
        path = ROOT / relative
        require(path.is_file() and not path.is_symlink(), "Missing or symlinked input: " + relative)
        require(path.stat().st_size == expected[relative]["bytes"] and sha(path) == expected[relative]["sha256"],
                "Inventory hash mismatch: " + relative)
        consumed[relative] = expected[relative]["sha256"]
        return path

    replay = f"{RECORDED_REPLAY}/{clip}"
    recorded = [r for r in inventory["samples"] if r["sample_id"] == sid]
    require(len(recorded) == 1 and recorded[0]["replay_directory"] == replay and
            recorded[0]["reported_status"] == "PASS", "Inventory sample row mismatch")
    parquet_names = sorted((ROOT / GROUNDING / clip / "processed").rglob("*.parquet"))
    require(len(parquet_names) == 1, "Expected exactly one processed partition")
    parquet = bound(parquet_names[0].relative_to(ROOT).as_posix())
    evidence_path, result_path = bound(replay + "/replay_evidence.json"), bound(replay + "/result.json")
    review_path, video_path = bound(replay + "/visual_review.json"), bound(replay + "/replay.mp4")
    frames_path, scene_path = bound(replay + "/frame_evidence.jsonl"), bound(replay + "/replay_scene.usda")
    for name, entry in expected.items():
        if name.startswith(replay + "/converted_assets/"):
            bound(name)
    evidence, result, review = read(evidence_path), read(result_path), read(review_path)

    rows = pq.read_table(parquet).to_pylist()
    require(len(rows) == 1, "Expected one sequence/robot row")
    data = rows[0]
    frames = len(data["robot_left_frames"])
    object_name = sid.split("/")[1].split("_")[0]
    require(data["raw_motion_file"] == "dataset/" + sid, "Parquet sample identity mismatch")
    require(f"sequence_id=dataset_{sid.replace('/', '_')}" in parquet.parts and
            "robot_name=sharpa_wave" in parquet.parts, "Parquet partition identity mismatch")
    require(data["object_name"] == evidence["object_name"] == object_name and
            row["action"].split(" ", 1)[1] == object_name, "Object identity mismatch")
    require(data["fps"] == evidence["source_fps"] == review["fps"] == 30.0, "Unexpected nominal clock")

    source_files = evidence["source_files"]
    require(len(source_files) == 1 and source_files[0]["sha256"] == sha(parquet) and
            source_files[0]["path"].split("/grounding_run01/", 1)[1] ==
            parquet.relative_to(ROOT / GROUNDING).as_posix(), "Parquet evidence binding failed")
    require(evidence["status"] == "PASS" and evidence["replay_kind"] == "kinematic_state_replay" and
            evidence["full_sequence_replayed"] is True and evidence["physics_feasibility_evaluated"] is False and
            evidence["robot_embodiment"] == EMBODIMENT, "Recorded evidence is not a full kinematic PASS")
    require(evidence["source_frames"] == evidence["requested_frames"] == evidence["frames_written"] ==
            review["decoded_frames"] == review["source_frames"] == frames, "Frame count mismatch")
    require(evidence["maximum_state_errors"]["position_m"] < READBACK_LIMIT and
            evidence["maximum_state_errors"]["quaternion_component"] < READBACK_LIMIT, "Recorded state error too large")
    require(result["status"] == "PASS" and result["replay_verified"] is True and
            result["full_sequence_replayed"] is True and result["embodiment"] == EMBODIMENT,
            "Recorded result is not a PASS")
    require(review["status"] == "PASS" and review["video_sha256"] == evidence["video_sha256"] == sha(video_path),
            "Video or visual review binding failed")

    hand_urdfs, urdf_identity = {}, {}
    for side in ("left", "right"):
        hand_urdfs[side] = ROOT / HAND_URDFS / f"{side}_sharpa_wave.urdf"
        require(restored_hand_urdf_sha(hand_urdfs[side]) == evidence["urdfs"][side]["sha256"],
                "Hand URDF differs from the recorded one: " + side)
        urdf_identity[side] = {"path": hand_urdfs[side].relative_to(ROOT).as_posix(), "sha256": sha(hand_urdfs[side]),
                               "recorded_sha256": evidence["urdfs"][side]["sha256"],
                               "relation": "Recorded URDF plus the declared packaging edit; undoing it reproduces the hash"}
    object_urdf = ROOT / OBJECT_URDFS / f"{object_name}.urdf"
    require(sha(object_urdf) == evidence["urdfs"]["object"]["sha256"], "Object URDF differs from the recorded one")
    urdf_identity["object"] = {"path": object_urdf.relative_to(ROOT).as_posix(), "sha256": sha(object_urdf)}

    return {"number": number, "row": row, "clip": clip, "replay": replay, "data": data, "frames": frames,
            "evidence": evidence, "review": review, "parquet": parquet, "frames_path": frames_path,
            "scene_path": scene_path, "evidence_path": evidence_path, "result_path": result_path,
            "review_path": review_path, "video_path": video_path, "hand_urdfs": hand_urdfs,
            "object_urdf": object_urdf, "urdf_identity": urdf_identity, "consumed": consumed,
            "object_name": object_name}


def check_kinematics(item):
    """URDF FK of saved joints, and recorded readback, against the saved poses."""
    data, frames = item["data"], item["frames"]
    report = {"frames": frames, "hands": {}, "limits": {"fk_position_m": FK_POSITION_LIMIT, "fk_rotation_matrix": FK_ROTATION_LIMIT, "readback": READBACK_LIMIT}}
    item["poses"] = {}
    for side in ("left", "right"):
        names = data[side + "_robot_frame_names"]
        saved = np.asarray(data[f"robot_{side}_frames"], dtype=np.float64)
        require(saved.shape == (frames, len(names), 7) and np.isfinite(saved).all(), "Saved hand frames malformed")
        joint_names = data[side + "_robot_finger_joint_names"]
        values = np.asarray(data[f"robot_{side}_finger_joints"], dtype=np.float64)
        require(values.shape == (frames, len(joint_names)), "Saved joints malformed")
        root = pose_matrices(np.asarray(data[f"robot_{side}_wrist_position"], dtype=np.float64),
                             np.asarray(data[f"robot_{side}_wrist_wxyz"], dtype=np.float64))
        all_links, joints, root_name = parse_urdf(item["hand_urdfs"][side])
        computed = forward_kinematics(item["hand_urdfs"][side], root,
                                      {name: values[:, i] for i, name in enumerate(joint_names)})
        # Fingertip pads have no saved frame. They are rigid, so their meshes
        # stay with the nearest saved parent link.
        links = [name for name in all_links if name in names]
        unsaved = [name for name in all_links if name not in names]
        require(all(j["type"] == "fixed" for j in joints if j["child"] in unsaved),
                "A moving URDF link has no saved frame")
        indices = [names.index(name) for name in links]
        positions, quaternions = saved[:, indices, :3], saved[:, indices, 3:]
        matrices = pose_matrices(positions, quaternions)
        position_error = rotation_error = 0.0
        for offset, name in enumerate(links):
            position_error = max(position_error, position_difference(computed[name], matrices[:, offset]))
            rotation_error = max(rotation_error, rotation_difference(computed[name], matrices[:, offset]))
        require(position_error <= FK_POSITION_LIMIT and rotation_error <= FK_ROTATION_LIMIT,
                f"Saved {side} hand frames differ from URDF FK: {position_error} m, {rotation_error}")
        item["poses"][side] = {"links": links, "positions": positions, "quaternions": quaternions}
        report["hands"][side] = {"root_link": root_name, "links_checked": len(links),
                                 "rigid_links_without_saved_frame": unsaved,
                                 "transforms_checked": frames * len(links),
                                 "max_fk_position_error_m": position_error, "max_fk_rotation_matrix_error": rotation_error}
    names = data["object_body_names"]
    require(list(names) == ["bottom", "top"], "Unexpected object body order")
    positions = np.asarray(data["object_body_position"], dtype=np.float64)
    quaternions = np.asarray(data["object_body_wxyz"], dtype=np.float64)
    require(positions.shape == (frames, 2, 3) and quaternions.shape == (frames, 2, 4) and
            np.isfinite(positions).all() and np.isfinite(quaternions).all(), "Saved object poses malformed")
    matrices = pose_matrices(positions, quaternions)
    links, joints, root_name = parse_urdf(item["object_urdf"])
    require(root_name == "bottom" and sorted(links) == ["bottom", "top"] and len(joints) == 1, "Unexpected object URDF")
    articulation = np.asarray(data["object_articulation"], dtype=np.float64)
    computed = forward_kinematics(item["object_urdf"], matrices[:, 0], {joints[0]["name"]: articulation})
    position_error = position_difference(computed["top"], matrices[:, 1])
    rotation_error = rotation_difference(computed["top"], matrices[:, 1])
    require(position_error <= FK_POSITION_LIMIT and rotation_error <= FK_ROTATION_LIMIT,
            f"Saved object lid differs from URDF FK: {position_error} m, {rotation_error}")
    root_matrices = np.zeros((frames, 4, 4))
    root_matrices[:, :3, :3] = Rotation.from_rotvec(
        np.asarray(data["object_root_axis_angle"], dtype=np.float64)).as_matrix()
    root_matrices[:, :3, 3] = np.asarray(data["object_root_position"], dtype=np.float64)
    root_matrices[:, 3, 3] = 1
    root_position_error = position_difference(root_matrices, matrices[:, 0])
    root_rotation_error = rotation_difference(root_matrices, matrices[:, 0])
    require(root_position_error <= FK_POSITION_LIMIT and root_rotation_error <= FK_ROTATION_LIMIT,
            f"Saved object base differs from its root pose: {root_position_error} m, {root_rotation_error}")
    item["poses"]["object"] = {"links": list(names), "positions": positions, "quaternions": quaternions}
    report["object"] = {"links_checked": 2, "transforms_checked": frames * 2, "max_fk_position_error_m": position_error,
                        "max_fk_rotation_matrix_error": rotation_error,
                        "max_base_vs_root_position_error_m": root_position_error,
                        "max_base_vs_root_rotation_matrix_error": root_rotation_error,
                        "articulation_range_rad": [float(articulation.min()), float(articulation.max())]}

    records = [json.loads(line) for line in item["frames_path"].read_text(encoding="utf-8").splitlines()]
    require([r["source_frame"] for r in records] == list(range(frames)), "Frame evidence is not complete and ordered")
    position_error = quaternion_error = 0.0
    reference = {"left": (np.asarray(data["robot_left_wrist_position"]), np.asarray(data["robot_left_wrist_wxyz"])),
                 "right": (np.asarray(data["robot_right_wrist_position"]), np.asarray(data["robot_right_wrist_wxyz"])),
                 "object": (positions[:, 0], quaternions[:, 0])}
    for actor, (where, how) in reference.items():
        observed = np.asarray([r["actors"][actor]["position"] for r in records])
        turned = np.asarray([r["actors"][actor]["orientation_wxyz"] for r in records])
        position_error = max(position_error, float(np.max(np.abs(observed - where))))
        same = np.sum(turned * how, axis=-1, keepdims=True) >= 0
        quaternion_error = max(quaternion_error, float(np.max(np.abs(np.where(same, turned, -turned) - how))))
    require(position_error <= READBACK_LIMIT and quaternion_error <= READBACK_LIMIT,
            f"Recorded readback differs from saved poses: {position_error}, {quaternion_error}")
    report["recorded_readback"] = {"frames": len(records), "max_position_component_error_m": position_error,
                                   "max_quaternion_component_error": quaternion_error}
    return report


def open_recorded_scene(item):
    """Relocate the workstation references in memory, never on disk."""
    scene = item["scene_path"]
    layer = Sdf.Layer.CreateAnonymous("recorded_arctic_source.usda")
    layer.TransferContent(Sdf.Layer.FindOrOpen(str(scene)))
    seen = []

    def relocate(name):
        require("/converted_assets/" in name, "Unknown external asset reference: " + name)
        target = (scene.parent / "converted_assets" / name.split("/converted_assets/", 1)[1]).resolve(strict=True)
        require(target.is_relative_to((scene.parent / "converted_assets").resolve()), "Asset outside clip")
        require(target.relative_to(ROOT).as_posix() in item["consumed"], "Asset not hash bound: " + name)
        seen.append(name)
        return str(target)

    UsdUtils.ModifyAssetPaths(layer, relocate)
    require(len(seen) == 3, "Expected the left hand, right hand and object references")
    stage = Usd.Stage.Open(layer)
    require(stage is not None and not stage.GetCompositionErrors(), "Cannot compose recorded scene")
    return stage


def mesh_record(mesh_prim, owner_prim, cache):
    """Geometry plus the rigid placement of a mesh in its owning link frame."""
    mesh = UsdGeom.Mesh(mesh_prim)
    offset = np.asarray(cache.GetLocalToWorldTransform(mesh_prim)) @ np.linalg.inv(
        np.asarray(cache.GetLocalToWorldTransform(owner_prim)))
    return {"points": mesh.GetPointsAttr().Get(), "counts": mesh.GetFaceVertexCountsAttr().Get(),
            "indices": mesh.GetFaceVertexIndicesAttr().Get(), "normals": mesh.GetNormalsAttr().Get(),
            "normal_interpolation": mesh.GetNormalsInterpolation(),
            "subdivision": mesh.GetSubdivisionSchemeAttr().Get(), "orientation": mesh.GetOrientationAttr().Get(),
            "double_sided": mesh.GetDoubleSidedAttr().Get(), "offset": np.round(offset, 12) + 0.0}


def array_bytes(value):
    return b"" if value is None else np.asarray(value).tobytes()


def signature(record):
    h = hashlib.sha256()
    for key in ("points", "counts", "indices", "normals", "offset"):
        h.update(array_bytes(record[key]))
    h.update(repr((record["normal_interpolation"], record["subdivision"], record["orientation"],
                   record["double_sided"])).encode())
    return h.hexdigest()


def diffuse_color(prim):
    """Display color from the recorded material's own diffuseColor input."""
    material = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
    require(bool(material), "Recorded mesh has no material: " + str(prim.GetPath()))
    value = material.GetInput("diffuseColor")
    require(bool(value) and value.Get() is not None, "Recorded material has no color: " + str(prim.GetPath()))
    return tuple(float(x) for x in value.Get())


def recorded_geometry(stage, actor, links):
    """Visual meshes of one actor keyed by owning link and mesh name.

    A prim belongs to the deepest link reached by walking down the recorded
    hierarchy through distinct URDF link names. Guide collision meshes and
    physics are not part of the portable animation.
    """
    base = stage.GetPrimAtPath(f"/World/{actor}/Geometry")
    require(bool(base), "Recorded actor has no geometry: " + actor)
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    records, colors = {}, {}
    for prim in Usd.PrimRange(base, Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh) or UsdGeom.Imageable(prim).ComputePurpose() != UsdGeom.Tokens.default_:
            continue
        parts = prim.GetPath().MakeRelativePath(base.GetPath()).pathString.split("/")
        owner = None
        depth = 0
        for depth, part in enumerate(parts):
            if part not in links or part == owner:
                break
            owner = part
        require(owner in links, "Mesh without a link owner: " + str(prim.GetPath()))
        owner_path = base.GetPath().AppendPath("/".join(parts[:depth]))
        key = (owner, prim.GetName())
        require(key not in records, "Duplicate visual mesh name in link: " + str(key))
        records[key] = mesh_record(prim, stage.GetPrimAtPath(owner_path), cache)
        colors[key] = diffuse_color(prim)
    require(bool(records), "Recorded actor has no visual meshes: " + actor)
    return records, colors


def write_template(path, actors):
    """Static geometry layer: /World/<actor>/<link>/<mesh>, no physics."""
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    for actor, (links, records, colors) in actors.items():
        UsdGeom.Xform.Define(stage, f"/World/{actor}")
        for link in links:
            UsdGeom.Xform.Define(stage, f"/World/{actor}/{link}")
        for (link, name), record in sorted(records.items()):
            mesh = UsdGeom.Mesh.Define(stage, f"/World/{actor}/{link}/{name}")
            mesh.CreatePointsAttr(record["points"])
            mesh.CreateFaceVertexCountsAttr(record["counts"])
            mesh.CreateFaceVertexIndicesAttr(record["indices"])
            if record["normals"] is not None:
                mesh.CreateNormalsAttr(record["normals"])
                mesh.SetNormalsInterpolation(record["normal_interpolation"])
            mesh.CreateSubdivisionSchemeAttr(record["subdivision"])
            mesh.CreateOrientationAttr(record["orientation"])
            mesh.CreateDoubleSidedAttr(record["double_sided"])
            mesh.CreateDisplayColorAttr([Gf.Vec3f(*colors[(link, name)])])
            op = mesh.AddTransformOp(UsdGeom.XformOp.PrecisionDouble, "linkOffset")
            op.Set(Gf.Matrix4d(record["offset"].tolist()))
    stage.GetRootLayer().Save()


def copy_authored(source, target):
    for attribute in source.GetAuthoredAttributes():
        value = attribute.Get()
        if value is None or attribute.GetNumTimeSamples():
            continue
        require(not isinstance(value, Sdf.AssetPath) or not value.path, "Camera or light uses an external asset")
        target.CreateAttribute(attribute.GetName(), attribute.GetTypeName(), attribute.IsCustom()).Set(value)


def export_scene(path, item, templates):
    frames, poses = item["frames"], item["poses"]
    stage = Usd.Stage.CreateNew(str(path))
    stage.GetRootLayer().subLayerPaths = [f"../../../shared/{name}" for name in templates]
    stage.GetRootLayer().documentation = (
        "Saved ARCTIC hand and object poses exported from hash-bound recorded data. "
        "Kinematic display only; no physics, task or persona evaluation.")
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(frames - 1)
    stage.SetFramesPerSecond(30.0)
    stage.SetTimeCodesPerSecond(30.0)
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    for actor, motion in poses.items():
        transforms = pose_matrices(motion["positions"], motion["quaternions"])
        for index, link in enumerate(motion["links"]):
            xform = UsdGeom.Xformable(stage.OverridePrim(f"/World/{actor}/{link}"))
            op = xform.AddTransformOp(UsdGeom.XformOp.PrecisionDouble, "recordedWorld")
            xform.SetXformOpOrder([op], resetXformStack=True)
            for frame in range(frames):
                op.Set(Gf.Matrix4d(transforms[frame, index].T.tolist()), Usd.TimeCode(frame))
    recorded = open_recorded_scene(item)
    for name in ("/World/Camera", "/World/Light", "/World/Sun"):
        source = recorded.GetPrimAtPath(name)
        require(bool(source), "Recorded scene has no " + name)
        copy_authored(source, stage.DefinePrim(name, source.GetTypeName()))
    stage.GetRootLayer().Save()


def validate_scene(path, bundle, item, expected_geometry):
    stage = Usd.Stage.Open(str(path))
    require(stage is not None and not stage.GetCompositionErrors(), "Exported scene cannot be reopened")
    frames = item["frames"]
    require(stage.GetStartTimeCode() == 0 and stage.GetEndTimeCode() == frames - 1 and
            stage.GetTimeCodesPerSecond() == 30.0 and stage.GetFramesPerSecond() == 30.0 and
            UsdGeom.GetStageMetersPerUnit(stage) == 1 and UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.z,
            "Wrong stage clock or units")
    maximum, transforms_checked = 0.0, 0
    paths = {}
    for actor, motion in item["poses"].items():
        expected = pose_matrices(motion["positions"], motion["quaternions"])
        prims = [stage.GetPrimAtPath(f"/World/{actor}/{link}") for link in motion["links"]]
        paths[actor] = {link: str(prim.GetPath()) for link, prim in zip(motion["links"], prims)}
        for prim in prims:
            require(UsdGeom.Xformable(prim).GetResetXformStack(), "World FK requires resetXformStack")
            require(prim.GetAttribute("xformOp:transform:recordedWorld").GetTimeSamples() == list(range(frames)),
                    "Missing FK frames: " + str(prim.GetPath()))
        for frame in range(frames):
            cache = UsdGeom.XformCache(Usd.TimeCode(frame))
            for index, prim in enumerate(prims):
                actual = np.asarray(cache.GetLocalToWorldTransform(prim)).T
                maximum = max(maximum, float(np.max(np.abs(actual - expected[frame, index]))))
                transforms_checked += 1
    require(maximum == 0.0, f"Exported transforms differ from saved poses: {maximum}")
    meshes = 0
    for actor, motion in item["poses"].items():
        records, colors = expected_geometry[actor]
        for (link, name), record in records.items():
            prim = stage.GetPrimAtPath(f"/World/{actor}/{link}/{name}")
            require(bool(prim) and prim.IsA(UsdGeom.Mesh), "Missing exported mesh")
            exported = mesh_record(prim, prim.GetParent(), UsdGeom.XformCache(Usd.TimeCode(0)))
            require(signature(exported) == signature(record), f"Exported geometry differs: {link}/{name}")
            shown = UsdGeom.Mesh(prim).GetDisplayColorAttr().Get()
            require(len(shown) == 1 and tuple(float(x) for x in shown[0]) == colors[(link, name)],
                    f"Exported color differs: {link}/{name}")
            meshes += 1
    require(meshes == sum(1 for prim in stage.Traverse() if prim.IsA(UsdGeom.Mesh)), "Unexpected extra meshes")
    recorded = open_recorded_scene(item)
    camera, original = stage.GetPrimAtPath("/World/Camera"), recorded.GetPrimAtPath("/World/Camera")
    require(np.array_equal(np.asarray(UsdGeom.Xformable(camera).ComputeLocalToWorldTransform(0)),
                           np.asarray(UsdGeom.Xformable(original).ComputeLocalToWorldTransform(0))), "Camera moved")
    for name in ("focalLength", "horizontalAperture", "verticalAperture", "clippingRange"):
        require(camera.GetAttribute(name).Get() == original.GetAttribute(name).Get(), "Camera changed: " + name)
    eye = np.asarray(UsdGeom.Xformable(camera).ComputeLocalToWorldTransform(0))[3, :3]
    require(float(np.max(np.abs(eye - np.asarray(item["evidence"]["camera_eye"])))) < READBACK_LIMIT,
            "Camera differs from the recorded evidence")
    layers, assets, missing = UsdUtils.ComputeAllDependencies(Sdf.AssetPath(str(path)))
    require(not assets and not missing and all(Path(layer.realPath).resolve().is_relative_to(bundle.resolve())
            for layer in layers), "External or unresolved exported dependency")
    require(not any("Physics" in str(schema) or "Physx" in str(schema) for prim in stage.Traverse()
                    for schema in prim.GetAppliedSchemas()), "Physics remains in portable animation")
    require(not any(prim.GetTypeName().startswith("Physics") for prim in stage.Traverse()), "Physics prim present")
    return {"all_frame_max_transform_error": maximum, "transforms_checked": transforms_checked,
            "meshes_compared_to_recorded_scene": meshes}, paths


def validate_checksums(bundle):
    inventory = read(bundle / "checksums.json")
    require(inventory["algorithm"] == "sha256", "Wrong checksum algorithm")
    names = set()
    for item in inventory["files"]:
        path = (bundle / item["path"]).resolve(strict=True)
        require(path.is_relative_to(bundle.resolve()) and not (bundle / item["path"]).is_symlink(), "Unsafe path")
        require(item["path"] not in names and item["path"] != "checksums.json", "Duplicate checksum")
        names.add(item["path"])
        require(path.stat().st_size == item["bytes"] and sha(path) == item["sha256"], "Checksum failed: " + item["path"])
    actual = {p.relative_to(bundle).as_posix() for p in bundle.rglob("*") if p.is_file()}
    require(names == actual - {"checksums.json"}, "Incomplete checksum inventory")
    return len(names)


def export_arrays(item):
    data, frames = item["data"], item["frames"]
    result = {"source_frame_indices": np.arange(frames), "target_times_seconds": np.arange(frames) / 30.0}
    for actor, motion in item["poses"].items():
        result[actor + "_link_names"] = np.array(motion["links"])
        result[actor + "_positions_m"] = motion["positions"]
        result[actor + "_quaternions_wxyz"] = motion["quaternions"]
    for side in ("left", "right"):
        result[side + "_joint_names"] = np.array(data[side + "_robot_finger_joint_names"])
        result[side + "_joint_positions_rad"] = np.asarray(data[f"robot_{side}_finger_joints"], dtype=np.float64)
    result["object_articulation_rad"] = np.asarray(data["object_articulation"], dtype=np.float64)
    return result


def preflight(numbers):
    require(bool(numbers) and len(numbers) == len(set(numbers)), "Require distinct player numbers")
    require(set(numbers) <= set(NUMBERS), "This packager covers B05 ARCTIC IDs 401-403 only")
    index = {row["number"]: row for row in read(ROOT / "motion_player/index.json")["samples"]}
    manifest = read(ROOT / "manifests/arctic.json")["samples"]
    inventory = read(ROOT / INVENTORY)
    items = []
    for number in numbers:
        row = index[number]
        require(row["number"] == number and row["dataset"] == "arctic" and
                row["key"] == "arctic/" + row["sample_id"], "Index identity mismatch")
        require(row["sample_id"].split("/")[0] == row["user_id"], "Index user does not match sample")
        matches = [m for m in manifest if m["sample_id"] == row["sample_id"]]
        require(len(matches) == 1, "Manifest identity is ambiguous")
        for key in ("sample_id", "user_id", "action"):
            require(matches[0][key] == row[key], "Index/manifest mismatch: " + key)
        item = load_motion(number, row, inventory)
        item["entry"] = matches[0]
        span = matches[0]["end_time"] - matches[0]["start_time"]
        require(abs(item["frames"] / 30.0 - span) <= 1 / 30.0, "Manifest duration differs from frame count")
        item["kinematics"] = check_kinematics(item)
        items.append(item)
    return items


def build(numbers, output):
    output = output.resolve()
    items = preflight(numbers)
    # Geometry must be the same in every recorded clip before it may be shared.
    geometry, template_links, colors_by_template = [], {}, {}
    for item in items:
        recorded = open_recorded_scene(item)
        actors = {}
        for actor, motion in item["poses"].items():
            actors[actor] = recorded_geometry(recorded, actor, motion["links"])
        geometry.append(actors)
    hands = geometry[0]
    objects = {}
    for item, actors in zip(items, geometry):
        for actor in ("left", "right"):
            require({k: signature(v) for k, v in actors[actor][0].items()} ==
                    {k: signature(v) for k, v in hands[actor][0].items()}, "Hand geometry differs between clips")
        known = objects.setdefault(item["object_name"], actors["object"])
        require({k: signature(v) for k, v in actors["object"][0].items()} ==
                {k: signature(v) for k, v in known[0].items()}, "Object geometry differs within a class")

    output.mkdir(parents=True, exist_ok=False)
    (output / "shared").mkdir()
    (output / "licenses").mkdir()
    for name in HAND_NOTICES:
        shutil.copyfile(ROOT / HAND_URDFS / name, output / "licenses" / f"SharpaWave-{name}")
    (output / "licenses/ARCTIC-NOTICE.md").write_text(ARCTIC_NOTICE, encoding="utf-8")
    first = items[0]["poses"]
    write_template(output / "shared/sharpa_dual_hands.usdc", {
        side: (first[side]["links"], hands[side][0], hands[side][1]) for side in ("left", "right")})
    for name, (records, colors) in objects.items():
        write_template(output / f"shared/object_{name}.usdc", {"object": (["bottom", "top"], records, colors)})

    validation = {"status": "PASS_CPU_POSE_EXPORT_ONLY", "scope": (
        "All frames of every link match saved poses; saved poses match URDF FK of saved joints and the recorded "
        "readback; geometry matches the recorded scene; assets resolve within the bundle. "
        "No new simulator or task trial."), "samples": []}
    audit = {"status": "PASS", "numbers": numbers, "model_inference_run": False, "new_isaac_run": False,
             "bundle": BUNDLE_NAME, "samples": []}
    for item, actors in zip(items, geometry):
        row, entry, evidence = item["row"], item["entry"], item["evidence"]
        sid, clip = row["sample_id"], item["clip"]
        directory = output / "samples" / clip
        (directory / "scene").mkdir(parents=True)
        np.savez_compressed(directory / "motion.npz", **export_arrays(item))
        templates = ["sharpa_dual_hands.usdc", f"object_{item['object_name']}.usdc"]
        scene = directory / "scene/replay.usdc"
        export_scene(scene, item, templates)
        result, paths = validate_scene(scene, output, item, actors)
        sample = {
            "schema_version": 1, "dataset": "arctic", "sample_id": sid, "user_id": entry["user_id"],
            "source_subject_id": entry["user_id"], "semantic_action": entry["action"],
            "object_name": item["object_name"], "embodiment": EMBODIMENT + "; no G1 body",
            "frames": item["frames"], "fps": 30.0, "actors": ["left", "right", "object"],
            "actor_prim_paths": paths, "camera_prim": "/World/Camera",
            "motion": f"samples/{clip}/motion.npz", "animated_scene": f"samples/{clip}/scene/replay.usdc",
            "shared_layers": ["shared/" + name for name in templates],
            "overall_status": STATUS, "physics_evaluated": False,
            "task_success": "NOT_EVALUATED", "persona_success": "NOT_EVALUATED",
            "source_timing": "Original ordered frames at the nominal 30 Hz; no capture timestamps supplied.",
            "history_scope": "Anonymous subject ID and coarse sequence label only; released gender is not copied here.",
            "distribution": "internal_pilot_only",
            "limitations": [
                "Two floating robot hands and the ARCTIC object; no G1 body, table or support.",
                "Saved kinematic states; hand-object contact, grasp, lift and balance are not evaluated.",
                "Replay proves neither task success nor persona success.",
                "Derived from ARCTIC data; third-party distribution needs written permission.",
            ],
        }
        save(directory / "sample.json", sample)
        references = {
            "source_motion": item["parquet"], "source_isaac_evidence": item["evidence_path"],
            "source_result": item["result_path"], "source_visual_review": item["review_path"],
            "source_frame_evidence": item["frames_path"], "source_scene": item["scene_path"],
            "source_video": item["video_path"],
        }
        provenance = {key: {"path": path.relative_to(ROOT).as_posix(), "sha256": sha(path)}
                      for key, path in references.items()}
        provenance.update({
            "inventory": INVENTORY, "inventory_sha256": sha(ROOT / INVENTORY),
            "inputs_bound_to_inventory": len(item["consumed"]),
            "converted_assets_sha256": {name: value for name, value in sorted(item["consumed"].items())
                                        if "/converted_assets/" in name},
            "urdfs": item["urdf_identity"],
            "recorded_status": evidence["status"], "recorded_replay_kind": evidence["replay_kind"],
            "video_not_copied": "The recorded replay.mp4 stays in its pilot location, bound by hash above.",
            "packager": "scripts/package_b05_arctic_replay.py",
        })
        save(directory / "provenance.json", provenance)
        validation["samples"].append({
            "number": item["number"], "sample_id": sid, "user_id": entry["user_id"], "frames": item["frames"],
            "cpu_all_frame_max_transform_error": result["all_frame_max_transform_error"],
            "transforms_checked": result["transforms_checked"], "kinematics": item["kinematics"],
            "new_isaac_run": False, "task_success": "NOT_EVALUATED", "persona_success": "NOT_EVALUATED"})
        audit["samples"].append({"number": item["number"], "sample_id": sid, "user_id": entry["user_id"], **result,
                                 "inputs_bound_to_inventory": len(item["consumed"]), "kinematics": item["kinematics"]})
    save(output / "cpu_validation.json", validation)
    (output / "README.md").write_text(
        "# B05 recorded ARCTIC hand and object replay bundle\n\n"
        f"Player numbers: {', '.join(map(str, numbers))}. "
        "Dual Sharpa Wave floating hands and the ARCTIC object, no G1 body and no table. "
        f"Status {STATUS}.\n\n"
        "Saved poses are exported unchanged at the nominal 30 Hz; capture timestamps are not available. "
        "Geometry comes from the recorded replay scene of each clip, without collision guides or physics. "
        "The packager binds every input to reports/internal_data_delivery/arctic_artifacts.json and the recorded "
        "replay evidence, checks saved poses against URDF forward kinematics and the recorded readback, and reopens "
        "every exported frame and link. See cpu_validation.json.\n\n"
        "The package records no task, contact, persona, physics or model result.\n\n"
        "Derived from ARCTIC data: internal pilot channel only, see licenses/ARCTIC-NOTICE.md. "
        "Recorded replay videos are not copied; provenance.json binds them by hash.\n\n"
        "Build on CPU with NumPy, SciPy, pyarrow and OpenUSD:\n\n"
        f"    python scripts/package_b05_arctic_replay.py --numbers {' '.join(map(str, numbers))}\n",
        encoding="utf-8")
    inventory = {"algorithm": "sha256", "files": []}
    for path in sorted(output.rglob("*")):
        if path.is_file() and path.name != "checksums.json":
            require(b"/home/" not in path.read_bytes(), "Machine-specific path in delivered file: " + path.name)
            inventory["files"].append({"path": path.relative_to(output).as_posix(),
                                       "bytes": path.stat().st_size, "sha256": sha(path)})
    save(output / "checksums.json", inventory)
    audit["checksum_files_verified"] = validate_checksums(output)
    audit["bundle_bytes"] = sum(entry["bytes"] for entry in inventory["files"])
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--numbers", nargs="+", type=int, default=list(NUMBERS))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--preflight-only", action="store_true", help="Run identity, hash and FK gates; write nothing")
    parser.add_argument("--audit-report", type=Path)
    args = parser.parse_args()
    if args.preflight_only:
        print(json.dumps([{"number": item["number"], "sample_id": item["row"]["sample_id"],
                           "inputs_bound_to_inventory": len(item["consumed"]), "kinematics": item["kinematics"]}
                          for item in preflight(args.numbers)], indent=2))
        return
    if args.audit_report:
        target = args.audit_report.resolve()
        require(not target.exists(), "Audit report must be new")
        require(not target.is_relative_to(args.output.resolve()), "Audit report must be outside the bundle")
    audit = build(args.numbers, args.output)
    if args.audit_report:
        args.audit_report.parent.mkdir(parents=True, exist_ok=True)
        save(args.audit_report, audit)
    print(json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
