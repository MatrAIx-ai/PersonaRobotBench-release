"""Source-bound FK tracks for rendering accepted motions in a separate room.

No IK, anatomy generation, or physical interaction is performed. Recorded
world-space link transforms drive the existing converted actor meshes. One
constant proper SE(3) may place the complete sample in an unrelated reference
room; the same transform applies to every hand, object part, or body link.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from scene_pilot_attach import canonical_dataset, load_verified_plan, v2d_source_identity


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _verify(path, expected):
    path = Path(path).resolve()
    if not path.is_file() or sha256(path) != expected:
        raise ValueError(f"Source artifact hash mismatch: {path}")
    return path


def _poses(names, positions, quaternions, frames):
    names = list(names)
    p, q = np.asarray(positions, float), np.asarray(quaternions, float)
    if (not names or len(names) != len(set(names)) or any(not isinstance(n, str) or not n for n in names)
            or p.shape != (frames, len(names), 3) or q.shape != (frames, len(names), 4)
            or not np.isfinite(p).all() or not np.isfinite(q).all()
            or not np.allclose(np.linalg.norm(q, axis=-1), 1., atol=1e-5, rtol=0)):
        raise ValueError("Require unique link names and finite, normalized per-frame FK poses")
    return names, p, q


@dataclass
class ActorTrack:
    converted_usd: str
    link_names: list[str]
    positions: np.ndarray
    quaternions_wxyz: np.ndarray
    provenance: dict


@dataclass
class MotionTracks:
    fps: float
    frame_count: int
    actors: dict[str, ActorTrack]
    metadata: dict
    source_frame_indices: np.ndarray
    source_timestamps_seconds: np.ndarray | None

    @property
    def bounds(self):
        cloud = np.concatenate([a.positions.reshape(-1, 3) for a in self.actors.values()])
        return {"min": cloud.min(0).tolist(), "max": cloud.max(0).tolist(),
                "scope": "all physical link origins over all source frames; not mesh bounds"}

    @property
    def playback_times_seconds(self):
        return np.arange(self.frame_count, dtype=float) / self.fps


def complete_urdf_fk(urdf, recorded_names, recorded_frames):
    """Retain measured FK, expanding only original URDF fixed-link offsets.

    The hand recordings contain 23 articulated links; the converted hands also
    have 10 fixed elastomer/fingertip links. Their positions follow exact fixed
    URDF joints, not a new estimated motion. Missing movable-link FK is rejected.
    """
    frames = np.asarray(recorded_frames, float)
    if frames.ndim != 3 or frames.shape[2] != 7:
        raise ValueError("Expected recorded xyz+wxyz link frames")
    names, p, q = _poses(recorded_names, frames[..., :3], frames[..., 3:], len(frames))
    tree = ET.parse(urdf).getroot()
    links = [n.attrib["name"] for n in tree.findall("link")]
    if not links or len(set(links)) != len(links):
        raise ValueError("URDF must contain unique physical links")
    known = {name: (p[:, names.index(name)], q[:, names.index(name)]) for name in links if name in names}
    expanded = []
    while set(links) - set(known):
        progress = False
        for joint in tree.findall("joint"):
            parent, child = joint.find("parent").attrib["link"], joint.find("child").attrib["link"]
            if child in known or parent not in known or joint.get("type") != "fixed":
                continue
            origin = joint.find("origin")
            attrs = {} if origin is None else origin.attrib
            xyz = np.fromstring(attrs.get("xyz", "0 0 0"), sep=" ")
            rpy = np.fromstring(attrs.get("rpy", "0 0 0"), sep=" ")
            if xyz.shape != (3,) or rpy.shape != (3,) or not np.isfinite([xyz, rpy]).all():
                raise ValueError("Invalid fixed URDF joint transform")
            parent_p, parent_q = known[parent]
            parent_rot = Rotation.from_quat(parent_q, scalar_first=True)
            known[child] = (parent_p + parent_rot.apply(xyz),
                            (parent_rot * Rotation.from_euler("xyz", rpy)).as_quat(scalar_first=True))
            expanded.append(child)
            progress = True
        if not progress:
            raise ValueError("Missing source FK for movable or disconnected URDF links: "
                             + ", ".join(sorted(set(links) - set(known))))
    positions = np.stack([known[n][0] for n in links], axis=1)
    quaternions = np.stack([known[n][1] for n in links], axis=1)
    return links, positions, quaternions, expanded


def _actor(usd, names, positions, quaternions, frames, provenance):
    names, positions, quaternions = _poses(names, positions, quaternions, frames)
    usd = Path(usd).resolve()
    if not usd.is_file():
        raise ValueError(f"Missing accepted converted USD: {usd}")
    return ActorTrack(str(usd), names, positions, quaternions,
                      {**provenance, "converted_usd_sha256_at_load": sha256(usd)})


def _matching_artifact(artifacts, digest):
    matches = {str(Path(x["path"]).resolve()) for x in artifacts if x["sha256"] == digest}
    if len(matches) != 1:
        raise ValueError("Need exactly one recorded artifact path for accepted source hash")
    return _verify(matches.pop(), digest)


def _legacy_signing_context(binding_path, binding, report, artifacts):
    """Bind an old complete signing replay without inventing a scene plan.

    The wrapper records only provenance references. Its referenced replay must
    already be complete and passing; the current manifest row must still agree
    with the immutable source descriptor, original video and prediction chain.
    """
    if set(binding) != {"schema", "accepted_replay", "sample_manifest"}:
        raise ValueError("Legacy signing binding accepts references only, not a replay status or scene")
    dataset = canonical_dataset(report.get("source_dataset"))
    if dataset not in ("autsl", "wlasl") or report.get("scene_environment"):
        raise ValueError("Legacy manifest binding is only for signing replays without a scene plan")
    manifest_path = _verify(**dict(path=binding["sample_manifest"]["path"],
                                   expected=binding["sample_manifest"]["sha256"]))
    manifest = json.loads(manifest_path.read_text())
    if canonical_dataset(manifest.get("dataset")) != dataset:
        raise ValueError("Legacy replay dataset conflicts with manifest")
    samples = [s for s in manifest["samples"] if s["sample_id"] == report.get("sample_id")]
    if len(samples) != 1 or samples[0]["user_id"] != report.get("user_id"):
        raise ValueError("Legacy replay requires the exact released sample/user identity")
    sample = samples[0]
    if sample["action"] != report.get("semantic_action"):
        raise ValueError("Legacy replay action conflicts with manifest")
    candidates = []
    for artifact in artifacts:
        path = Path(artifact["path"])
        if path.suffix == ".json":
            value = json.loads(path.read_text())
            if value.get("status") == "PASS_POSITION_IK_AND_URDF_FK":
                candidates.append((path, value))
    if len(candidates) != 1:
        raise ValueError("Legacy signing replay requires exactly one bound hand retarget report")
    retarget_path, retarget = candidates[0]
    body_path = _matching_artifact(artifacts, retarget["source_result_sha256"])
    motion_path = _matching_artifact(artifacts, retarget["output_sha256"])
    body = json.loads(body_path.read_text())
    descriptor_path = body_path.parent.parent / "selected_cameras_1.json"
    _verify(descriptor_path, body["source_descriptor_sha256"])
    descriptor = json.loads(descriptor_path.read_text())
    for document in (retarget, body, descriptor):
        if canonical_dataset(document.get("source_dataset")) != dataset:
            raise ValueError("Legacy source-chain dataset mismatch")
    # Preserve missing persona fields and released variation conditions. A
    # newer 100-row manifest may add samples, but cannot relabel the old row.
    original = descriptor["source_sample"]
    for key in ("sample_id", "user_id", "action", "explicit_persona", "condition"):
        default = {} if key in ("explicit_persona", "condition") else None
        if sample.get(key, default) != original.get(key, default):
            raise ValueError(f"Legacy manifest changed source sample field: {key}")
    from signing_artifacts import verify_signing_source_chain, require_exact_replay_dependencies
    checked = verify_signing_source_chain(sample, descriptor_path.parent, body_path.parent, retarget_path.parent)
    require_exact_replay_dependencies(report, checked["replay_dependencies"])
    if (checked["original_frame_count"] != report["source_frames"]
            or body.get("status") != "PASS_RGB_BODY_HANDS_ONLY"
            or Path(retarget["output_file"]).is_absolute()
            or (retarget_path.parent / retarget["output_file"]).resolve() != motion_path):
        raise ValueError("Legacy replay source coverage/output mismatch")
    _verify(report["video"], report["video_sha256"])
    timestamp_ref = descriptor["views"][0]
    timestamp_path = _verify(timestamp_ref["selected_timestamps_file"], timestamp_ref["selected_timestamps_sha256"])
    with np.load(timestamp_path, allow_pickle=False) as clock, np.load(motion_path, allow_pickle=False) as motion:
        expected_times = (clock["source_timestamp_ns"] - clock["source_timestamp_ns"][0]) / 1e9
        if (not np.array_equal(motion["source_frame_indices"], clock["source_frame_index"])
                or not np.array_equal(motion["source_timestamp_ns"], clock["source_timestamp_ns"])
                or not np.array_equal(motion["timestamps_seconds"], expected_times)):
            raise ValueError("Legacy robot motion changed the original source frame clock")
    return {"source_motion_sha256": retarget["output_sha256"],
            "sample_manifest": str(manifest_path), "sample_manifest_sha256": sha256(manifest_path),
            "sample": sample, "source_descriptor": {"path": str(descriptor_path), "sha256": sha256(descriptor_path)},
            "binding_evidence": {"path": str(binding_path), "sha256": sha256(binding_path)},
            "limitations": ["Legacy signing manifest binding adds no source environment, new reconstruction or replay result."]}


def load_motion_tracks(replay_evidence_path):
    """Load one complete accepted scene replay's original motion, verifying hashes.

    No Isaac application is imported. The evidence's embedded authored-scene
    plan supplies hash-bound paths, and source identities are rechecked against
    the released manifest. Metadata distinguishes observed video PTS from
    nominal body/ARCTIC playback clocks.
    """
    input_path = Path(replay_evidence_path).resolve()
    evidence_path = input_path
    report = json.loads(evidence_path.read_text())
    legacy_binding = None
    if report.get("schema") == "legacy_signing_replay_binding":
        legacy_binding = report
        evidence_path = _verify(report["accepted_replay"]["path"], report["accepted_replay"]["sha256"])
        report = json.loads(evidence_path.read_text())
    count = report.get("source_frames")
    if (report.get("status") != "PASS" or type(count) is not int or count < 2
            or report.get("frames_written") != count or report.get("requested_frames") != count
            or report.get("full_sequence_replayed") is not True):
        raise ValueError("Require a passing complete accepted replay, not a partial attempt")
    scene = report.get("scene_environment") or {}
    plan_path = None
    if legacy_binding is None:
        if not scene:
            raise ValueError("Replay without scene plan needs an explicit legacy signing manifest binding")
        plan_path = _verify(scene["plan_file"], scene["plan_sha256"])
        plan = json.loads(plan_path.read_text())
        if plan != scene["plan"]:
            raise ValueError("Recorded scene plan differs from its hash-bound file")
    dataset = canonical_dataset(report.get("source_dataset"))
    fps = float(report.get("source_fps", report.get("nominal_playback_fps", 0)))
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("Need positive finite accepted playback fps")
    artifacts = []
    for item in report.get("source_files", []):
        path = _verify(item["path"], item["sha256"])
        artifacts.append({"path": str(path), "sha256": item["sha256"]})
    if legacy_binding is not None:
        plan = _legacy_signing_context(input_path, legacy_binding, report, artifacts)
    actors = {}
    times = None
    source_indices = np.arange(count, dtype=np.int64)
    timing_kind = "declared_replay_fps_only; source capture timestamps unavailable in accepted motion"
    verified_identity = {}
    if dataset in ("arctic", "actionsense"):
        import pyarrow.parquet as pq
        motion = _matching_artifact(artifacts, plan["source_motion_sha256"])
        rows = pq.read_table(motion).to_pylist()
        if len(rows) != 1:
            raise ValueError("Require one original sequence partition")
        row = rows[0]
        verified_identity = v2d_source_identity(row, [motion])
        if not np.isclose(float(row["fps"]), fps, rtol=0, atol=1e-8):
            raise ValueError("Source/accepted replay timing disagrees")
        for side in ("left", "right"):
            urdf = _verify(report["urdfs"][side]["path"], report["urdfs"][side]["sha256"])
            names, positions, quats, expanded = complete_urdf_fk(
                urdf, row[f"{side}_robot_frame_names"], row[f"robot_{side}_frames"])
            actors[side] = _actor(report["converted_assets"][side], names, positions, quats, count,
                {"urdf": str(urdf), "urdf_sha256": sha256(urdf), "fixed_links_expanded_from_urdf": expanded,
                 "motion_sha256": sha256(motion)})
        urdf = _verify(report["urdfs"]["object"]["path"], report["urdfs"]["object"]["sha256"])
        positions, quats = np.asarray(row["object_body_position"]), np.asarray(row["object_body_wxyz"])
        object_names = row["object_body_names"]
        names, positions, quats, expanded = complete_urdf_fk(
            urdf, object_names, np.concatenate([positions, quats], axis=-1))
        actors["object"] = _actor(report["converted_assets"]["object"], names, positions, quats, count,
            {"urdf": str(urdf), "urdf_sha256": sha256(urdf), "object_name": row["object_name"],
             "fixed_links_expanded_from_urdf": expanded, "motion_sha256": sha256(motion),
             "articulation_preserved": bool(report["articulated_object"])})
    elif dataset in ("autsl", "wlasl"):
        motion = _matching_artifact(artifacts, plan["source_motion_sha256"])
        source_report_path = _verify(motion.parent / "result.json",
            next(x["sha256"] for x in artifacts if Path(x["path"]).resolve() == (motion.parent / "result.json").resolve()))
        source = json.loads(source_report_path.read_text())
        if source.get("status") != "PASS_POSITION_IK_AND_URDF_FK" or source["output_sha256"] != sha256(motion):
            raise ValueError("Unverified signing retarget")
        verified_identity = {k: source[k] for k in ("source_dataset", "sample_id", "user_id")}
        with np.load(motion, allow_pickle=False) as data:
            times = np.asarray(data["timestamps_seconds"], float).copy()
            source_indices = np.asarray(data["source_frame_indices"]).copy()
            for side in ("left", "right"):
                urdf = _verify(report["urdfs"][side]["path"], report["urdfs"][side]["sha256"])
                names, positions, quats, expanded = complete_urdf_fk(
                    urdf, data[f"{side}_frame_names"].tolist(), data[f"{side}_frames_wxyz"])
                actors[side] = _actor(report["converted_assets"][side], names, positions, quats, count,
                    {"urdf": str(urdf), "urdf_sha256": sha256(urdf), "fixed_links_expanded_from_urdf": expanded,
                     "motion_sha256": sha256(motion)})
        timing_kind = source["timestamp_clock"]
    elif dataset in ("ntu120", "gait3d"):
        recorded = plan["source_artifacts"]
        motion = _matching_artifact(recorded, report["motion_sha256"])
        source_report_path = _matching_artifact(recorded, report["retarget_result_sha256"])
        source = json.loads(source_report_path.read_text())
        if source.get("status") != "PASS_KINEMATIC_RETARGET" or source["motion_sha256"] != sha256(motion):
            raise ValueError("Unverified body retarget")
        verified_identity = {k: source[k] for k in ("sample_id", "user_id")}
        verified_identity["source_dataset"] = source.get("source_dataset", dataset)
        with np.load(motion, allow_pickle=False) as data:
            source_indices = np.asarray(data["source_frame_indices"]).copy()
            actors["g1"] = _actor(report["converted_usd"], data["link_names"].tolist(),
                data["fk_link_positions_m"].copy(), data["fk_link_quaternions_wxyz"].copy(), count,
                {"motion_sha256": sha256(motion), "retarget_result_sha256": sha256(source_report_path),
                 "source": "accepted original G1 world-link FK; no new IK"})
        artifacts += [{"path": str(p), "sha256": sha256(p)} for p in (motion, source_report_path)]
    else:
        raise ValueError(f"Unsupported accepted dataset: {dataset}")
    # Revalidate motion-derived identity, never infer it from a requested plan.
    binding_report = {**report, **verified_identity}
    if legacy_binding is None:
        load_verified_plan(plan_path, binding_report)
    else:
        binding_report["semantic_action"] = plan["sample"]["action"]
        binding_report["explicit_persona"] = plan["sample"].get("explicit_persona", {})
    for key in ("sample_id", "user_id"):
        if report[key] != binding_report[key]:
            raise ValueError("Accepted replay identity conflicts with source motion")
    if report.get("semantic_action") is not None and report["semantic_action"] != binding_report["semantic_action"]:
        raise ValueError("Accepted replay action conflicts with released manifest")
    if canonical_dataset(verified_identity.get("source_dataset")) != dataset:
        raise ValueError("Accepted replay dataset conflicts with source motion")
    if source_indices.shape != (count,) or source_indices.dtype.kind not in "iu" or np.any(np.diff(source_indices) <= 0):
        raise ValueError("Source frame identities must increase without duplicate or missing array entries")
    if times is not None and (times.shape != (count,) or not np.isfinite(times).all() or np.any(np.diff(times) <= 0)):
        raise ValueError("Invalid source presentation timestamps")
    metadata = {"dataset": dataset, "sample_id": report["sample_id"], "user_id": report["user_id"],
        "semantic_action": binding_report["semantic_action"],
        "explicit_persona": binding_report["explicit_persona"],
        "source_replay_evidence": str(evidence_path), "source_replay_evidence_sha256": sha256(evidence_path),
        "source_motion_sha256": plan["source_motion_sha256"], "source_artifacts": artifacts,
        "actors": {name: {"converted_usd": actor.converted_usd, "link_names": actor.link_names,
                           "provenance": actor.provenance} for name, actor in actors.items()},
        "source_manifest": plan["sample_manifest"], "source_manifest_sha256": plan["sample_manifest_sha256"],
        "source_frames": count, "playback_fps": fps, "timing_kind": timing_kind,
        "source_timestamps_available_in_tracks": times is not None,
        "source_frame_index_kind": ("accepted_motion_row_index; original recording frame IDs unavailable"
                                     if dataset in ("arctic", "actionsense") else "source_frame_indices_from_retarget_motion"),
        "replay_kind": "recorded_robot_link_FK",
        "environment_geometry_loaded_by_tracks": False,
        "new_reconstruction": False, "new_ik": False, "physics_feasibility_evaluated": False,
        "primary_metric": {"name": "personalized_goal_state_task_success", "status": "NOT_EVALUATED", "value": None},
        "limitations": list(dict.fromkeys(report.get("limitations", []) + plan.get("limitations", []) + [
            "This loader supplies actor motion only; the renderer separately declares any environment and its provenance.",
            "A constant placement transform does not establish source environment registration, contact, or task success.",
            "Original morphology, missing objects/anatomy, occlusion and reconstruction errors remain unchanged."]))}
    if legacy_binding is not None:
        metadata.update(legacy_binding_evidence=plan["binding_evidence"],
                        source_descriptor=plan["source_descriptor"],
                        condition=plan["sample"].get("condition", {}),
                        source_environment_present=False)
    return MotionTracks(fps, count, actors, metadata, source_indices, times)


def _proper_transform(value):
    m = np.asarray(value, float)
    if (m.shape != (4, 4) or not np.isfinite(m).all() or not np.allclose(m[3], [0, 0, 0, 1], atol=1e-9, rtol=0)
            or not np.allclose(m[:3, :3].T @ m[:3, :3], np.eye(3), atol=1e-8, rtol=0)
            or not np.isclose(np.linalg.det(m[:3, :3]), 1., atol=1e-8, rtol=0)):
        raise ValueError("Placement must be one proper rigid SE(3), without scaling/reflection")
    return m


class BoundTracks:
    def __init__(self, stage, tracks, actor_roots, transform):
        from pxr import Sdf, Usd, UsdGeom, UsdPhysics
        self.stage, self.tracks, self.transform = stage, tracks, _proper_transform(transform)
        if set(actor_roots) != set(tracks.actors):
            raise ValueError("Actor roots must cover exactly the source actors")
        self.prim_paths, self._ops = {}, {}
        root_paths = list(actor_roots.values())
        if (len(set(root_paths)) != len(root_paths) or any(p in ("/", "/World") or not p.startswith("/") for p in root_paths)
                or any(a != b and b.startswith(a.rstrip("/") + "/") for a in root_paths for b in root_paths)):
            raise ValueError("Use separate nonoverlapping actor-root namespaces")
        subtrees = {}
        for name, track in tracks.actors.items():
            root = stage.GetPrimAtPath(actor_roots[name])
            if not root:
                raise ValueError(f"Missing referenced actor root {actor_roots[name]}")
            variants = root.GetVariantSet("Physics")
            choices = variants.GetVariantNames()
            if choices:
                choice = "physx" if "physx" in choices else "physics"
                if choice not in choices:
                    raise ValueError(f"Converted actor has no physical-link USD variant: {name}")
                variants.SetVariantSelection(choice)
            for prim in list(Usd.PrimRange(root)):
                if prim.IsInstance():
                    prim.SetInstanceable(False)
            subtree = list(Usd.PrimRange(root))
            rigid = [p for p in subtree if p.HasAPI(UsdPhysics.RigidBodyAPI)]
            names = [p.GetName() for p in rigid]
            if len(names) != len(set(names)) or set(names) != set(track.link_names):
                raise ValueError(f"Physical USD links do not match recorded/fixed source links for {name}: "
                                 f"missing={sorted(set(track.link_names)-set(names))}, extra={sorted(set(names)-set(track.link_names))}")
            self.prim_paths[name] = {p.GetName(): str(p.GetPath()) for p in rigid}
            subtrees[name] = subtree
        # All source-to-prim mappings have passed before changing transforms.
        for name, track in tracks.actors.items():
            for prim in subtrees[name]:
                if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                    UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
                    prim.CreateAttribute("physxRigidBody:disableGravity", Sdf.ValueTypeNames.Bool).Set(True)
                if prim.HasAPI(UsdPhysics.CollisionAPI):
                    UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
                if prim.IsA(UsdPhysics.Joint):
                    UsdPhysics.Joint(prim).CreateJointEnabledAttr(False)
            self._ops[name] = {}
            for link in track.link_names:
                prim = stage.GetPrimAtPath(self.prim_paths[name][link])
                xf = UsdGeom.Xformable(prim)
                op = xf.MakeMatrixXform()
                xf.SetResetXformStack(True)
                self._ops[name][link] = op

    def apply_frame(self, frame, *, time_code=None, bake_time_sample=False):
        """Write world FK, then independently read every link back through USD.

        An explicit time_code writes and validates that USD time sample. The
        compatibility flag bake_time_sample=True writes at the source frame
        number and also updates the default for immediate standalone rendering.
        """
        from pxr import Gf, Usd, UsdGeom
        if type(frame) is not int or not 0 <= frame < self.tracks.frame_count:
            raise ValueError("Frame outside the original sequence")
        if time_code is not None and (not isinstance(time_code, (int, float)) or not np.isfinite(time_code)):
            raise ValueError("USD time code must be a finite number")
        if bake_time_sample and time_code is not None and float(time_code) != frame:
            raise ValueError("Conflicting explicit and source-frame USD time codes")
        sample_time = float(frame) if bake_time_sample else time_code
        usd_time = Usd.TimeCode.Default() if sample_time is None else Usd.TimeCode(sample_time)
        expected = {}
        for name, track in self.tracks.actors.items():
            rotations = Rotation.from_quat(track.quaternions_wxyz[frame], scalar_first=True).as_matrix()
            matrices = np.tile(np.eye(4), (len(track.link_names), 1, 1))
            matrices[:, :3, :3] = rotations
            matrices[:, :3, 3] = track.positions[frame]
            matrices = self.transform @ matrices
            for i, link in enumerate(track.link_names):
                matrix = Gf.Matrix4d(matrices[i].T.tolist())
                op = self._ops[name][link]
                op.Set(matrix, usd_time)
                if bake_time_sample:
                    op.Set(matrix)
                expected[self.prim_paths[name][link]] = matrices[i]
        if sample_time is not None:
            self.stage.SetTimeCodesPerSecond(self.tracks.fps)
            self.stage.SetStartTimeCode(0)
            self.stage.SetEndTimeCode(self.tracks.frame_count - 1)
        cache = UsdGeom.XformCache(usd_time)
        position_error = rotation_error = 0.
        for path, wanted in expected.items():
            actual = np.asarray(cache.GetLocalToWorldTransform(self.stage.GetPrimAtPath(path))).T
            position_error = max(position_error, float(np.linalg.norm(actual[:3, 3] - wanted[:3, 3])))
            rotation_error = max(rotation_error, float(Rotation.from_matrix(actual[:3, :3].T @ wanted[:3, :3]).magnitude()))
        if not np.isfinite([position_error, rotation_error]).all() or max(position_error, rotation_error) > 1e-6:
            raise ValueError("USD world-link FK readback disagrees with the supplied source frame")
        return {"source_frame": frame, "source_frame_index": int(self.tracks.source_frame_indices[frame]),
                "body_count": len(expected), "max_position_error_m": position_error,
                "max_rotation_error_rad": rotation_error,
                "source_timestamp_seconds": (None if self.tracks.source_timestamps_seconds is None
                                             else float(self.tracks.source_timestamps_seconds[frame]))}


def bind_tracks(stage, tracks, actor_roots, scene_transform_4x4=None):
    return BoundTracks(stage, tracks, actor_roots,
                       np.eye(4) if scene_transform_4x4 is None else scene_transform_4x4)
