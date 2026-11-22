"""CPU replay of saved G1 joint readbacks and measured hand/object poses.

Native USD visual meshes are decimated for display only. Directly measured
hand/object body poses take priority. G1 body links use finite measured body
joint coordinates at the declared fixed base; unobserved finger links retain
their frozen reset coordinates. No motor commands or physics are executed.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess

import numpy as np
from scipy.spatial.transform import Rotation

from arctic_g1_kinematics import AXES, load_candidate, pose_matrix


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def lines(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as stream:
        for line in stream:
            yield json.loads(line)


def scan_trace(path, frame_count=28):
    if type(frame_count) is not int or not 2 <= frame_count <= 60:
        raise ValueError("Choose 2..60 display frames")
    timeline = []
    previous = -math.inf
    for index, row in enumerate(lines(path)):
        t = row.get("t")
        if type(t) not in (int, float) or not math.isfinite(t) or t <= previous:
            raise ValueError("Measured times must be finite and strictly increasing")
        previous = t
        selected, thumb = row["selected_contact_patch"], row["thumb_contact_patch"]
        force = [selected["normal_force_N"], thumb["normal_force_N"]]
        if any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in force):
            raise ValueError("Invalid measured contact force")
        timeline.append([t, *force])
    if len(timeline) < 2:
        raise ValueError("Replay requires at least two measured frames")
    indices = sorted(set(map(int, np.linspace(0, len(timeline) - 1, min(frame_count, len(timeline))).round())))
    wanted = set(indices)
    frames = [row for i, row in enumerate(lines(path)) if i in wanted]
    return np.asarray(timeline), indices, frames


def measured_poses(model, spec, frame):
    """Display physical readbacks without clipping them into command bounds."""
    names, values = frame["joint_names"], frame["joint_positions"]
    if len(names) != len(set(names)) or set(names) != set(spec["joints"]) or len(values) != len(names):
        raise ValueError("Measured joint inventory differs from the candidate")
    if any(type(v) not in (int, float) or not math.isfinite(v) for v in values):
        raise ValueError("Measured joint coordinates must be finite radians")
    q = dict(spec["initial_joint_positions_rad"])
    excursions = []
    for name, value in zip(names, values):
        low, high = spec["joints"][name]["limits_rad"]
        if not low <= value <= high:
            excursions.append({"joint": name, "readback_rad": value, "outside_interval_rad": max(low - value, value - high)})
        if spec["joints"][name]["group"] == "body":
            q[name] = float(value)
    poses = {model.base_body: model.world_from_base.copy()}
    for body, other, joint, forward in model.order:
        motion = np.eye(4)
        if joint["kind"] == "revolute":
            motion[:3, :3] = Rotation.from_rotvec(AXES[joint["axis"]] * q[joint["name"]]).as_matrix()
        relative = joint["frame0"] @ motion @ joint["frame1_inverse"]
        poses[other] = poses[body] @ (relative if forward else np.linalg.inv(relative))
    for body, measurement in frame["bodies"].items():
        poses[body] = pose_matrix(measurement["position_m"], measurement["quaternion_wxyz"])
    for body in [spec["hand_mounts"]["right"]["palm_body"], *spec["object_bodies"]]:
        if body not in frame["bodies"]:
            raise ValueError("Replay lacks required direct measured hand/object pose")
    return poses, excursions


def triangulate(counts, indices):
    counts, indices = np.asarray(counts, dtype=int), np.asarray(indices, dtype=int)
    if counts.sum() != len(indices) or (counts < 3).any():
        raise ValueError("Invalid native mesh face topology")
    if (counts == 3).all():
        return indices.reshape(-1, 3)
    result, offset = [], 0
    for count in counts:
        face = indices[offset:offset + count]
        result.extend([[face[0], face[j], face[j + 1]] for j in range(1, count - 1)])
        offset += count
    return np.asarray(result, dtype=int)


def transform_points(matrix, points):
    return np.asarray(points) @ matrix[:3, :3].T + matrix[:3, 3]


def run_provenance(candidate, trace, kind, *, report=None, audit=None, model=None, effort=None):
    if kind not in ("engineering_control", "astra_policy"):
        raise ValueError("Declare engineering_control or astra_policy")
    report = Path(report) if report else Path(trace).parent / "verification.json"
    data = json.loads(report.read_text())
    if data.get("trace_sha256") != sha(trace) or data.get("trace_file") != Path(trace).name:
        raise ValueError("The execution report does not authenticate this measured trace")
    if kind == "engineering_control":
        if data.get("schema_version") != "arctic.g1_grasp_execution/1" or data.get("model_calls") != 0 or data.get("scope") != "SCRIPTED_FULL_G1_PHYSICAL_CONTROL_NOT_ASTRA":
            raise ValueError("An engineering label requires a zero-model physical-control report")
    elif data.get("schema_version") != "arctic.full_g1_astra_execution/1" or type(data.get("model_calls")) is not int or data["model_calls"] < 1:
        raise ValueError("An Astra label requires an actual model episode report")
    descriptor = data.get("job" if kind == "engineering_control" else "contract", {})
    path = Path(descriptor["path"])
    if sha(path) != descriptor.get("sha256"):
        raise ValueError("The report's frozen job/contract differs")
    job = json.loads(path.read_text())
    if job.get("candidate_spec", {}).get("sha256") != sha(Path(candidate) / "g1_candidate.json"):
        raise ValueError("The execution report belongs to another candidate")
    if kind == "engineering_control":
        label = "ENGINEERING CONTROL  |  Saved measurements  |  CPU mesh replay"
    else:
        passed = data.get("inference_action_audit") == "PASS_FULL_G1_INFERENCE_ACTION_PROVENANCE"
        if audit:
            audited = json.loads(Path(audit).read_text())
            passed = passed and audited.get("status") == "PASS_FULL_G1_INFERENCE_ACTION_PROVENANCE"
            if (audited.get("frozen_contract_sha256") != descriptor.get("sha256")
                    or audited.get("model_calls") != data["model_calls"]
                    or audited.get("model") != data.get("model")
                    or audited.get("reasoning_effort") != data.get("reasoning_effort")):
                raise ValueError("Independent inference audit belongs to another contract or model run")
        if not passed:
            raise ValueError("Astra inference/action provenance must pass before an Astra-labelled replay")
        if data.get("model") != job.get("model") or data.get("reasoning_effort") != job.get("reasoning_effort"):
            raise ValueError("Model/effort differs between report and frozen contract")
        if (model is not None and model != data["model"]) or (effort is not None and effort != data["reasoning_effort"]):
            raise ValueError("Requested display label differs from recorded model/effort")
        label = f"ASTRA POLICY  |  {data['model']} / {data['reasoning_effort']}  |  Task {data.get('strict_task_outcome', 'NOT_EVALUATED')}"
    return {"kind": kind, "display_label": label, "execution_report": str(report), "execution_report_sha256": sha(report),
            "model_calls": data["model_calls"], "model": data.get("model"), "reasoning_effort": data.get("reasoning_effort"),
            "inference_audit_file": str(audit) if audit else None,
            "inference_audit_sha256": sha(audit) if audit else None}


def meshes(candidate, spec, max_faces=450):
    from pxr import Usd, UsdGeom, UsdPhysics
    import fast_simplification
    stage = Usd.Stage.Open(str(Path(candidate) / spec["scene"]))
    cache, collected = UsdGeom.XformCache(), []
    for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        imageable = UsdGeom.Imageable(prim)
        if imageable.ComputeVisibility() == "invisible" or UsdGeom.Mesh(prim).GetPurposeAttr().Get() == "guide":
            continue
        owner = prim
        while owner and not owner.HasAPI(UsdPhysics.RigidBodyAPI):
            owner = owner.GetParent()
        if not owner:
            continue
        path = str(owner.GetPath())
        if not path.startswith((spec["robot_path"], "/World/Object")):
            continue
        mesh = UsdGeom.Mesh(prim)
        vertices = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
        faces = triangulate(mesh.GetFaceVertexCountsAttr().Get(), mesh.GetFaceVertexIndicesAttr().Get())
        if not np.isfinite(vertices).all() or faces.min() < 0 or faces.max() >= len(vertices):
            raise ValueError("Native mesh contains invalid coordinates or topology")
        original_faces = len(faces)
        cap = max_faces * 2 if path.startswith("/World/Object") else min(max_faces, 220) if "/Body/" in path else max_faces
        if len(faces) > cap:
            vertices, faces = fast_simplification.simplify(vertices, faces.astype(np.int32), target_count=cap, agg=5.)
        world_mesh = np.asarray(cache.GetLocalToWorldTransform(prim), dtype=float).T
        world_body = np.asarray(cache.GetLocalToWorldTransform(owner), dtype=float).T
        points = transform_points(np.linalg.inv(world_body) @ world_mesh, vertices)
        role = "object" if path.startswith("/World/Object") else "right_hand" if "/RightHand/" in path else "body"
        color = ("#E6AD61" if path.endswith("/top") else "#C86B50") if role == "object" else "#448F9A" if role == "right_hand" else "#657A91"
        collected.append({"owner": path, "points": points, "faces": faces, "role": role, "color": color,
                          "original_faces": original_faces, "display_faces": len(faces), "mesh": str(prim.GetPath())})
    table = stage.GetPrimAtPath(spec.get("support_body", "/World/Table"))
    if table:
        box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy"]).ComputeWorldBound(table).ComputeAlignedBox()
        lo, hi = np.asarray(box.GetMin()), np.asarray(box.GetMax())
        points = np.asarray([[x, y, z] for x in [lo[0], hi[0]] for y in [lo[1], hi[1]] for z in [lo[2], hi[2]]])
        faces = np.asarray([[0, 4, 6], [0, 6, 2], [1, 3, 7], [1, 7, 5], [0, 1, 5], [0, 5, 4],
                            [2, 6, 7], [2, 7, 3], [0, 2, 3], [0, 3, 1], [4, 5, 7], [4, 7, 6]])
        collected.append({"owner": None, "points": points, "faces": faces, "role": "table", "color": "#C6C2B7",
                          "original_faces": 12, "display_faces": 12, "mesh": str(table.GetPath())})
    if not collected:
        raise ValueError("No native geometry composed")
    return collected


def bounds(points, *, minimum=.2, padding=.08):
    points = np.asarray(points)
    low, high = points.min(axis=0), points.max(axis=0)
    centre = (low + high) / 2
    span = np.maximum(high - low, minimum) * (1 + padding)
    return centre - span / 2, centre + span / 2


def final_hand_table_geometry(candidate, spec, frame):
    """Native input-geometry screen, separate from a cooked-contact audit."""
    from pxr import Usd, UsdGeom, UsdPhysics
    stage = Usd.Stage.Open(str(Path(candidate) / spec["scene"]))
    cache = UsdGeom.XformCache()
    table = stage.GetPrimAtPath(spec.get("support_body", "/World/Table"))
    box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy"]).ComputeWorldBound(table).ComputeAlignedBox()
    low, high = np.asarray(box.GetMin()), np.asarray(box.GetMax())
    minimum_z, inside, overlap, count, enabled = math.inf, 0, 0, 0, 0
    for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
        if not prim.HasAPI(UsdPhysics.CollisionAPI) or not prim.IsA(UsdGeom.Mesh) or "/RightHand/" not in str(prim.GetPath()):
            continue
        owner = prim
        while owner and not owner.HasAPI(UsdPhysics.RigidBodyAPI):
            owner = owner.GetParent()
        body = str(owner.GetPath())
        if body not in frame["bodies"]:
            raise ValueError("Hand collision mesh lacks a direct measured pose")
        measured = frame["bodies"][body]
        local = np.linalg.inv(np.asarray(cache.GetLocalToWorldTransform(owner), dtype=float).T) @ np.asarray(cache.GetLocalToWorldTransform(prim), dtype=float).T
        world = pose_matrix(measured["position_m"], measured["quaternion_wxyz"]) @ local
        points = transform_points(world, np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=float))
        count += 1
        enabled += bool(UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get())
        minimum_z = min(minimum_z, float(points[:, 2].min()))
        inside += int(((points > low + 1e-6) & (points < high - 1e-6)).all(axis=1).sum())
        overlap += int((np.minimum(high, points.max(axis=0)) - np.maximum(low, points.min(axis=0)) > 0).all())
    return {"scope": "Final native input collision meshes transformed by measured hand poses; authored static-table cube. No fresh PhysX/global-quality audit",
            "measured_t_s": frame["t"], "table_bounds_m": [low.tolist(), high.tolist()],
            "hand_collider_meshes": count, "authored_hand_collision_enabled": enabled,
            "authored_table_collision_enabled": bool(UsdPhysics.CollisionAPI(table).GetCollisionEnabledAttr().Get()),
            "minimum_hand_input_collision_vertex_z_m": minimum_z if count else None,
            "vertical_vertex_gap_above_table_m": minimum_z - float(high[2]) if count else None,
            "hand_input_vertices_inside_table_cube": inside, "hand_input_aabb_overlap_count": overlap,
            "display_projection_changes_physics": False}


def draw_frame(frame, timeline, mesh_data, poses, whole_bounds, close_bounds, number, display_label="ENGINEERING CONTROL  |  Saved measurements  |  CPU mesh replay"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgb
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from PIL import Image
    fig = plt.figure(figsize=(12, 7.4), dpi=110, facecolor="#F5F7F9")
    grid = fig.add_gridspec(2, 2, height_ratios=[4.1, 1.], left=.055, right=.98, top=.89, bottom=.10, hspace=.08, wspace=.03)
    axes = [fig.add_subplot(grid[0, i], projection="3d") for i in range(2)]
    light = np.asarray([-.25, -.4, .9]); light /= np.linalg.norm(light)
    for i, ax in enumerate(axes):
        ax.set_facecolor("#F5F7F9")
        for mesh in mesh_data:
            if i == 1 and mesh["role"] == "body":
                continue
            points = mesh["points"] if mesh["owner"] is None else transform_points(poses[mesh["owner"]], mesh["points"])
            triangles = points[mesh["faces"]]
            normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
            norms = np.linalg.norm(normals, axis=1)
            normals /= np.maximum(norms[:, None], 1e-12)
            shade = .55 + .45 * np.abs(normals @ light)
            colors = np.clip(shade[:, None] * np.asarray(to_rgb(mesh["color"])), 0., 1.)
            alpha = .07 if i == 1 and mesh["role"] == "table" else .98
            ax.add_collection3d(Poly3DCollection(triangles, facecolors=colors, edgecolors="none", alpha=alpha, zsort="average"))
        low, high = whole_bounds if i == 0 else close_bounds
        ax.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]), zlim=(low[2], high[2]))
        ax.set_box_aspect(high - low)
        ax.view_init(elev=18 if i == 0 else 58, azim=-135 if i == 0 else 40)
        if i == 1:
            ax.set_proj_type("ortho")
        ax.set_axis_off()
        ax.set_title("Full G1 · fixed base" if i == 0 else "Measured hand–object interaction", fontsize=12, color="#243B50", pad=-8)
    for key, color in [("selected_contact_patch", "#267AC0"), ("thumb_contact_patch", "#DEA325")]:
        patch = frame[key]
        if patch["points"]:
            point = np.mean(np.asarray(patch["points"]), axis=0)
            force = np.asarray(patch["force_vector_N"])
            axes[1].scatter(*point, color=color, s=32, depthshade=False)
            axes[1].quiver(*point, *(.008 * force), color=color, linewidth=2.5, arrow_length_ratio=.25)
    t = frame["t"]
    selected, thumb = frame["selected_contact_patch"]["normal_force_N"], frame["thumb_contact_patch"]["normal_force_N"]
    fig.text(.035, .963, f"ARCTIC {number}  |  Full G1 grasp", color="#193247", fontsize=18, weight="bold")
    fig.text(.035, .927, display_label, color="#586C7B", fontsize=9)
    fig.text(.97, .961, f"t = {t:05.2f} s", ha="right", fontsize=18, color="#156C75", weight="bold")
    fig.text(.97, .927, f"Index {selected:.2f} N   /   Thumb {thumb:.2f} N", ha="right", fontsize=11, color="#334C61")
    force_ax = fig.add_subplot(grid[1, :])
    force_ax.set_facecolor("white")
    force_ax.plot(timeline[:, 0], timeline[:, 1], color="#267AC0", label="Index–object", lw=1.7)
    force_ax.plot(timeline[:, 0], timeline[:, 2], color="#DEA325", label="Thumb–object", lw=1.7)
    force_ax.axvline(t, color="#177B7D", lw=1.6)
    force_ax.scatter([t, t], [selected, thumb], color=["#267AC0", "#DEA325"], s=28, zorder=5)
    force_ax.axvspan(timeline[max(0, len(timeline) - 32), 0], timeline[-1, 0], color="#D8EBDF", alpha=.8)
    force_ax.set(xlim=(timeline[0, 0], timeline[-1, 0]), xlabel="Actual measured time (s)", ylabel="Contact force (N)")
    force_ax.grid(axis="y", alpha=.15)
    force_ax.spines[["top", "right"]].set_visible(False)
    force_ax.legend(loc="upper left", ncol=2, frameon=False, fontsize=9)
    force_ax.tick_params(labelsize=8)
    fig.text(.03, .025, "Hand/object: measured poses. G1 body: joint FK. Display-only mesh decimation; support table translucent in close view.", fontsize=8, color="#596E7D")
    fig.canvas.draw()
    pixels = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    plt.close(fig)
    return Image.fromarray(pixels)


def render(candidate, trace, output, *, frame_count=28, max_faces=450, fps=6, keyframe_only=False,
           kind="engineering_control", report=None, audit=None, model=None, effort=None):
    if type(max_faces) is not int or not 8 <= max_faces <= 5000 or type(fps) is not int or not 1 <= fps <= 24:
        raise ValueError("Bound display LOD to 8..5000 faces and playback to 1..24 fps")
    provenance = run_provenance(candidate, trace, kind, report=report, audit=audit, model=model, effort=effort)
    output = Path(output).absolute()
    output.mkdir(parents=True, exist_ok=False)
    model, spec = load_candidate(candidate)
    timeline, indices, frames = scan_trace(trace, frame_count)
    mesh_data = meshes(candidate, spec, max_faces)
    pose_maps, excursions = [], []
    whole, close = [], []
    for row in frames:
        poses, out_of_range = measured_poses(model, spec, row)
        pose_maps.append(poses); excursions.extend(out_of_range)
        for mesh in mesh_data:
            points = mesh["points"] if mesh["owner"] is None else transform_points(poses[mesh["owner"]], mesh["points"])
            whole.append(points)
            if mesh["role"] in ("object", "right_hand"):
                close.append(points)
    wide, zoom = bounds(np.concatenate(whole), minimum=.6), bounds(np.concatenate(close), minimum=.25, padding=.15)
    image = draw_frame(frames[-1], timeline, mesh_data, pose_maps[-1], wide, zoom, spec["number"], provenance["display_label"])
    image.save(output / "keyframe.png")
    print(json.dumps({"keyframe": str(output / "keyframe.png"), "measured_time_s": frames[-1]["t"]}), flush=True)
    animated = []
    mp4 = None
    if not keyframe_only:
        for i, (row, poses) in enumerate(zip(frames, pose_maps)):
            animated.append(draw_frame(row, timeline, mesh_data, poses, wide, zoom, spec["number"], provenance["display_label"]))
        animated[0].save(output / "measured_replay.gif", save_all=True, append_images=animated[1:],
                         duration=[round(1000 / fps)] * (len(animated) - 1) + [1200], loop=0, optimize=False)
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            try:
                from imageio_ffmpeg import get_ffmpeg_exe
                ffmpeg = get_ffmpeg_exe()
            except ImportError:
                pass
        if ffmpeg:
            width, height = animated[0].size
            with (output / "ffmpeg.log").open("x") as log:
                command = [ffmpeg, "-hide_banner", "-loglevel", "warning", "-f", "rawvideo", "-pix_fmt", "rgb24",
                    "-s", f"{width}x{height}", "-r", str(fps), "-i", "-", "-an", "-c:v", "libx264",
                    "-threads", "2", "-preset", "fast", "-crf", "21", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                    str(output / "measured_replay.mp4")]
                process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log)
                try:
                    for item in [*animated, *([animated[-1]] * fps)]:
                        process.stdin.write(item.tobytes())
                except BrokenPipeError:
                    pass
                finally:
                    process.stdin.close()
                    returncode = process.wait(timeout=60)
                if returncode == 0:
                    mp4 = str(output / "measured_replay.mp4")
    result = {"schema_version": "arctic.g1_measured_cpu_replay/1", "number": spec["number"],
        "kind": kind, "run_provenance": provenance, "candidate_spec_sha256": sha(Path(candidate) / "g1_candidate.json"),
        "trace_sha256": sha(trace), "sampled_trace_indices": indices, "measured_samples": len(timeline),
        "display_frames": len(frames), "actual_start_s": float(timeline[0, 0]), "actual_end_s": float(timeline[-1, 0]),
        "mesh_source": "Composed native USD visual geometry", "display_lod": "Quadric mesh decimation; no geometry metrics recomputed",
        "native_mesh_faces": sum(m["original_faces"] for m in mesh_data), "display_mesh_faces": sum(m["display_faces"] for m in mesh_data),
        "body_render_pose": "Finite measured body-joint FK at frozen fixed pelvis; approximate rigid-body placement",
        "hand_object_render_pose": "Direct measured physical body poses override FK",
        "unobserved_finger_links": "Frozen reset finger coordinates; not claimed as measured hand motion",
        "measured_readback_outside_native_interval_occurrences": len(excursions),
        "readbacks_clipped": False, "commands_created": False, "new_simulations": 0, "new_model_calls": 0,
        "timing": "Display frames subsampled; shown timestamps retain actual measured elapsed time",
        "keyframe": str(output / "keyframe.png"), "gif": str(output / "measured_replay.gif") if animated else None,
        "mp4": mp4, "display_fps": fps,
        "final_hand_table_input_geometry": final_hand_table_geometry(candidate, spec, frames[-1]),
        "renderer_sha256": sha(__file__)}
    with (output / "render_provenance.json").open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False); stream.write("\n")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=28)
    parser.add_argument("--max-faces", type=int, default=450)
    parser.add_argument("--fps", type=int, default=6)
    parser.add_argument("--keyframe-only", action="store_true")
    parser.add_argument("--kind", choices=("engineering_control", "astra_policy"), required=True)
    parser.add_argument("--report", type=Path, help="Authentic execution report; defaults beside trace")
    parser.add_argument("--audit", type=Path, help="Independent inference/action audit for an Astra replay")
    parser.add_argument("--model", help="Optional asserted display model; must match recorded proof")
    parser.add_argument("--effort", help="Optional asserted reasoning effort; must match recorded proof")
    args = parser.parse_args(argv)
    render(args.candidate, args.trace, args.out, frame_count=args.frames, max_faces=args.max_faces,
           fps=args.fps, keyframe_only=args.keyframe_only, kind=args.kind, report=args.report,
           audit=args.audit, model=args.model, effort=args.effort)


if __name__ == "__main__":
    main()
