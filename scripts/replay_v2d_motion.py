#!/usr/bin/env python3
"""Record actual V2D kinematic robot/object replay in Isaac, without policy actions.

Uses the external checkout's replay loader, environment and state writers. No
V2D source is copied or modified. A PASS concerns kinematic playback only; it
does not establish physical feasibility, reconstruction quality or identity.

Run with the Python environment containing Isaac Sim 5.1 and Isaac Lab 2.3:
  python scripts/replay_v2d_motion.py --v2d /path/to/video_to_data \
    --motion-file /path/to/robot_name=sharpa_wave --output /empty/output/dir
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import time


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v2d", type=Path, required=True)
    parser.add_argument("--motion-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--end-frame", type=int)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=720)
    args, launcher_args = parser.parse_known_args()
    if args.start_frame < 0 or (args.end_frame is not None and args.end_frame <= args.start_frame):
        parser.error("Require 0 <= start-frame < end-frame")
    if min(args.width, args.height) < 16 or args.width % 2 or args.height % 2:
        parser.error("Video dimensions must be positive even numbers >= 16")
    checkout, motion, output = args.v2d.resolve(), args.motion_file.resolve(), args.output.resolve()
    script = checkout / "robotic_grounding/scripts/replay_motion.py"
    if not script.is_file() or not motion.exists():
        parser.error("V2D replay script or input motion is missing")
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        parser.error("ffmpeg is required for actual MP4 recording")
    if output.exists() and any(output.iterdir()):
        parser.error("Use an empty output directory to exclude stale success evidence")
    output.mkdir(parents=True, exist_ok=True)
    source_files = sorted(motion.rglob("*.parquet")) if motion.is_dir() else [motion]
    if not source_files:
        parser.error("No source Parquet files found")
    report = {
        "status": "RUNNING", "replay_kind": "kinematic_state_replay",
        "physics_feasibility_evaluated": False, "reconstruction_evaluated": False,
        "motion_file": str(motion), "upstream_replay_script_sha256": sha256(script),
        "source_files": [{"path": str(p), "sha256": sha256(p)} for p in source_files],
        "start_frame": args.start_frame, "end_frame": args.end_frame,
        "frames_written": 0,
    }
    (output / "replay_evidence.json").write_text(json.dumps(report, indent=2) + "\n")
    started = time.monotonic()
    env = app = encoder = None
    try:
        # Import the upstream script without invoking its main loop. It launches
        # Isaac before importing its simulator modules, as required by Isaac.
        sys.argv = [str(script), "--motion_file", str(motion), "--no-loop",
                    "--num_envs", "1", "--headless", "--enable_cameras", *launcher_args]
        os.chdir(checkout / "robotic_grounding")
        upstream = runpy.run_path(str(script), run_name="_persona_v2d_replay")
        app = upstream["simulation_app"]
        import numpy as np
        import torch
        from isaaclab.envs import ManagerBasedRLEnv

        cfg = upstream["ReplayEnvCfg"](motion_file=str(motion))
        cfg.scene.num_envs = 1
        cfg.viewer.resolution = (args.width, args.height)
        cfg.sim.device = upstream["args_cli"].device
        traj = upstream["Trajectory"](
            str(motion), torch.device(cfg.sim.device),
            spawn_root_z=upstream["_get_spawn_root_z"](cfg),
            start_frame=args.start_frame, end_frame=args.end_frame,
        )
        if traj.num_frames < 2 or not math.isfinite(traj.fps) or traj.fps <= 0:
            raise ValueError("Replay requires at least two frames and a finite positive source FPS")
        points = [traj.object_root_pos]
        if traj.robot_layout == "single_robot":
            points.append(traj.robot_root_pos)
        else:
            points.extend([traj.left_wrist_pos, traj.right_wrist_pos])
        cloud = torch.cat([p for p in points if p.numel()], dim=0).cpu().numpy()
        if not np.isfinite(cloud).all():
            raise ValueError("Non-finite root trajectory")
        lo, hi = cloud.min(axis=0), cloud.max(axis=0)
        center = (lo + hi) / 2
        distance = max(float(np.linalg.norm(hi - lo)) * 1.6,
                       1.8 if traj.robot_layout == "single_robot" else 0.85)
        cfg.viewer.lookat = tuple(float(v) for v in center)
        cfg.viewer.eye = tuple(float(v) for v in center + distance * np.array([-0.6, -0.8, 0.55]))
        cfg.sim.dt = 1 / traj.fps
        env = ManagerBasedRLEnv(cfg=cfg, render_mode="rgb_array")
        env.reset()
        object_names = cfg.events.setup_collision_groups.params.get("object_names", [])
        if len(object_names) > 1:
            raise ValueError("This recording wrapper only validates a single tracked object")
        obj = env.scene[object_names[0]] if object_names else None
        if obj is not None and getattr(obj, "num_joints", 0):
            raise NotImplementedError("Articulated-object joints need a dedicated replay writer; refusing root-only replay")
        if obj is not None and len(traj.object_root_pos) != traj.num_frames:
            raise ValueError("Tracked object trajectory must cover all robot frames")
        common = dict(traj=traj, env_origins=env.scene.env_origins,
                      num_envs=env.num_envs, device=env.device)
        actors = []
        if traj.robot_layout == "single_robot":
            robot = env.scene["robot"]
            names = list(robot.joint_names)
            order = upstream["_build_joint_reorder"](traj.robot_joint_names, names)
            writer = upstream["_write_single_robot_frame"]
            writer_args = dict(robot=robot, sim_joint_names=names, reorder=order)
            actors.append(("robot", robot, traj.robot_root_pos, traj.robot_joint_pos, order))
        else:
            writer = upstream["_write_dual_hand_frame"]
            writer_args = {}
            for side in ("right", "left"):
                robot = env.scene[f"{side}_robot"]
                names = list(robot.joint_names)
                order = upstream["_build_joint_reorder"](getattr(traj, f"{side}_joint_names"), names)
                writer_args.update({f"{side}_robot": robot, f"{side}_sim_joint_names": names,
                                    f"{side}_reorder": order})
                actors.append((side, robot, getattr(traj, f"{side}_wrist_pos"),
                               getattr(traj, f"{side}_finger_joints"), order))
        video = output / "replay.mp4"
        encoder = subprocess.Popen([
            ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-n",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{args.width}x{args.height}",
            "-r", str(traj.fps), "-i", "pipe:0", "-an", "-c:v", "libx264",
            "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(video),
        ], stdin=subprocess.PIPE)
        max_errors = {"robot_root_position_m": 0.0, "robot_joint_position_rad": 0.0,
                      "object_root_position_m": 0.0}
        previous = None
        max_frame_change = 0.0
        with (output / "frame_evidence.jsonl").open("w") as frames:
            for t in range(traj.num_frames):
                if not app.is_running():
                    raise RuntimeError(f"Isaac stopped before source frame {t}")
                with torch.inference_mode():
                    writer(t=t, **writer_args, **common)
                    upstream["_write_object_frame"](obj=obj, t=t, **common)
                    env.sim.forward()
                    env.scene.update(dt=env.physics_dt)
                    frame = env.render()
                    if t == 0:
                        # RTX annotators return an empty frame during startup.
                        for _ in range(12):
                            frame = env.render()
                    state = {"source_frame": args.start_frame + t, "actors": {}}
                    for name, robot, positions, joints, order in actors:
                        actual_pos = robot.root_physx_view.get_root_transforms()[0, :3]
                        actual_joint = robot.root_physx_view.get_dof_positions()[0]
                        wanted_pos = positions[t] + env.scene.env_origins[0]
                        wanted_joint = torch.zeros_like(actual_joint)
                        wanted_joint[:] = joints[t] if order is None else 0
                        if order is not None:
                            wanted_joint[order] = joints[t]
                        pe = float((actual_pos - wanted_pos).abs().max().item())
                        je = float((actual_joint - wanted_joint).abs().max().item())
                        if not math.isfinite(pe + je):
                            raise RuntimeError("Non-finite simulator state readback")
                        max_errors["robot_root_position_m"] = max(max_errors["robot_root_position_m"], pe)
                        max_errors["robot_joint_position_rad"] = max(max_errors["robot_joint_position_rad"], je)
                        state["actors"][name] = {"root_position": actual_pos.tolist(),
                                                  "root_position_error_m": pe, "joint_error_rad": je}
                    if obj is not None:
                        actual = obj.root_physx_view.get_transforms()[0, :3]
                        error = float((actual - traj.object_root_pos[t] - env.scene.env_origins[0]).abs().max().item())
                        if not math.isfinite(error):
                            raise RuntimeError("Non-finite object state")
                        max_errors["object_root_position_m"] = max(max_errors["object_root_position_m"], error)
                        state["object_position"] = actual.tolist()
                    if frame is None or frame.shape != (args.height, args.width, 3):
                        raise RuntimeError("Isaac RGB capture returned no valid frame")
                    if previous is not None:
                        max_frame_change = max(max_frame_change, float(np.abs(frame.astype(float) - previous).mean()))
                    previous = frame.astype(float)
                    encoder.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
                    frames.write(json.dumps(state) + "\n")
                    report["frames_written"] += 1
                if (t + 1) % 60 == 0:
                    print(f"[PersonaRobotBench] recorded source frames {t + 1}/{traj.num_frames}", flush=True)
        encoder.stdin.close()
        if encoder.wait(timeout=60) != 0:
            raise RuntimeError("ffmpeg failed while encoding replay")
        encoder = None
        report.update(source_fps=traj.fps, source_frames=traj.num_frames,
                      robot_layout=traj.robot_layout, max_state_errors=max_errors,
                      maximum_adjacent_frame_mean_change=max_frame_change,
                      video=str(video), video_sha256=sha256(video),
                      camera_eye=list(cfg.viewer.eye), camera_lookat=list(cfg.viewer.lookat))
        if max(max_errors.values()) > 1e-3:
            raise RuntimeError("Simulator state readback differs from commanded trajectory by > 1e-3")
        if max_frame_change == 0 or video.stat().st_size < 1024:
            raise RuntimeError("Video is empty or all recorded frames are identical")
        env.close()
        env = None
        report["status"] = "PASS"
        (output / "replay.success").write_text("Complete kinematic replay; see replay_evidence.json\n")
    except BaseException as exc:
        report.update(status="FAIL", error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        report["elapsed_seconds"] = time.monotonic() - started
        (output / "replay_evidence.json").write_text(json.dumps(report, indent=2) + "\n")
        if encoder is not None:
            if encoder.stdin and not encoder.stdin.closed:
                encoder.stdin.close()
            encoder.wait(timeout=60)
        if env is not None:
            env.close()
        if app is not None:
            app.close()


if __name__ == "__main__":
    main()
