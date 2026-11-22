"""Export recorded episodes to a LeRobot v2.1 dataset (parquet + MP4 camera videos).

Joint vectors are reordered into body groups (legs, waist, arms, hands) so that
`meta/modality.json` (the GR00T N1.x convention) can address them as slices.
The language task combines the instruction with the episode's persona
conditioning text, so persona-conditioned policies see it as the task string.

One dataset serves the whole conditioning ladder: every episode carries every
persona form `conditioning.py` renders for its task and user
(`conditioning_forms` in `meta/episodes.jsonl`: none, id, structured, text and,
where the task has profile text, profile), and each form's task string is a
`meta/tasks.jsonl` entry (`conditioning_tasks` maps mode to task index). Frames
keep the task index of the form the demonstrator was recorded with. `demos` is
not stored: it is made of this user's other episodes, which are in the dataset.
`observation.environment_state` holds every object pose (7 values each) and
fixture joint value, zero-padded to the widest task in the export. Camera
streams become `observation.images.<camera>` video features.

Actions follow the hybrid track (`env.py`): `action` (joint targets),
`action.base_pose` (the next pelvis pose, the assisted base command),
`action.grip` (left, right: 1 while the hand holds an object or a fixture
handle) and, when a task in the export has assisted commands, `action.assist`
(`replay.assist_commands`: the lift table's height, each garment's fold state;
zero-padded to the widest task), all as targets at that row.

Calibration (`calibration.py`): `observation.camera_pose.head` is the head
camera's pose in every frame, from forward kinematics of the recorded joints,
so it exists with or without recorded video. `meta/cameras.json` holds the
intrinsics of each recorded stream, the head-camera mount and the static scene
cameras of every scene in the export (`scene` in `meta/episodes.jsonl`).
"""
import json
import shutil
from pathlib import Path

import numpy as np

from . import calibration
from .conditioning import available_modes, condition
from .control import g1
from .episode import Episode
from .evidence import evaluation_fixture
from .replay import assist_commands, assist_targets
from .task_api import load_task

GROUPS = (("left_leg", g1.LEG["left"]), ("right_leg", g1.LEG["right"]), ("waist", g1.WAIST),
          ("left_arm", g1.ARM["left"]), ("right_arm", g1.ARM["right"]),
          ("left_hand", g1.HAND["left"]), ("right_hand", g1.HAND["right"]))
JOINT_ORDER = [j for _, joints in GROUPS for j in joints]


def _holds_from_events(episode):
    """Hand holds of a recording made before `robot/hold` existed: objects from the attach and
    detach events (fixture handles are not recoverable)."""
    times = np.asarray(episode.time)
    hold = np.zeros((len(times), 2))
    for e in episode.events:
        if e["kind"] in ("attach", "detach") and e.get("hand") in ("left", "right"):
            hold[times > e["time"] + 1e-9, ("left", "right").index(e["hand"])] = float(e["kind"] == "attach")
    return hold


def conditioning_forms(task, persona):
    """Every persona form a policy can be given for this user, as `conditioning.condition` renders it
    from the native observation (`None` for `none`). Reference goals are never among them."""
    native = task.native.make_observation(task.initial_state(), persona)
    return {mode: condition(native, task, persona, mode).get("persona")
            for mode in available_modes(task) if mode != "demos"}


def task_text(task, mode, form):
    """LeRobot task string: the instruction plus the persona form of `mode` (`None` adds nothing:
    `none`, `demos`, whose form is other episodes, and `profile` on tasks without profile text)."""
    if form is None:
        return task.instruction
    if mode in ("structured", "text"):
        return f"{task.instruction} User preferences: {form['text']}"
    if mode == "profile":
        return f"{task.instruction} About me: {form['text']}"
    return f"{task.instruction} User: {form['user_id']}"


def _stats(array):
    a = np.asarray(array, dtype=np.float64).reshape(len(array), -1)
    return {"min": a.min(0).tolist(), "max": a.max(0).tolist(), "mean": a.mean(0).tolist(),
            "std": a.std(0).tolist(), "count": [len(a)]}


def _environment_state(task, episode):
    parts = [episode.arrays[f"objects/{n}/pose"] for n in task.object_names]
    parts += [episode.arrays[f"fixtures/{n}/position"][:, None] for n in task.fixture_names
              if f"fixtures/{n}/position" in episode.arrays]
    return np.concatenate(parts, axis=1) if parts else np.zeros((len(episode.time), 0))


def _image_stats(frames, samples=20):
    """Per-channel stats of video frames scaled to [0, 1], shaped (3, 1, 1) as LeRobot expects."""
    pick = frames[np.linspace(0, len(frames) - 1, min(samples, len(frames))).astype(int)].astype(np.float64) / 255.0
    flat = pick.reshape(-1, 3)
    shape = lambda v: [[[float(x)]] for x in v]
    return {"min": shape(flat.min(0)), "max": shape(flat.max(0)), "mean": shape(flat.mean(0)),
            "std": shape(flat.std(0)), "count": [len(pick)]}


def export(episode_paths, out_dir, fps=None, robot_type="unitree_g1_29dof_dex3", episode_fields=None):
    """Write a LeRobot v2.1 dataset; `episode_fields` maps an episode path to extra
    `meta/episodes.jsonl` fields (the dataset builder adds exclusion reasons)."""
    from .episode import read_header

    paths = sorted(map(Path, episode_paths))
    for path in paths:
        meta = read_header(path)["meta"]
        if evaluation_fixture(meta):
            raise ValueError(f"Synthetic evaluation fixture is not a training demonstration: {path}")

    import pyarrow as pa
    import pyarrow.parquet as pq

    out = Path(out_dir)
    (out / "meta").mkdir(parents=True, exist_ok=True)
    fields = {Path(k): v for k, v in (episode_fields or {}).items()}
    loaded = [(path, Episode.load(path)) for path in paths]
    object_slots = max(_environment_state(load_task(e.meta["task"]), e).shape[1] for _, e in loaded)
    assist_names = {tuple(assist_commands(load_task(e.meta["task"]))) for _, e in loaded}
    assist_slots = max(map(len, assist_names))
    cameras = sorted({c for _, e in loaded for c in e.camera_names})
    video_shapes, video_codecs, resolutions, scenes = {}, {}, {}, set()
    tasks, episodes, stats_rows, total = {}, [], [], 0
    for index, (path, episode) in enumerate(loaded):
        task = load_task(episode.meta["task"])
        names = episode.meta["joint_names"]
        order = [names.index(j) for j in JOINT_ORDER]
        q = episode.arrays["robot/joint_positions"][:, order]
        targets = episode.arrays["robot/joint_targets"][:, order]
        targets = np.where(np.isnan(targets), q, targets)
        base = episode.arrays["robot/base_pose"]
        head_pose = calibration.head_camera_poses(episode.arrays["robot/joint_positions"], names, base)
        scene = calibration.scene_of(task, episode.meta)
        scenes.add(scene)
        objects = _environment_state(task, episode)
        objects = np.pad(objects, ((0, 0), (0, object_slots - objects.shape[1])))
        # Next-frame base pose is the kinematic base command.
        base_action = np.concatenate([base[1:], base[-1:]], axis=0)
        hold = episode.arrays.get("robot/hold")
        grip = _holds_from_events(episode) if hold is None else np.nan_to_num(np.asarray(hold, float))
        assist = assist_targets(task, episode)
        assist = np.pad(assist, ((0, 0), (0, assist_slots - assist.shape[1])))
        persona, mode = episode.meta["persona"], episode.meta.get("conditioning", "structured")
        forms = conditioning_forms(task, persona)
        text = task_text(task, mode, forms.get(mode))
        task_index = tasks.setdefault(text, len(tasks))
        form_tasks = {m: tasks.setdefault(task_text(task, m, f), len(tasks)) for m, f in forms.items()}
        n = len(q)
        chunk_index = index // 1000
        episode_stats = {"observation.state": _stats(q), "action": _stats(targets), "observation.base_pose": _stats(base),
                         "observation.environment_state": _stats(objects),
                         calibration.HEAD_POSE_FEATURE: _stats(head_pose)}
        for camera in cameras:
            if camera not in episode.camera_names:
                raise ValueError(f"{path} has no {camera!r} camera; export episodes with the same cameras together")
            frames = episode.frames(camera)
            if len(frames) != n:
                raise ValueError(f"{path}: {camera} has {len(frames)} frames for {n} state rows")
            key = f"observation.images.{camera}"
            video_shapes[key] = list(frames.shape[1:])
            resolutions[camera] = (frames.shape[2], frames.shape[1])
            video_codecs[key] = episode.meta.get("video_codecs", {}).get(camera, "h264")
            target = out / "videos" / f"chunk-{chunk_index:03d}" / key / f"episode_{index:06d}.mp4"
            target.parent.mkdir(parents=True, exist_ok=True)
            source = episode.video_path(camera)
            if source is not None:
                shutil.copyfile(source, target)
            else:
                from .video import VideoWriter
                writer = VideoWriter(target, episode.meta.get("record_hz", 30))
                for frame in frames:
                    writer.write(frame)
                writer.close()
                video_codecs[key] = writer.codec
            episode_stats[key] = _image_stats(frames)
        table = {
            "observation.state": q.astype(np.float32).tolist(),
            "observation.base_pose": base.astype(np.float32).tolist(),
            "observation.environment_state": objects.astype(np.float32).tolist(),
            calibration.HEAD_POSE_FEATURE: head_pose.astype(np.float32).tolist(),
            "action": targets.astype(np.float32).tolist(),
            "action.base_pose": base_action.astype(np.float32).tolist(),
            "action.grip": grip.astype(np.float32).tolist(),
            **({"action.assist": assist.astype(np.float32).tolist()} if assist.shape[1] else {}),
            "timestamp": episode.time.astype(np.float32).tolist(),
            "frame_index": list(range(n)),
            "episode_index": [index] * n,
            "index": list(range(total, total + n)),
            "task_index": [task_index] * n,
        }
        chunk = out / "data" / f"chunk-{chunk_index:03d}"
        chunk.mkdir(parents=True, exist_ok=True)
        columns = {}
        for key, values in table.items():
            array = np.asarray(values)
            if array.ndim == 2:
                flat = pa.array(array.astype(np.float32).ravel(), type=pa.float32())
                columns[key] = pa.FixedSizeListArray.from_arrays(flat, array.shape[1])
            else:
                columns[key] = pa.array(array.astype(np.float32 if key == "timestamp" else np.int64))
        pq.write_table(pa.table(columns), chunk / f"episode_{index:06d}.parquet")
        result = episode.outcome or {}
        episodes.append({"episode_index": index, "tasks": [text], "length": n,
                         "task": task.key, "persona": persona, "seed": episode.meta.get("seed"),
                         "split": episode.meta.get("split"), "scene": scene,
                         "conditioning": episode.meta.get("conditioning"), "policy": episode.meta.get("policy"),
                         "physics": episode.meta.get("physics"), "source": str(path),
                         "personalized_success": result.get("outcome", {}).get("personalized_success"),
                         "process_success": result.get("process", {}).get("preference_success"),
                         "faithful_execution": result.get("execution", {}).get("faithful"),
                         "conditioning_forms": forms, "conditioning_tasks": form_tasks,
                         **fields.get(path, {})})
        stats_rows.append({"episode_index": index, "stats": episode_stats})
        total += n
        fps = fps or episode.meta.get("record_hz", 30)
    vec = lambda shape, names=None: {"dtype": "float32", "shape": [shape], "names": names}
    pose7 = ["x", "y", "z", "qw", "qx", "qy", "qz"]
    info = {
        "codebase_version": "v2.1", "robot_type": robot_type, "fps": fps,
        "total_episodes": len(episodes), "total_frames": total, "total_tasks": len(tasks),
        "total_videos": len(episodes) * len(cameras),
        "total_chunks": (len(episodes) + 999) // 1000, "chunks_size": 1000, "splits": {"train": f"0:{len(episodes)}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": ("videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
                       if cameras else None),
        "features": {
            "observation.state": vec(len(JOINT_ORDER), JOINT_ORDER), "action": vec(len(JOINT_ORDER), JOINT_ORDER),
            "observation.base_pose": vec(7, pose7), "action.base_pose": vec(7, pose7),
            "action.grip": vec(2, ["left", "right"]),
            "observation.environment_state": vec(object_slots or 0),
            calibration.HEAD_POSE_FEATURE: vec(7, pose7),
            "timestamp": {"dtype": "float32", "shape": [1], "names": None},
            "frame_index": {"dtype": "int64", "shape": [1], "names": None},
            "episode_index": {"dtype": "int64", "shape": [1], "names": None},
            "index": {"dtype": "int64", "shape": [1], "names": None},
            "task_index": {"dtype": "int64", "shape": [1], "names": None}},
    }
    width = assist_slots
    if width:  # names when every task in the export has the same commands; zero-padded otherwise
        info["features"]["action.assist"] = vec(width, list(next(iter(assist_names))) if len(assist_names) == 1 else None)
    for key, shape in video_shapes.items():
        info["features"][key] = {
            "dtype": "video", "shape": shape, "names": ["height", "width", "channel"],
            "info": {"video.fps": fps, "video.height": shape[0], "video.width": shape[1], "video.channels": shape[2],
                     "video.codec": video_codecs[key], "video.pix_fmt": "yuv420p", "video.is_depth_map": False,
                     "has_audio": False}}
    (out / "meta" / "info.json").write_text(json.dumps(info, indent=2) + "\n")
    (out / "meta" / "tasks.jsonl").write_text("".join(json.dumps({"task_index": i, "task": t}) + "\n"
                                                      for t, i in sorted(tasks.items(), key=lambda kv: kv[1])))
    (out / "meta" / "episodes.jsonl").write_text("".join(json.dumps(e) + "\n" for e in episodes))
    (out / "meta" / "episodes_stats.jsonl").write_text("".join(json.dumps(s) + "\n" for s in stats_rows))
    (out / "meta" / "cameras.json").write_text(json.dumps(calibration.describe(resolutions, scenes), indent=1) + "\n")
    offset, slices = 0, {}
    for name, joints in GROUPS:
        slices[name] = {"start": offset, "end": offset + len(joints)}
        offset += len(joints)
    modality = {"state": dict(slices, base_pose={"start": 0, "end": 7, "original_key": "observation.base_pose"},
                              head_camera_pose={"start": 0, "end": 7, "original_key": calibration.HEAD_POSE_FEATURE}),
                "action": dict(slices, base_pose={"start": 0, "end": 7, "original_key": "action.base_pose"},
                               grip={"start": 0, "end": 2, "original_key": "action.grip"},
                               **({"assist": {"start": 0, "end": width, "original_key": "action.assist"}} if width else {})),
                "annotation": {"human.task_description": {"original_key": "task_index"}}}
    if video_shapes:
        modality["video"] = {key.rsplit(".", 1)[-1]: {"original_key": key} for key in sorted(video_shapes)}
    (out / "meta" / "modality.json").write_text(json.dumps(modality, indent=2) + "\n")
    return info
