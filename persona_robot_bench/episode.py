"""Recorded episode: time series of robot and object state, events and scores.

Stored as HDF5 (`.h5`/`.hdf5`, needs h5py) or NumPy (`.npz`). Array keys:

  time                          [T] seconds since reset
  robot/joint_positions         [T, J] rad
  robot/joint_velocities        [T, J] rad/s
  robot/joint_targets           [T, J] rad, NaN where nothing was commanded
  robot/base_pose               [T, 7] xyz + wxyz quaternion
  robot/left_palm_pose          [T, 7]
  robot/right_palm_pose         [T, 7]
  objects/<name>/pose           [T, 7]
  objects/<name>/fold_angles    [T, K] rad, hinged panels of garments and lids (`fold_joints` in the
                                task config); meta["fold_joint_names"][<name>] names the K columns
  fixtures/<name>/position      [T] joint value (rad or m) of doors, drawers, knobs, lids
  cameras/<name>/time           [K] capture times; frames are in `<name>.mp4` next to the
                                episode file (meta["videos"]) or, unencoded, in cameras/<name>/rgb

`meta`, `events` and `outcome` are JSON-serializable and stored as JSON text.

The rows hold the whole scene, so an episode can be re-rendered from them
(`replay.scene_state`). The lift-table height has no column of its own: the
tabletop is an object, and its surface height is the top face of its pose.
"""
import json
import shutil
from pathlib import Path

import numpy as np

FORMAT = "persona_robot_bench.episode/1"


class Episode:
    def __init__(self, meta, arrays, events=None, outcome=None):
        self.meta = dict(meta)
        self.arrays = dict(arrays)
        self.events = list(events or [])
        self.outcome = dict(outcome or {})

    @property
    def time(self):
        return self.arrays["time"]

    @property
    def object_names(self):
        return self.meta.get("object_names") or sorted(
            k.split("/")[1] for k in self.arrays if k.startswith("objects/") and k.endswith("/pose"))

    def object_pose(self, name):
        pose = self.arrays[f"objects/{name}/pose"]
        return pose[:, :3], pose[:, 3:7]

    @property
    def fold_joint_names(self):
        return self.meta.get("fold_joint_names") or {}

    def get(self, key):
        return self.arrays.get(key)

    def duration(self):
        t = self.time
        return float(t[-1] - t[0]) if len(t) else 0.0

    @property
    def camera_names(self):
        return sorted({k.split("/")[1] for k in self.arrays if k.startswith("cameras/")})

    def video_path(self, camera):
        """MP4 of a camera stream, or None when its frames are stored unencoded."""
        name = self.meta.get("videos", {}).get(camera)
        if name is None:
            return None
        path = Path(name)
        return path if path.is_absolute() else Path(self.meta.get("_folder", ".")) / path

    def frames(self, camera):
        if f"cameras/{camera}/rgb" in self.arrays:
            return self.arrays[f"cameras/{camera}/rgb"]
        from .video import read_frames
        return read_frames(self.video_path(camera))

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        videos = {}
        for camera in self.meta.get("videos", {}):
            source, target = self.video_path(camera), path.parent / f"{camera}.mp4"
            if source.resolve() != target.resolve():
                shutil.move(str(source), target)
            videos[camera] = target.name
        if videos:
            self.meta["videos"] = videos
        self.meta["_folder"] = str(path.parent)
        meta = {k: v for k, v in self.meta.items() if k != "_folder"}
        header = json.dumps({"format": FORMAT, "meta": meta, "events": self.events,
                             "outcome": self.outcome}, default=_json_default)
        if path.suffix in (".h5", ".hdf5"):
            import h5py
            with h5py.File(path, "w") as f:
                f.attrs["header"] = header
                for key, value in self.arrays.items():
                    value = np.asarray(value)
                    big = value.ndim >= 3
                    f.create_dataset(key, data=value, compression="gzip" if big else None,
                                     chunks=(1, *value.shape[1:]) if big and len(value) else None)
        elif path.suffix == ".npz":
            payload = {k.replace("/", "__"): np.asarray(v) for k, v in self.arrays.items()}
            np.savez_compressed(path, __header__=np.array(header), **payload)
        else:
            raise ValueError("Episode files must end in .h5, .hdf5 or .npz")
        return path

    @classmethod
    def load(cls, path):
        path = Path(path)
        header = read_header(path)
        if path.suffix in (".h5", ".hdf5"):
            import h5py
            arrays = {}
            with h5py.File(path, "r") as f:
                f.visititems(lambda name, obj: arrays.__setitem__(name, obj[()]) if hasattr(obj, "shape") else None)
        else:
            with np.load(path, allow_pickle=False) as data:
                arrays = {k.replace("__", "/"): data[k] for k in data.files if k != "__header__"}
        return cls(dict(header["meta"], _folder=str(path.parent)), arrays, header["events"], header["outcome"])


def read_header(path):
    """`meta`, `events` and `outcome` of an episode file, without loading its arrays."""
    path = Path(path)
    if path.suffix in (".h5", ".hdf5"):
        import h5py
        with h5py.File(path, "r") as f:
            header = json.loads(f.attrs["header"])
    else:
        with np.load(path, allow_pickle=False) as data:
            header = json.loads(str(data["__header__"]))
    if header.get("format") != FORMAT:
        raise ValueError(f"{path} is not a {FORMAT} file")
    return header


def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Not JSON serializable: {type(value).__name__}")


class EpisodeRecorder:
    """Accumulates samples at a fixed rate; the simulator loop calls `maybe_record`."""

    def __init__(self, meta, joint_names, object_names, record_hz=30.0, fixture_names=(), video_dir=None,
                 fold_joints=None):
        self.meta = dict(meta, joint_names=list(joint_names), object_names=list(object_names),
                         fixture_names=list(fixture_names), record_hz=float(record_hz),
                         fold_joint_names={k: list(v) for k, v in (fold_joints or {}).items()})
        self.period = 1.0 / float(record_hz)
        self.next_time = 0.0
        self.rows = []
        self.events = []
        self.frames = {}
        self.video_dir = Path(video_dir) if video_dir else None
        self.writers = {}

    def maybe_record(self, t, **sample):
        if t + 1e-9 < self.next_time:
            return False
        self.record(t, **sample)
        self.next_time = t + self.period
        return True

    def record(self, t, joint_positions=None, joint_velocities=None, joint_targets=None,
               base_pose=None, left_palm_pose=None, right_palm_pose=None, hold=None, objects=None):
        self.rows.append({"t": float(t), "joint_positions": joint_positions, "joint_velocities": joint_velocities,
                          "joint_targets": joint_targets, "base_pose": base_pose,
                          "left_palm_pose": left_palm_pose, "right_palm_pose": right_palm_pose,
                          "hold": hold, "objects": objects or {}})

    def add_frame(self, camera, t, rgb):
        """One camera frame; encoded straight to MP4 when the recorder has a video folder."""
        self.frames.setdefault(camera, ([], []))
        self.frames[camera][0].append(float(t))
        if self.video_dir is None:
            self.frames[camera][1].append(np.asarray(rgb, dtype=np.uint8))
            return
        if camera not in self.writers:
            from .video import VideoWriter
            self.writers[camera] = VideoWriter(self.video_dir / f"{camera}.mp4", 1.0 / self.period)
        self.writers[camera].write(rgb)

    def event(self, t, kind, **data):
        self.events.append({"time": float(t), "kind": kind, **data})

    def finish(self, outcome=None):
        joints = len(self.meta["joint_names"])
        arrays = {"time": np.array([r["t"] for r in self.rows], dtype=np.float64)}
        for key, width in (("joint_positions", joints), ("joint_velocities", joints), ("joint_targets", joints),
                           ("base_pose", 7), ("left_palm_pose", 7), ("right_palm_pose", 7), ("hold", 2)):
            if any(r[key] is not None for r in self.rows):
                arrays["robot/" + key] = np.array(
                    [r[key] if r[key] is not None else [np.nan] * width for r in self.rows], dtype=np.float32)
        for name in self.meta["object_names"]:
            arrays[f"objects/{name}/pose"] = np.array(
                [_pose7(r["objects"].get(name)) for r in self.rows], dtype=np.float64)
        for name, joints in self.meta["fold_joint_names"].items():
            arrays[f"objects/{name}/fold_angles"] = np.array(
                [[r["objects"].get(name, {}).get("fold_angles_rad", {}).get(k, np.nan) for k in joints]
                 for r in self.rows], dtype=np.float64).reshape(len(self.rows), len(joints))
        for name in self.meta["fixture_names"]:
            arrays[f"fixtures/{name}/position"] = np.array(
                [r["objects"].get(name, {}).get("joint_position", np.nan) for r in self.rows], dtype=np.float64)
        for camera, (times, frames) in self.frames.items():
            arrays[f"cameras/{camera}/time"] = np.array(times)
            if frames:
                arrays[f"cameras/{camera}/rgb"] = np.stack(frames)
        for camera, writer in self.writers.items():
            writer.close()
            self.meta.setdefault("videos", {})[camera] = str(writer.path)
            self.meta.setdefault("video_codecs", {})[camera] = writer.codec
        return Episode(self.meta, arrays, self.events, outcome)


def _pose7(pose):
    if pose is None:
        return [np.nan] * 7
    if isinstance(pose, dict):
        return list(pose["position"]) + list(pose["orientation_wxyz"])
    return list(pose)
