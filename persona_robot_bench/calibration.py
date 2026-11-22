"""Camera calibration for recorded episodes: intrinsics, head-camera poses and scene cameras.

Nothing here needs a simulator or a re-run. The head camera (`sim/cameras.py`)
sits on the G1's D435 mount, a fixed frame of `torso_link`, so its pose at
every recorded row follows from the recorded pelvis pose and joints by forward
kinematics. Scene cameras are static prims; their poses and lenses are read
once from each robot scene and furnished home scene (`python -m
persona_robot_bench obstacles` refreshes `data/cameras.json`), so exports need
no USD at run time. Scenes differ: the home views author their own overview
camera, and focal lengths vary by task.

Conventions: poses are camera-to-world, position (m) and quaternion wxyz, in
the OpenCV camera frame (x right, y down, z forward); a USD camera looks along
-Z with +Y up. Pixels are square: the RTX renderer derives the vertical
aperture from the horizontal one and the render resolution, so `K` follows
from the horizontal field of view alone. `K` puts (0, 0) at the top-left
corner of the top-left pixel.
"""
import functools
import json
import math
import re
from pathlib import Path

import numpy as np

from .kinematics import matrix_to_quat, pose_matrix, quat_to_matrix

CAMERAS_PATH = Path(__file__).resolve().parent / "data" / "cameras.json"
FORMAT = "persona_robot_bench.cameras/1"
CONVENTION = ("camera-to-world poses: position (m) and quaternion wxyz, OpenCV camera frame (x right, y down, "
              "z forward); K maps camera-frame points to pixels, (0, 0) = top-left corner of the top-left pixel")

HEAD_LINK = "torso_link"
HEAD_MOUNT_PRIM = "/World/Robot/torso_link/d435_link"
HEAD_HFOV_DEG = 69.0  # RealSense D435 colour camera
HEAD_APERTURE_MM = 20.955
# Camera prim under the mount: USD cameras look along -Z with +Y up, the mount along +X with +Z up.
HEAD_USD_ORIENT_WXYZ = (0.5, 0.5, -0.5, -0.5)
HEAD_POSE_FEATURE = "observation.camera_pose.head"
SCENE_CAMERAS = {"overview": "/World/Cameras/Overview", "topdown": "/World/Cameras/TopDown"}
USD_TO_OPENCV = np.diag([1.0, -1.0, -1.0])


def camera_name(prim_path):
    """Stream name of a camera prim, as `sim.cameras.CameraRig` names it."""
    known = {path: name for name, path in SCENE_CAMERAS.items()}
    return known.get(prim_path, prim_path.rsplit("/", 1)[-1].lower())


def intrinsics(width, height, hfov_deg):
    fx = width / 2 / math.tan(math.radians(hfov_deg) / 2)
    cx, cy = width / 2, height / 2
    return {"width": int(width), "height": int(height), "fx": fx, "fy": fx, "cx": cx, "cy": cy,
            "K": [[fx, 0.0, cx], [0.0, fx, cy], [0.0, 0.0, 1.0]]}


def head_lens():
    """The head camera's USD lens as `sim/cameras.py` authors it."""
    focal = HEAD_APERTURE_MM / 2 / math.tan(math.radians(HEAD_HFOV_DEG) / 2)
    return {"hfov_deg": HEAD_HFOV_DEG, "focal_length_mm": focal, "horizontal_aperture_mm": HEAD_APERTURE_MM}


@functools.lru_cache(maxsize=1)
def _data():
    return json.loads(CAMERAS_PATH.read_text()) if CAMERAS_PATH.exists() else {}


@functools.lru_cache(maxsize=1)
def head_offset():
    """4x4 of the head camera's OpenCV frame in `torso_link`."""
    mount = _data()["head_mount"]
    optical = np.eye(4)
    optical[:3, :3] = quat_to_matrix(HEAD_USD_ORIENT_WXYZ) @ USD_TO_OPENCV
    return pose_matrix(mount["position"], mount["orientation_wxyz"]) @ optical


def _pose7(matrix):
    return list(map(float, matrix[:3, 3])) + list(map(float, matrix_to_quat(matrix[:3, :3])))


def head_camera_poses(joint_positions, joint_names, base_poses):
    """[T, 7] head camera poses from recorded joints [T, J] and pelvis poses [T, 7]."""
    from .control import g1
    model, offset = g1.model(), head_offset()
    chain = [n for n in model.chain(HEAD_LINK) if n in joint_names]
    columns = [list(joint_names).index(n) for n in chain]
    out = np.empty((len(base_poses), 7))
    for k, (q, base) in enumerate(zip(np.asarray(joint_positions, float)[:, columns], np.asarray(base_poses, float))):
        torso = model.fk(dict(zip(chain, q)), HEAD_LINK, pose_matrix(base[:3], base[3:7]))
        out[k] = _pose7(torso @ offset)
    return out


def scene_of(task, meta):
    """Scene an episode ran in, relative to the repository root (the robot scene unless recorded)."""
    from .registry import REPO_ROOT
    from .task_api import scene_path
    return meta.get("scene") or str(scene_path(task.entry, task.config).relative_to(REPO_ROOT))


def scene_cameras(scene):
    """Static cameras of a scene: {name: OpenCV pose, lens and prim path}."""
    out = {}
    for name, cam in _data().get("scenes", {}).get(scene, {}).items():
        m = pose_matrix(cam["position"], cam["orientation_wxyz"])
        m[:3, :3] = m[:3, :3] @ USD_TO_OPENCV
        pose = _pose7(m)
        lens = {k: cam[k] for k in ("focal_length_mm", "horizontal_aperture_mm", "vertical_aperture_mm",
                                    "clipping_range_m")}
        lens["hfov_deg"] = math.degrees(2 * math.atan(cam["horizontal_aperture_mm"] / 2 / cam["focal_length_mm"]))
        out[name] = {"prim_path": cam["prim_path"], "pose": {"position": pose[:3], "orientation_wxyz": pose[3:]},
                     "lens": lens}
    return out


def describe(resolutions, scenes):
    """`meta/cameras.json` of an export: the head camera and the static cameras of each scene.

    `resolutions` maps each recorded stream to its (width, height); cameras that
    were not recorded keep their pose and lens (for replay) but get no `K`.
    """
    camera_in_link = _pose7(head_offset())  # pose = forward kinematics of `link` @ camera_in_link
    head = {"mount": {"link": HEAD_LINK, "prim_path": HEAD_MOUNT_PRIM,
                      "camera_in_link": {"position": camera_in_link[:3], "orientation_wxyz": camera_in_link[3:]}},
            "lens": head_lens(), "pose_feature": HEAD_POSE_FEATURE}
    out = {"format": FORMAT, "convention": CONVENTION, "head": head,
           "scenes": {scene: scene_cameras(scene) for scene in sorted(scenes)}}
    for name, (width, height) in sorted(resolutions.items()):
        entries = [head] if name == "head" else [s[name] for s in out["scenes"].values() if name in s]
        for entry in entries:
            entry.update(video=f"observation.images.{name}",
                         intrinsics=intrinsics(width, height, entry["lens"]["hfov_deg"]))
    return out


# ---------------------------------------------------------------- extraction (needs pxr)
def _stored_pose(m, rotation=None):
    rotation = m[:3, :3] if rotation is None else rotation
    return {"position": [round(float(v), 6) for v in m[:3, 3]],
            "orientation_wxyz": [round(float(v), 8) + 0.0 for v in matrix_to_quat(rotation)]}  # + 0.0: no -0.0


def extract_cameras(scene_path):
    """Static camera prims of a scene (the robot's own are added at run time)."""
    from pxr import Usd, UsdGeom
    stage = Usd.Stage.Open(str(scene_path))
    cache = UsdGeom.XformCache()
    out = {}
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Camera) or str(prim.GetPath()).startswith("/World/Robot"):
            continue
        camera = UsdGeom.Camera(prim)
        if camera.GetHorizontalApertureOffsetAttr().Get() or camera.GetVerticalApertureOffsetAttr().Get():
            raise ValueError(f"{scene_path}: {prim.GetPath()} has an aperture offset; K assumes a centred image")
        m = np.array(cache.GetLocalToWorldTransform(prim)).T
        rotation = m[:3, :3] / np.linalg.norm(m[:3, :3], axis=0)
        out[camera_name(str(prim.GetPath()))] = {
            "prim_path": str(prim.GetPath()), **_stored_pose(m, rotation),
            "focal_length_mm": round(float(camera.GetFocalLengthAttr().Get()), 6),
            "horizontal_aperture_mm": round(float(camera.GetHorizontalApertureAttr().Get()), 6),
            "vertical_aperture_mm": round(float(camera.GetVerticalApertureAttr().Get()), 6),
            "clipping_range_m": [round(float(v), 6) for v in camera.GetClippingRangeAttr().Get()]}
    return out


def extract_head_mount(scene_path):
    """The D435 mount frame in `torso_link`, from a G1 scene."""
    from pxr import Usd, UsdGeom
    stage = Usd.Stage.Open(str(scene_path))
    cache = UsdGeom.XformCache()
    world = lambda path: np.array(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path))).T
    m = np.linalg.inv(world(HEAD_MOUNT_PRIM.rsplit("/", 1)[0])) @ world(HEAD_MOUNT_PRIM)
    return {"link": HEAD_LINK, "prim_path": HEAD_MOUNT_PRIM, **_stored_pose(m)}


def write_cameras(task_keys):
    """Re-extract the cameras of these tasks' robot and home scenes into the camera file."""
    from .kinematics import KinematicModel
    from .registry import REPO_ROOT, resolve
    from .task_api import scene_path
    data = dict(_data())
    scenes = dict(data.get("scenes", {}))
    for key in task_keys:
        entry = resolve(key)
        config = json.loads((entry.root / "config" / "task.json").read_text())
        for home in (False, True):
            path = scene_path(entry, config, home=home)
            if path.exists():
                scenes[str(path.relative_to(REPO_ROOT))] = extract_cameras(path)
    source = KinematicModel.load().data["source"]
    out = {"source": "camera prims of each task's robot and home scene, and the D435 mount of the G1 in "
                     f"{source}; regenerate with `python -m persona_robot_bench obstacles`",
           "head_mount": extract_head_mount(REPO_ROOT / source), "scenes": dict(sorted(scenes.items()))}
    text = json.dumps(out, indent=1)  # then one line per number list
    text = re.sub(r"\[\s+([^\[\]{}]*?)\s+\]", lambda m: "[" + " ".join(m.group(1).split()) + "]", text)
    CAMERAS_PATH.write_text(text + "\n")
    _data.cache_clear()
    head_offset.cache_clear()
    return {scene: list(cams) for scene, cams in out["scenes"].items()}
