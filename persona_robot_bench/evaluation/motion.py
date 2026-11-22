"""Kinematic descriptors from released positions/parameters; no demographics."""
import hashlib
from pathlib import Path


def trajectory_features(joints, timestamps, *, left_hand, right_hand, pelvis=0):
    import numpy as np
    joints = np.asarray(joints, dtype=float)
    times = np.asarray(timestamps, dtype=float)
    if joints.ndim != 3 or joints.shape[-1] != 3 or len(joints) < 4 or times.shape != (len(joints),):
        raise ValueError("Expected >=4 frames of [T,J,3] positions and [T] timestamps")
    if not np.isfinite(joints).all() or not np.isfinite(times).all() or not (np.diff(times) > 0).all():
        raise ValueError("Motion must be finite with strictly increasing timestamps")
    if not all(0 <= index < joints.shape[1] for index in (left_hand, right_hand, pelvis)):
        raise ValueError("Joint indices outside released topology")
    # Pelvis-relative motion removes global position and drift, preserving physical scale.
    relative = joints[:, [left_hand, right_hand], :] - joints[:, [pelvis], :]
    velocity = np.diff(relative, axis=0) / np.diff(times)[:,None,None]
    speed = np.linalg.norm(velocity, axis=-1)
    midpoint_times = (times[:-1] + times[1:]) / 2
    acceleration = np.linalg.norm(np.diff(velocity, axis=0) / np.diff(midpoint_times)[:,None,None], axis=-1)
    names, values = [], []
    for hand, index in (("left",0), ("right",1)):
        names.extend([f"{hand}_speed_mean_m_s", f"{hand}_speed_std_m_s", f"{hand}_speed_p90_m_s",
                      f"{hand}_acceleration_mean_m_s2", f"{hand}_amplitude_m"])
        values.extend([float(speed[:,index].mean()), float(speed[:,index].std()),
                       float(np.quantile(speed[:,index], .9)), float(acceleration[:,index].mean()),
                       float(np.linalg.norm(np.ptp(relative[:,index], axis=0)))])
    names.append("left_speed_fraction")
    values.append(float(speed[:,0].sum() / max(speed.sum(), 1e-12)))
    return {"vector": values, "names": names, "frames": len(joints),
            "method": "pelvis_relative_hand_kinematics_v1", "contains_identity_label": False,
            "units": "m,s", "limitation": "Hand segment motion, not finger kinematics; no anatomical retargeting"}


def xsens_features(path):
    import numpy as np
    path = Path(path)
    with np.load(path, allow_pickle=False) as data:
        result = trajectory_features(data["joints"], data["timestamps"], left_hand=14, right_hand=10)
    result["source_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def ntu_features(path):
    """Use frame index, not an assumed capture FPS absent sequence timestamps."""
    import numpy as np
    from persona_robot_bench.datasets.ntu120 import NTU120Dataset
    path = Path(path)
    joints, states = NTU120Dataset.read_skeleton(path)
    states = np.asarray(states)
    if not np.isin(states, [1,2]).all():
        raise ValueError("Untracked joints require an explicit missing-data protocol")
    result = trajectory_features(joints, np.arange(len(joints)), left_hand=7, right_hand=11)
    result["names"] = [name.replace("m_s2", "m_frame2").replace("m_s", "m_frame") for name in result["names"]]
    result.update(method="pelvis_relative_hand_per_frame_kinematics_v1", units="m,frame",
                  source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  inferred_joint_fraction=float((states == 1).mean()),
                  limitation="Includes released tracked/inferred Kinect joints; per-frame displacement, no assumed FPS")
    return result


def arctic_translation_features(left_translation_m, right_translation_m, object_parameters):
    """Describe released MANO translations relative to object origin, per frame.

    MANO translations are model parameters, not decoded anatomical wrist joints.
    ARCTIC object columns 4:7 are millimeters; no capture FPS is assumed.
    """
    import numpy as np
    left = np.asarray(left_translation_m, dtype=float)
    right = np.asarray(right_translation_m, dtype=float)
    obj = np.asarray(object_parameters, dtype=float)
    if (left.ndim != 2 or left.shape[1:] != (3,) or right.shape != left.shape
            or obj.shape != (len(left), 7) or not np.isfinite(obj).all()):
        raise ValueError("ARCTIC requires matching [T,3] MANO translations and [T,7] object parameters")
    positions = np.stack([obj[:, 4:7] / 1000.0, left, right], axis=1)
    result = trajectory_features(positions, np.arange(len(left)), left_hand=1, right_hand=2)
    result["names"] = [name.replace("m_s2", "m_frame2").replace("m_s", "m_frame")
                       .replace("left_", "left_mano_translation_")
                       .replace("right_", "right_mano_translation_") for name in result["names"]]
    result.update(method="object_relative_mano_translation_per_frame_v1", units="m,frame",
                  source_object_translation_units="mm", source_mano_translation_units="m",
                  reference_frame="world axes, translated by the object origin; not object-rotated axes",
                  limitation="MANO translation parameters, not wrist joints or finger motion; no assumed FPS; "
                             "no identity/demographic/shape parameter is a feature")
    return result


def arctic_features(mano_path, object_path, *, mano_sha256, object_sha256):
    """Verify released-file hashes before opening the source's pickled dictionary."""
    import numpy as np
    paths = {"mano": Path(mano_path), "object": Path(object_path)}
    expected = {"mano": mano_sha256, "object": object_sha256}
    hashes = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()}
    if any(not expected[name] or hashes[name] != expected[name] for name in paths):
        raise ValueError("ARCTIC features require matching released-source SHA256 provenance")
    mano = np.load(paths["mano"], allow_pickle=True).item()
    obj = np.load(paths["object"], allow_pickle=False)
    result = arctic_translation_features(mano["left"]["trans"], mano["right"]["trans"], obj)
    result["source_sha256"] = hashes
    return result
