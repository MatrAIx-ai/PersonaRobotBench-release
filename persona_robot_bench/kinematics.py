"""G1 kinematics from the USD physics joints: forward kinematics and damped
least-squares IK. NumPy only at run time; `pxr` is needed only to rebuild
the cached model with `python -m persona_robot_bench.kinematics <scene.usda>`.

Each revolute joint maps parent body0 to child body1 as PhysX does:
    T_child = T_parent @ T(localPos0, localRot0) @ R(axis, q) @ inv(T(localPos1, localRot1))
"""
import json
import math
from pathlib import Path

import numpy as np

MODEL_PATH = Path(__file__).with_name("data") / "g1_kinematics.json"
AXES = {"X": np.array([1.0, 0, 0]), "Y": np.array([0, 1.0, 0]), "Z": np.array([0, 0, 1.0])}


def quat_to_matrix(q):
    w, x, y, z = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def matrix_to_quat(r):
    tr = np.trace(r)
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        q = [0.25 * s, (r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(r)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = math.sqrt(1.0 + r[i, i] - r[j, j] - r[k, k]) * 2
        q = [0.0] * 4
        q[0] = (r[k, j] - r[j, k]) / s
        q[i + 1] = 0.25 * s
        q[j + 1] = (r[j, i] + r[i, j]) / s
        q[k + 1] = (r[k, i] + r[i, k]) / s
    q = np.array(q)
    return q / np.linalg.norm(q) * (1 if q[0] >= 0 else -1)


def pose_matrix(position, quat_wxyz):
    m = np.eye(4)
    m[:3, :3] = quat_to_matrix(quat_wxyz)
    m[:3, 3] = position
    return m


def _skew(a):
    return np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]], dtype=float)


_SKEW = {axis: _skew(a) for axis, a in AXES.items()}
_SKEW2 = {axis: k @ k for axis, k in _SKEW.items()}
_EYE3, _EYE4 = np.eye(3), np.eye(4)


def _rotation(axis, angle):
    """Rotation about a joint axis (Rodrigues); the axis matrices are precomputed (IK hot path)."""
    m = _EYE4.copy()
    m[:3, :3] = _EYE3 + math.sin(angle) * _SKEW[axis] + (1 - math.cos(angle)) * _SKEW2[axis]
    return m


class KinematicModel:
    def __init__(self, data):
        self.root = data["root"]
        self.joints = {}
        for name, j in data["joints"].items():
            self.joints[name] = {
                "parent": j["parent"], "child": j["child"], "type": j["type"], "axis": j.get("axis"),
                "lower": math.radians(j["lower_deg"]) if j.get("lower_deg") is not None else -math.inf,
                "upper": math.radians(j["upper_deg"]) if j.get("upper_deg") is not None else math.inf,
                "T0": pose_matrix(j["local_pos0"], j["local_rot0"]),
                "T1inv": np.linalg.inv(pose_matrix(j["local_pos1"], j["local_rot1"])),
            }
        self.parent_joint = {j["child"]: name for name, j in self.joints.items()}
        self.data = data
        self._chains = {}

    @classmethod
    def load(cls, path=MODEL_PATH):
        return cls(json.loads(Path(path).read_text()))

    def revolute_joints(self):
        return [n for n, j in self.joints.items() if j["type"] == "revolute"]

    def chain(self, tip):
        """Joint names from the root body to `tip`, root first."""
        if tip not in self._chains:
            names, body = [], tip
            while body != self.root:
                joint = self.parent_joint[body]
                names.append(joint)
                body = self.joints[joint]["parent"]
            self._chains[tip] = names[::-1]
        return self._chains[tip]

    def limits(self, names):
        return (np.array([self.joints[n]["lower"] for n in names]),
                np.array([self.joints[n]["upper"] for n in names]))

    def fk(self, q, tip, base=None, frames=False):
        """World 4x4 of `tip`; with frames=True also each revolute joint's (axis, origin) in world."""
        transform = np.eye(4) if base is None else np.asarray(base, dtype=float)
        joint_frames = {}
        for name in self.chain(tip):
            j = self.joints[name]
            joint_frame = transform @ j["T0"]
            if j["type"] == "revolute":
                joint_frames[name] = (joint_frame[:3, :3] @ AXES[j["axis"]], joint_frame[:3, 3])
                joint_frame = joint_frame @ _rotation(j["axis"], q.get(name, 0.0))
            transform = joint_frame @ j["T1inv"]
        return (transform, joint_frames) if frames else transform

    def fk_many(self, q, tips, base=None):
        """World 4x4 of several bodies in one pass: shared chain prefixes are computed once.
        Same products in the same order as `fk`, so the results are identical."""
        known = {self.root: np.eye(4) if base is None else np.asarray(base, dtype=float)}
        out = {}
        for tip in tips:
            chain = self.chain(tip)
            k = len(chain)
            while k > 0 and self.joints[chain[k - 1]]["child"] not in known:
                k -= 1
            transform = known[self.joints[chain[k - 1]]["child"]] if k else known[self.root]
            for name in chain[k:]:
                j = self.joints[name]
                joint_frame = transform @ j["T0"]
                if j["type"] == "revolute":
                    joint_frame = joint_frame @ _rotation(j["axis"], q.get(name, 0.0))
                transform = joint_frame @ j["T1inv"]
                known[j["child"]] = transform
            out[tip] = transform
        return out


def _rotation_error(current, target):
    r = target @ current.T
    angle = math.acos(max(-1.0, min(1.0, (np.trace(r) - 1) / 2)))
    if angle < 1e-9:
        return np.zeros(3)
    axis = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]]) / (2 * math.sin(angle))
    return axis * angle


def solve_ik(model, targets, q_init, active, base=None, posture=None, iterations=200,
             damping=0.05, posture_weight=0.02, tolerance=(0.003, 0.03)):
    """Damped least-squares IK for several tips sharing `active` joints.

    targets: {tip_body: {"position": xyz, "rotation": 3x3 or None, "offset": tip-frame xyz}}
    posture_weight: null-space pull toward `posture`, one value or {joint: weight}.
    Returns (q dict, info) where info reports the per-tip residuals.
    """
    q = dict(q_init)
    names = list(active)
    low, high = model.limits(names)
    x = np.clip(np.array([q.get(n, 0.0) for n in names]), low, high)
    rest = np.array([(posture or {}).get(n, q.get(n, 0.0)) for n in names])
    if isinstance(posture_weight, dict):  # per-joint weights, default 0.02
        posture_weight = np.array([posture_weight.get(n, 0.02) for n in names])
    for _ in range(iterations):
        q.update(zip(names, x))
        rows, errors, done = [], [], True
        for tip, target in targets.items():
            transform, frames = model.fk(q, tip, base, frames=True)
            point = transform[:3, :3] @ np.asarray(target.get("offset", (0, 0, 0)), float) + transform[:3, 3]
            pos_err = np.asarray(target["position"], float) - point
            jac = np.zeros((6, len(names)))
            cols = [k for k, name in enumerate(names) if name in frames]
            if cols:
                axes = np.array([frames[names[k]][0] for k in cols])
                origins = np.array([frames[names[k]][1] for k in cols])
                jac[:3, cols] = np.cross(axes, point - origins).T  # one call: np.cross is slow per 3-vector
                jac[3:, cols] = axes.T
            if target.get("rotation") is not None:
                rot_err = _rotation_error(transform[:3, :3], np.asarray(target["rotation"], float))
                rows.append(jac)
                errors.append(np.concatenate([pos_err, rot_err * target.get("rotation_weight", 0.3)]))
                jac[3:] *= target.get("rotation_weight", 0.3)
                done &= np.linalg.norm(pos_err) < tolerance[0] and np.linalg.norm(rot_err) < tolerance[1]
            else:
                rows.append(jac[:3])
                errors.append(pos_err)
                done &= np.linalg.norm(pos_err) < tolerance[0]
        if done:
            break
        J, e = np.vstack(rows), np.concatenate(errors)
        JJt = J @ J.T + damping ** 2 * np.eye(len(e))
        dx = J.T @ np.linalg.solve(JJt, e)
        # Null-space pull toward the rest posture keeps elbows and waist natural.
        null = np.eye(len(names)) - J.T @ np.linalg.solve(JJt, J)
        dx += null @ (posture_weight * (rest - x))
        step = np.linalg.norm(dx)
        if step > 0.2:
            dx *= 0.2 / step
        x = np.clip(x + dx, low, high)
    q.update(zip(names, x))
    info = {}
    for tip, target in targets.items():
        transform = model.fk(q, tip, base)
        point = transform[:3, :3] @ np.asarray(target.get("offset", (0, 0, 0)), float) + transform[:3, 3]
        info[tip] = {"position_error_m": float(np.linalg.norm(np.asarray(target["position"]) - point))}
        if target.get("rotation") is not None:
            info[tip]["rotation_error_rad"] = float(np.linalg.norm(
                _rotation_error(transform[:3, :3], np.asarray(target["rotation"], float))))
    return q, info


def extract_from_usd(scene_path, robot_path="/World/Robot", root="pelvis"):
    """Read joint frames from a composed G1 stage (needs pxr)."""
    from pxr import Usd, UsdPhysics
    stage = Usd.Stage.Open(str(scene_path))
    robot = stage.GetPrimAtPath(robot_path)
    joints = {}
    for prim in Usd.PrimRange(robot):
        if not prim.IsA(UsdPhysics.Joint) or prim.GetName() == "TaskBaseAnchor":
            continue
        joint = UsdPhysics.Joint(prim)
        body0, body1 = joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()
        if not body0 or not body1:
            continue
        entry = {"parent": body0[0].name, "child": body1[0].name,
                 "type": "revolute" if prim.IsA(UsdPhysics.RevoluteJoint) else "fixed",
                 "local_pos0": list(joint.GetLocalPos0Attr().Get()), "local_pos1": list(joint.GetLocalPos1Attr().Get())}
        for key, attr in (("local_rot0", joint.GetLocalRot0Attr()), ("local_rot1", joint.GetLocalRot1Attr())):
            value = attr.Get()
            entry[key] = [value.GetReal(), *value.GetImaginary()]
        if entry["type"] == "revolute":
            revolute = UsdPhysics.RevoluteJoint(prim)
            entry.update(axis=revolute.GetAxisAttr().Get(), lower_deg=revolute.GetLowerLimitAttr().Get(),
                         upper_deg=revolute.GetUpperLimitAttr().Get())
        name = prim.GetName() if prim.GetName() != "AssemblerFixedJoint" else f"{body1[0].name}_fixed"
        joints[name] = entry
    return {"source": str(scene_path), "robot_path": robot_path, "root": root, "joints": joints}


if __name__ == "__main__":
    import sys
    MODEL_PATH.parent.mkdir(exist_ok=True)
    MODEL_PATH.write_text(json.dumps(extract_from_usd(sys.argv[1]), indent=1) + "\n")
    print("wrote", MODEL_PATH)
