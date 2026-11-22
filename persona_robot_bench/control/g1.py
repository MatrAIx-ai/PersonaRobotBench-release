"""Unitree G1 (29 DoF + three-finger hands) constants used by the controllers."""
import functools
import json
from pathlib import Path

import numpy as np

from ..kinematics import KinematicModel

WAIST = ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")
ARM = {side: tuple(f"{side}_{j}_joint" for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
                                                    "wrist_roll", "wrist_pitch", "wrist_yaw"))
       for side in ("left", "right")}
LEG = {side: tuple(f"{side}_{j}_joint" for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee",
                                                    "ankle_pitch", "ankle_roll"))
       for side in ("left", "right")}
HAND = {side: tuple(f"{side}_hand_{j}_joint" for j in ("index_0", "index_1", "middle_0", "middle_1",
                                                         "thumb_0", "thumb_1", "thumb_2"))
        for side in ("left", "right")}
PALM = {side: f"{side}_hand_palm_link" for side in ("left", "right")}
FOOT = {side: f"{side}_ankle_roll_link" for side in ("left", "right")}

# Grasp center between thumb and fingers, in the palm link frame (fingers point along +X).
TCP_OFFSET = {"left": (0.08, -0.03, 0.0), "right": (0.08, 0.03, 0.0)}

# Matches each task's config/robot.json home pose.
HOME = {
    "left_hip_pitch_joint": -0.1, "right_hip_pitch_joint": -0.1, "left_knee_joint": 0.3, "right_knee_joint": 0.3,
    "left_ankle_pitch_joint": -0.2, "right_ankle_pitch_joint": -0.2, "left_elbow_joint": 0.8, "right_elbow_joint": 0.8,
    "left_shoulder_roll_joint": 0.16, "right_shoulder_roll_joint": -0.16,
    "left_shoulder_pitch_joint": 0.15, "right_shoulder_pitch_joint": 0.15,
}

# Hand postures (rad). Signs follow each hand's joint limits: the left fingers close
# toward negative angles, the right fingers toward positive angles.
HAND_OPEN = {name: 0.0 for side in HAND for name in HAND[side]}
HAND_CLOSED = {
    "left_hand_index_0_joint": -0.9, "left_hand_index_1_joint": -0.9, "left_hand_middle_0_joint": -0.9,
    "left_hand_middle_1_joint": -0.9, "left_hand_thumb_0_joint": 0.0, "left_hand_thumb_1_joint": 0.5,
    "left_hand_thumb_2_joint": 0.9,
    "right_hand_index_0_joint": 0.9, "right_hand_index_1_joint": 0.9, "right_hand_middle_0_joint": 0.9,
    "right_hand_middle_1_joint": 0.9, "right_hand_thumb_0_joint": 0.0, "right_hand_thumb_1_joint": -0.5,
    "right_hand_thumb_2_joint": -0.9,
}

# Flat-hand (palm-down) grasps: thumb folded fully under the palm so it does not reach the surface.
THUMB_TUCK = {"left_hand_thumb_1_joint": 1.04, "left_hand_thumb_2_joint": 1.74,
              "right_hand_thumb_1_joint": -1.04, "right_hand_thumb_2_joint": -1.74}

STANDING_PELVIS_Z = 0.79
# Collision footprint around the pelvis axis for base placement:
# (z from, z to relative to the pelvis, radius).
FOOTPRINT = ((-0.79, -0.15, 0.15), (-0.15, 0.55, 0.19))


# Controller range of the waist (rad), much narrower than the hardware's +-150 deg yaw:
# IK otherwise reaches by twisting the torso, which collides and does not track under load.
def _fold(side, pitch, elbow, roll=0.3):
    return {f"{side}_shoulder_pitch_joint": pitch, f"{side}_shoulder_roll_joint": roll if side == "left" else -roll,
            f"{side}_shoulder_yaw_joint": 0.0, f"{side}_elbow_joint": elbow, f"{side}_wrist_roll_joint": 0.0,
            f"{side}_wrist_pitch_joint": 0.0, f"{side}_wrist_yaw_joint": 0.0}


# A free arm is folded out of the way: against the chest, higher on the chest, or hanging back
# along the body (used when crouching or leaning puts the chest over furniture).
FOLDS = {side: (_fold(side, -0.3, 1.8), _fold(side, -0.8, 2.0), _fold(side, 0.4, 0.6, 0.2)) for side in ("left", "right")}

WAIST_LIMITS = {"waist_yaw_joint": (-1.4, 1.4), "waist_roll_joint": (-0.52, 0.52), "waist_pitch_joint": (-0.2, 0.52)}
# Null-space pull toward HOME during arm IK: the torso stays upright unless the arm needs it.
POSTURE_WEIGHTS = {"waist_yaw_joint": 0.25, "waist_roll_joint": 0.4, "waist_pitch_joint": 0.15}


@functools.lru_cache(maxsize=1)
def model():
    m = KinematicModel.load()
    for name, (low, high) in WAIST_LIMITS.items():
        m.joints[name]["lower"] = max(m.joints[name]["lower"], low)
        m.joints[name]["upper"] = min(m.joints[name]["upper"], high)
    return m


COLLISION_BOXES_PATH = Path(__file__).resolve().parent.parent / "data" / "g1_collision_boxes.json"


@functools.lru_cache(maxsize=1)
def _link_samples():
    """Per arm/hand link: corners and centre of its collision box, in the link frame."""
    links = json.loads(COLLISION_BOXES_PATH.read_text())["links"]
    samples = {}
    for name, box in links.items():
        lo, hi = np.asarray(box["min"]), np.asarray(box["max"])
        corners = [[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
        samples[name] = np.vstack([corners, (lo + hi) / 2])
    return samples


def collision_points(q, base, sides=("left", "right")):
    """World points on the arm and hand collision geometry: {side: (N, 3)}."""
    m = model()
    out = {}
    for side in sides:
        links = [(link, local) for link, local in _link_samples().items() if link.startswith(side)]
        frames = m.fk_many(q, [link for link, _ in links], base)
        out[side] = np.vstack([local @ frames[link][:3, :3].T + frames[link][:3, 3] for link, local in links])
    return out


def sample_links(side):
    """Link name of every point `collision_points` returns for `side`, in order."""
    return [link for link, local in _link_samples().items() if link.startswith(side) for _ in local]
