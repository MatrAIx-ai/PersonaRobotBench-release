"""Depth-selected native-fingertip presses, without task state or goal access.

The input is a measured robot configuration and a surface point/normal obtained
from RGB-D. The controller reads only the robot's USD joint tree and produces
named joint drive targets. It never writes a pose, manipulates a passive joint,
reads a task configuration, or decides which object/button/persona to select.

Depth utilities use optical Z depth in metres (distance to the image plane),
not Euclidean distance to the camera. Camera matrices use column vectors and
OpenCV optical axes: +X right, +Y down, +Z forward.
"""
from __future__ import annotations

import math
from numbers import Real

import numpy as np


def _positive(value, label, *, maximum=None):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{label} must be finite and positive")
    if maximum is not None and value > maximum:
        raise ValueError(f"{label} must be at most {maximum}")
    return float(value)


def _vector(value, label, length=3):
    result = np.asarray(value, dtype=float)
    if result.shape != (length,) or not np.isfinite(result).all():
        raise ValueError(f"{label} must contain {length} finite values")
    return result.copy()


def _camera_matrix(camera_world):
    matrix = np.asarray(camera_world, dtype=float)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError("camera_world must be a finite 4 x 4 matrix")
    if not np.allclose(matrix[3], [0., 0., 0., 1.], atol=1e-7):
        raise ValueError("camera_world must use homogeneous column-vector convention")
    rotation = matrix[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6) or not np.isclose(np.linalg.det(rotation), 1., atol=1e-6):
        raise ValueError("camera_world must contain a proper rigid rotation without scale")
    return matrix


def usd_camera_to_optical(camera_world_row_matrix, meters_per_unit=1.):
    """Convert a USD/Gf row-vector camera world transform to this module's API.

    USD cameras look along -Z with +Y up. Supply the measured camera world pose,
    including any moving robot parent, rather than an obsolete authored pose.
    """
    scale = _positive(meters_per_unit, "meters_per_unit")
    result = np.asarray(camera_world_row_matrix, dtype=float).T @ np.diag([1., -1., -1., 1.])
    result[:3, 3] *= scale
    return _camera_matrix(result).copy()


def _depth_inputs(depth, u, v, intrinsics, camera_world):
    values = np.asarray(depth)
    if values.ndim != 2 or values.size == 0 or not np.issubdtype(values.dtype, np.number):
        raise ValueError("depth must be a nonempty H x W numeric image")
    height, width = values.shape
    pixel = _vector([u, v], "pixel", 2)
    if not (0 <= pixel[0] <= width - 1 and 0 <= pixel[1] <= height - 1):
        raise ValueError("Selected pixel is outside the depth image")
    fx, fy = (_positive(intrinsics[k], k) for k in ("fx", "fy"))
    cx, cy = _vector([intrinsics["cx"], intrinsics["cy"]], "principal point", 2)
    if "width" in intrinsics and intrinsics["width"] != width:
        raise ValueError("Depth width differs from the supplied camera calibration")
    if "height" in intrinsics and intrinsics["height"] != height:
        raise ValueError("Depth height differs from the supplied camera calibration")
    matrix = _camera_matrix(camera_world)
    column, row = np.floor(pixel + .5).astype(int)
    z = float(values[row, column])
    _positive(z, "selected optical depth")
    ray = np.array([(pixel[0] - cx) / fx, (pixel[1] - cy) / fy, 1.])
    return values, pixel, (column, row), (fx, fy, cx, cy), matrix, z, ray


def deproject_pixel(depth, u, v, intrinsics, camera_world):
    """Return the selected RGB-D point in world metres, with no geometry lookup.

    ``intrinsics`` contains fx/fy/cx/cy in pixels, optionally width/height. Pixel
    coordinates refer to that exact depth/RGB image; no resize is inferred.
    Fractional coordinates use the nearest depth sample and the requested ray.
    """
    _, _, _, _, matrix, z, ray = _depth_inputs(depth, u, v, intrinsics, camera_world)
    return matrix[:3, 3] + matrix[:3, :3] @ (ray * z)


def estimate_surface(depth, u, v, intrinsics, camera_world, *, patch_radius=4,
                     max_depth_jump_m=.03, plane_tolerance_m=.002,
                     min_points=9, min_inlier_fraction=.65):
    """Robustly fit a local depth plane and orient its normal away from camera.

    A deterministic RANSAC rejects nearby depth outliers. The selected ray must
    belong to the fitted plane; sparse, discontinuous or degenerate patches fail
    explicitly. The returned normal points *into* the observed surface, suitable
    for a press approaching from the camera-facing side.
    """
    if type(patch_radius) is not int or patch_radius < 1:
        raise ValueError("patch_radius must be a positive integer")
    if type(min_points) is not int or min_points < 6:
        raise ValueError("min_points must be an integer of at least six")
    jump = _positive(max_depth_jump_m, "max_depth_jump_m")
    tolerance = _positive(plane_tolerance_m, "plane_tolerance_m")
    fraction = _positive(min_inlier_fraction, "min_inlier_fraction", maximum=1.)
    values, pixel, (column, row), (fx, fy, cx, cy), matrix, z, ray = _depth_inputs(
        depth, u, v, intrinsics, camera_world,
    )
    height, width = values.shape
    x0, x1 = max(0, column-patch_radius), min(width, column+patch_radius+1)
    y0, y1 = max(0, row-patch_radius), min(height, row+patch_radius+1)
    patch = np.asarray(values[y0:y1, x0:x1], dtype=float)
    rows, columns = np.mgrid[y0:y1, x0:x1]
    valid = np.isfinite(patch) & (patch > 0) & (np.abs(patch-z) <= jump)
    if int(valid.sum()) < min_points:
        raise ValueError("Not enough valid depth samples near the selected surface")
    depths = patch[valid]
    optical = np.column_stack(((columns[valid]-cx)*depths/fx,
                               (rows[valid]-cy)*depths/fy, depths))
    selected = ray*z
    rng = np.random.default_rng(0)
    best = None
    for _ in range(96):
        a, b, c = optical[rng.choice(len(optical), 3, replace=False)]
        normal = np.cross(b-a, c-a)
        norm = np.linalg.norm(normal)
        if norm < 1e-12:
            continue
        normal /= norm
        if abs(np.dot(selected-a, normal)) > tolerance:
            continue
        distances = np.abs((optical-a) @ normal)
        inliers = distances <= tolerance
        rank = (int(inliers.sum()), -float(np.mean(distances[inliers] ** 2)))
        if best is None or rank > best[0]:
            best = (rank, inliers)
    if best is None or best[0][0] < max(min_points, math.ceil(fraction*len(optical))):
        raise ValueError("The selected depth patch does not contain a reliable plane")
    samples = optical[best[1]]
    center = samples.mean(axis=0)
    _, singular, vh = np.linalg.svd(samples-center, full_matrices=False)
    if singular[1] < 1e-5 or singular[1] < .02*singular[0]:
        raise ValueError("Depth patch is line-like; its surface normal is ambiguous")
    normal = vh[-1]
    residuals = (samples-center) @ normal
    if np.sqrt(np.mean(residuals**2)) > tolerance or abs(np.dot(selected-center, normal)) > tolerance:
        raise ValueError("Plane refinement does not support the selected depth sample")
    denominator = float(np.dot(normal, ray))
    if abs(denominator) < .05:
        raise ValueError("The selected plane is too oblique for a stable depth intersection")
    fitted_z = float(np.dot(normal, center) / denominator)
    if fitted_z <= 0 or abs(fitted_z-z) > jump:
        raise ValueError("Fitted plane is inconsistent with the selected measured depth")
    point = matrix[:3, 3] + matrix[:3, :3] @ (ray*fitted_z)
    inward = matrix[:3, :3] @ normal
    if np.dot(inward, point-matrix[:3, 3]) < 0:
        inward = -inward
    return {
        "point_world_m": point.tolist(), "inward_normal_world": inward.tolist(),
        "pixel_xy": pixel.tolist(), "depth_image_plane_m": z,
        "fitted_depth_image_plane_m": fitted_z,
        "patch": {"radius_pixels": patch_radius, "valid_points": len(optical),
                  "inlier_points": len(samples), "inlier_fraction": len(samples)/len(optical),
                  "plane_rms_m": float(np.sqrt(np.mean(residuals**2))),
                  "plane_tolerance_m": tolerance},
        "source": "measured_optical_depth_local_plane; no task geometry lookup",
    }


def press_rotation(inward_normal):
    """Native palm X follows the press direction; palm Z stays near world +Z."""
    x = _vector(inward_normal, "inward_normal")
    length = np.linalg.norm(x)
    if length < 1e-8:
        raise ValueError("inward_normal cannot be zero")
    x /= length
    reference = np.array([0., 0., 1.])
    if abs(np.dot(reference, x)) > .98:
        reference = np.array([0., 1., 0.])
    z = reference-np.dot(reference, x)*x
    z /= np.linalg.norm(z)
    y = np.cross(z, x)
    return np.column_stack((x, y, z))


class CyclePressTrajectory:
    """Plan a single native-fingertip press from sensor-selected geometry.

    The host supplies measured named joints and subsequently applies step()'s
    targets through PhysX. This class does not own a simulator/articulation or
    read observations, contacts, personas, passive fixture state, or scores.
    """

    def __init__(self, stage, joint_positions, surface_point_m, inward_normal, *,
                 press_depth_m=.018, approach_distance_m=.025, retract_distance_m=.04,
                 max_joint_speed_rad_s=1.2, approach_duration_s=1.5, press_duration_s=.45,
                 hold_s=.15, retract_duration_s=.5, settle_s=.6,
                 robot_prim="/World/Robot", robot_root_pose=None,
                 position_tolerance_m=.002, orientation_tolerance_rad=.15):
        from tasks.stamp_press_operation._support.kinematics import USDJointKinematics
        from tasks.stamp_press_operation._support.motion import JointSegment, JointTrajectory, arm_joint_names

        point = _vector(surface_point_m, "surface_point_m")
        rotation = press_rotation(inward_normal)
        normal = rotation[:, 0]
        press = _positive(press_depth_m, "press_depth_m", maximum=.075)
        approach = _positive(approach_distance_m, "approach_distance_m")
        retract = _positive(retract_distance_m, "retract_distance_m")
        speed = _positive(max_joint_speed_rad_s, "max_joint_speed_rad_s")
        pos_tol = _positive(position_tolerance_m, "position_tolerance_m")
        ori_tol = _positive(orientation_tolerance_rad, "orientation_tolerance_rad")
        durations = {name: _positive(value, name) for name, value in (
            ("approach", approach_duration_s), ("press", press_duration_s), ("hold", hold_s),
            ("retract", retract_duration_s), ("settle", settle_s),
        )}
        if not isinstance(joint_positions, dict) or not joint_positions:
            raise ValueError("joint_positions must be a measured named mapping")
        if any(not isinstance(name, str) or isinstance(value, bool) or not isinstance(value, Real)
               or not math.isfinite(value) for name, value in joint_positions.items()):
            raise ValueError("Measured joint positions must be named finite numbers")
        measured = {name: float(value) for name, value in joint_positions.items()}
        names = arm_joint_names("right")
        if not set(names).issubset(measured):
            raise ValueError("Measured joint positions are missing a right-arm joint")
        kinematics = USDJointKinematics(stage, robot_path=robot_prim, root_pose=robot_root_pose)
        link = robot_prim + "/right_hand/right_hand_palm_link"
        tcp = (.175, 0., 0.)
        bounds = {"right_shoulder_roll_joint": (-2.2, -.20), "right_wrist_yaw_joint": (-1.50, 1.50)}
        work = measured.copy()
        segments, reports = [], []
        targets = {}
        for name, offset in (("approach", -approach), ("press", press), ("retract", -retract)):
            target_point = point+normal*offset
            target, report = kinematics.solve(
                link, target_point, work, names, local_point=tcp, target_rotation=rotation,
                position_tolerance=pos_tol, joint_bounds=bounds,
            )
            if report["orientation_error_rad"] is None or report["orientation_error_rad"] > ori_tol:
                raise ValueError(f"Press IK orientation does not meet tolerance: {report}")
            actual = kinematics.fk({**work, **target}, link, local_point=tcp)
            reports.append({"phase": name, "requested_tcp_world_m": target_point.tolist(),
                            "ik_tcp_world_m": actual.tolist(),
                            "solved_joint_targets_rad": dict(target), **report})
            targets[name] = target
            work.update(target)
        for name in ("approach", "press", "hold", "retract", "settle"):
            key = {"hold": "press", "settle": "retract"}.get(name, name)
            segments.append(JointSegment(name, targets[key], durations[name]))
        self.trajectory = JointTrajectory(measured, segments, max_joint_speed_rad_s=speed)
        replay_segments = []
        start = measured.copy()
        for index, segment in enumerate(segments):
            largest_delta = max((abs(value-start.get(name, 0.)) for name, value in segment.target.items()), default=0.)
            replay_segments.append({
                "index": index, "phase": segment.name, "joint_targets_rad": dict(segment.target),
                "requested_duration_s": segment.duration_s,
                "duration_s": max(segment.duration_s, 1.875*largest_delta/speed),
                "dwell_s": segment.dwell_s, "holds_previous_target": largest_delta == 0.,
            })
            start.update(segment.target)
        self.metadata = {
            "skill": "depth_selected_native_fingertip_press", "robot_link": link,
            "tcp_local_m": list(tcp), "surface_point_world_m": point.tolist(),
            "inward_normal_world": normal.tolist(), "palm_rotation_world": rotation.tolist(),
            "approach_distance_m": approach, "press_depth_m": press,
            "retract_distance_m": retract, "minimum_phase_durations_s": durations,
            "max_joint_speed_rad_s": speed, "ik_joint_bounds_rad": {k: list(v) for k, v in bounds.items()},
            "ik_waypoints": reports,
            "initial_measured_joint_positions_rad": measured.copy(),
            "trajectory_segments": replay_segments,
            "replay_protocol": {
                "implementation": "tasks.stamp_press_operation._support.motion.JointTrajectory",
                "interpolation": "quintic_10t3_minus15t4_plus6t5",
                "sample_order": "increment_elapsed_then_sample",
                "duration_s_semantics": "Continuous duration after joint-speed limiting; actual ticks are in executed_segments",
                "segment_transition": "elapsed >= duration_s + dwell_s; next segment starts on the next call",
                "carry_segment_overshoot": False,
                "unspecified_joint_behavior": "Keep the previous command, initialized from measured joints",
                "hold_behavior": "Hold and settle are zero-displacement segments at the previous target",
                "done": "next_call_after_final_segment",
            },
            "executed_segments": [], "step_dt_s": None, "constant_step_dt": True,
            "control_calls": 0,
            "actuation": "Named robot joint drive targets only; no object/passive-joint/root-pose writes",
            "calibration": "Native open-finger TCP; position/normal supplied by RGB-D; no learned grasp or force controller",
            "collision_scope": "IK waypoint reachability only; physical contact and path clearance require runtime measurements",
        }

    def step(self, dt):
        index = self.trajectory.index
        action = self.trajectory.step(dt)
        # Record the existing scheduler's execution without changing commands,
        # phase transitions, timestep rounding or completion behavior.
        elapsed = float(dt)
        if self.metadata["step_dt_s"] is None:
            self.metadata["step_dt_s"] = elapsed
        self.metadata["constant_step_dt"] &= self.metadata["step_dt_s"] == elapsed
        self.metadata["control_calls"] += 1
        if index < len(self.metadata["trajectory_segments"]):
            if len(self.metadata["executed_segments"]) == index:
                self.metadata["executed_segments"].append({
                    "index": index, "phase": action["phase"], "steps": 0,
                    "elapsed_s": 0., "completed": False,
                })
            record = self.metadata["executed_segments"][index]
            record["steps"] += 1
            record["elapsed_s"] += elapsed
            record["completed"] = self.trajectory.index > index
        return action


class PressCycleController(CyclePressTrajectory):
    """Depth-selected press with measured travel feedback for model-selected dwell."""
    def __init__(self, stage, joint_positions, point, normal, action):
        self.band=(action['depth_min_m'],action['depth_max_m'])
        self.required=action['dwell_seconds'];self.band_time=0.
        super().__init__(stage,joint_positions,point,normal,
            press_depth_m=action['target_depth_m']-.0005,hold_s=5.,
            press_duration_s=.45,retract_duration_s=.4)
        self.metadata.update(skill='model_parameterized_press_cycle',feedback_band_m=list(self.band),
            requested_dwell_s=self.required,withdrawal_trigger=None,
            calibration='0.5 mm native fingertip contact offset; no persona or evaluator access')
    def step(self,dt,measured_stroke):
        self.band_time=self.band_time+dt if self.band[0]<=measured_stroke<=self.band[1] else 0.
        tr=self.trajectory
        if tr.index==2 and self.band_time>=self.required:
            tr.completed.append('hold');tr.start=tr.last.copy();tr.elapsed=0.;tr.index=3
            self.metadata['withdrawal_trigger']={'measured_stroke_m':measured_stroke,'continuous_band_time_s':self.band_time}
            if len(self.metadata['executed_segments'])==2:
                self.metadata['executed_segments'].append({'index':2,'phase':'hold','steps':0,'elapsed_s':0.,'completed':True})
            else:self.metadata['executed_segments'][2]['completed']=True
        if tr.index>=3 and self.metadata['withdrawal_trigger'] is None:
            raise RuntimeError('Requested measured press dwell not reached')
        return super().step(dt)
