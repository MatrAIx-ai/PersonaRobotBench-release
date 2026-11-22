"""Reference drawing motions; scoring remains in the native measured adapter."""
import copy
import math

import numpy as np


def make_expert(config):
    tree_plans = {}

    def expert_plan(persona):
        if persona in tree_plans:
            return copy.deepcopy(tree_plans[persona])
        from persona_robot_bench.control import g1, motion, stations
        from persona_robot_bench.kinematics import matrix_to_quat, pose_matrix, quat_to_matrix

        cfg = config["behavior"]
        tip_len, lift, press, seg_m = 0.10, 0.08, 0.0028, 0.03
        # Lay the barrel flat on the table, outside the paper, before release.
        laydown_xy = (-0.28, -0.30)
        laydown_roll = math.radians(-10.5)
        laydown_z = 0.7725
        laydown_q = [math.cos(laydown_roll / 2.0), 0.0, math.sin(laydown_roll / 2.0), 0.0]
        # Fresh native left-hand grasp inverse(relative) so palm_cmd = pen_pose @ grasp.
        grasp = pose_matrix((0.00581, -0.08009, 0.07237), (0.49303, 0.51167, 0.49529, 0.49981))
        r_vert = quat_to_matrix([math.sqrt(0.5), -math.sqrt(0.5), 0.0, 0.0])
        tcp_local = np.append(g1.TCP_OFFSET["left"], 1.0)

        def densify(points):
            out = [list(points[0])]
            for a, b in zip(points, points[1:]):
                dist = math.dist(a, b)
                steps = max(1, math.ceil(dist / seg_m))
                for k in range(1, steps + 1):
                    t = k / steps
                    out.append([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t])
            return out

        def build_strokes(r_pen):
            tip_dir = r_pen @ np.array([0.0, tip_len, 0.0])
            stroke_z = float(cfg["paper_z"]) - float(tip_dir[2]) - press
            built = []
            for raw in cfg["templates"][persona]:
                pts = densify(raw)
                head, tail = pts[0], pts[-1]
                wps = [[head[0] - tip_dir[0], head[1] - tip_dir[1], stroke_z + lift]]
                wps += [[x - tip_dir[0], y - tip_dir[1], stroke_z] for x, y in pts]
                wps += [[tail[0] - tip_dir[0], tail[1] - tip_dir[1], stroke_z + lift]]
                built.append([[float(v) for v in w] for w in wps])
            return built

        def stream_ok(st, pen_q, strokes):
            tr = motion.ArmTracker(st["q"])
            p_hov = pose_matrix(strokes[0][0], pen_q) @ grasp
            _, info = tr.solve("left", st, (p_hov @ tcp_local)[:3], p_hov[:3, :3])
            if info["position_error_m"] > 0.01:
                return False
            for idx, wps in enumerate(strokes):
                path = [strokes[idx - 1][-1], *wps] if idx else wps
                for a, b in zip(path, path[1:]):
                    dist = float(np.linalg.norm(np.subtract(b, a)))
                    ticks = max(1, int(math.ceil(max(dist / 0.05, 0.05) * 30.0)))
                    for s in range(1, ticks + 1):
                        u = 0.5 - 0.5 * math.cos(math.pi * s / ticks)
                        pos = np.asarray(a) + (np.asarray(b) - np.asarray(a)) * u
                        palm = pose_matrix(pos, pen_q) @ grasp
                        _, info = tr.solve("left", st, (palm @ tcp_local)[:3], palm[:3, :3])
                        if info["position_error_m"] > 0.008 or info.get("rotation_error_rad", 0.0) > 0.05:
                            return False
            for z_lay in (0.86, laydown_z):
                palm = pose_matrix([laydown_xy[0], laydown_xy[1], z_lay], laydown_q) @ grasp
                _, info = tr.solve("left", st, (palm @ tcp_local)[:3], palm[:3, :3])
                if info["position_error_m"] > 0.014 or info.get("rotation_error_rad", 0.0) > 0.11:
                    return False
            return True

        station = pen_q = strokes = None
        for alpha in (0.50, 0.45, 0.40, 0.35):
            ca, sa = math.cos(alpha), math.sin(alpha)
            r_pen = np.array([[1.0, 0.0, 0.0], [0.0, ca, -sa], [0.0, sa, ca]]) @ r_vert
            r_palm = r_pen @ grasp[:3, :3]
            cand_q = [float(v) for v in matrix_to_quat(r_pen)]
            cand_strokes = build_strokes(r_pen)
            far_pen = max((w for wps in cand_strokes for w in wps[1:-1]), key=lambda w: w[1])
            far_tcp = ((pose_matrix(far_pen, cand_q) @ grasp) @ tcp_local)[:3]
            st = stations.plan_station(
                "tree_drawing",
                far_tcp,
                sides=("left",),
                prefer_xy=(0.0, -0.68),
                rotation=r_palm,
                accept=lambda candidate, cq=cand_q, cs=cand_strokes: stream_ok(candidate, cq, cs),
                accept_limit=12,
            )
            if st is not None:
                station, pen_q, strokes = st, cand_q, cand_strokes
                break
        if station is None:
            raise ValueError(f"no reachable drawing station for persona {persona}")

        actions = [
            {"skill": "pick", "object": "pen", "side": "left"},
            {
                "skill": "move_base",
                "x": float(station["x"]),
                "y": float(station["y"]),
                "yaw": float(station["yaw"]),
                "pelvis_z": float(station["pelvis_z"]),
                "pitch": float(station["pitch"]),
            },
            {
                "skill": "move_tool",
                "object": "pen",
                "waypoints": [strokes[0][0]],
                "speed_mps": 0.15,
                "orientation_wxyz": pen_q,
                "hold_s": 0.5,
            },
        ]
        for idx, wps in enumerate(strokes):
            actions.append(
                {
                    "skill": "move_tool",
                    "object": "pen",
                    "waypoints": wps[1:] if idx == 0 else wps,
                    "speed_mps": 0.05,
                    "orientation_wxyz": pen_q,
                    "hold_s": 0.3,
                }
            )
        actions.extend(
            [
                {
                    "skill": "move_tool",
                    "object": "pen",
                    "waypoints": [[laydown_xy[0], laydown_xy[1], 0.86]],
                    "speed_mps": 0.15,
                    "orientation_wxyz": laydown_q,
                    "hold_s": 0.3,
                },
                {
                    "skill": "move_tool",
                    "object": "pen",
                    "waypoints": [[laydown_xy[0], laydown_xy[1], laydown_z]],
                    "speed_mps": 0.06,
                    "orientation_wxyz": laydown_q,
                    "hold_s": 0.5,
                },
                {
                    "skill": "place",
                    "object": "pen",
                    "position": [laydown_xy[0], laydown_xy[1], laydown_z - 0.005],
                    "orientation_wxyz": laydown_q,
                    "keep_level": False,
                    "speed_mps": 0.15,
                    "careful_folds": True,
                    "ik_seed": "commanded",
                },
            ]
        )
        tree_plans[persona] = actions
        return copy.deepcopy(actions)

    return expert_plan
