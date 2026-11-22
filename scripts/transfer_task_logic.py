"""Trajectory and contact evaluation for PDF tasks 66–69; no simulator imports.

Pose-only final layouts cannot establish a preferred route, orientation, support
strategy, or grasp. Contact records are measurements from the harness, never
policy declarations. See each package README for the trust boundary and schema.
"""
import copy
import math
from scripts.task_kit import TaskLogic as PoseLogic, rotation


def number(value):
    if isinstance(value, bool):
        raise ValueError("Boolean is not a measurement")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("Non-finite measurement")
    return value


def vector(value, count):
    if not isinstance(value, (list, tuple)) or len(value) != count:
        raise ValueError("Invalid vector")
    return [number(x) for x in value]


def quaternion(value):
    value = vector(value, 4)
    norm = math.sqrt(sum(x*x for x in value))
    if not .9 <= norm <= 1.1:
        raise ValueError("Quaternion must be normalized")
    return [x/norm for x in value]


def angle(a, b):
    return 2*math.acos(min(1., abs(sum(x*y for x, y in zip(a, b)))))


def local_point(world, position, matrix):
    return [sum(matrix[j][i]*(world[j]-position[j]) for j in range(3)) for i in range(3)]


def segment_box(a, b, lo, hi, axes=(0, 1)):
    """Closed segment/AABB slab intersection, including between-sample collisions."""
    begin, end = 0., 1.
    for i in axes:
        delta = b[i]-a[i]
        if abs(delta) < 1e-12:
            if a[i] < lo[i] or a[i] > hi[i]:
                return None
        else:
            u, v = (lo[i]-a[i])/delta, (hi[i]-a[i])/delta
            begin, end = max(begin, min(u, v)), min(end, max(u, v))
            if begin > end:
                return None
    return begin, end


def collider_contains(point, collider, tolerance=.008):
    """A contact must lie on the named authored collider's surface."""
    center = collider["center"]
    yaw = math.radians(collider.get("yaw_deg", 0.))
    x, y, z = (point[i]-center[i] for i in range(3))
    p = [x*math.cos(yaw)+y*math.sin(yaw), -x*math.sin(yaw)+y*math.cos(yaw), z]
    if collider["shape"] == "cylinder":
        radial, half = math.hypot(p[0], p[1]), collider["height"]/2
        return (radial <= collider["radius"]+tolerance and abs(p[2]) <= half+tolerance
                and min(abs(radial-collider["radius"]), abs(abs(p[2])-half)) <= tolerance)
    half = [v/2 for v in collider["size"]]
    return (all(abs(p[i]) <= half[i]+tolerance for i in range(3))
            and min(abs(abs(p[i])-half[i]) for i in range(3)) <= tolerance)


class TransferLogic(PoseLogic):
    """The same start and finish are required for every persona of a task."""

    def reference_state(self, persona):
        self.check_persona(persona)
        return super().reference_state(persona)

    def check_persona(self, persona):
        if persona not in self.personas:
            raise ValueError("Unknown persona: "+str(persona))

    def make_observation(self, state, persona):
        result = super().make_observation(state, persona)
        result["trajectory_required"] = True
        result["observation_source"] = "simulator_ground_truth; contact reports when available"
        return result

    def contact(self, raw, position, matrix):
        if not isinstance(raw, dict) or raw.get("source") not in (
                "physx_contact_report", "trusted_external_contact", "synthetic_fixture"):
            raise ValueError("Contact requires an explicit measurement source")
        required = {"source", "object_collider", "other_collider", "point_world", "normal_world", "normal_force_n"}
        if set(raw) != required:
            raise ValueError("Contact fields must match the documented schema")
        obj = raw["object_collider"]
        other = raw["other_collider"]
        if obj not in self.config["contact_colliders"] or not isinstance(other, str) or not other.startswith("/World/"):
            raise ValueError("Unknown collider")
        point = vector(raw["point_world"], 3)
        normal = vector(raw["normal_world"], 3)
        norm = math.sqrt(sum(v*v for v in normal))
        if not .9 <= norm <= 1.1:
            raise ValueError("Contact normal must be normalized")
        force = number(raw["normal_force_n"])
        if not 0 <= force <= 1000:
            raise ValueError("Invalid contact force")
        local = local_point(point, position, matrix)
        if not collider_contains(local, self.config["contact_colliders"][obj]):
            raise ValueError("Contact point does not belong to its named object collider")
        return {**raw, "normal_world": [v/norm for v in normal], "point_world": point,
                "normal_force_n": force, "local_point": local,
                "region": self.config["contact_colliders"][obj]["region"]}

    def sample(self, raw):
        if not isinstance(raw, dict):
            raise ValueError("Invalid trajectory sample")
        p, q = vector(raw["position"], 3), quaternion(raw["orientation_wxyz"])
        t = number(raw["time_s"])
        if t < 0:
            raise ValueError("Negative timestamp")
        matrix = rotation(q)
        contacts = raw.get("contacts", [])
        if not isinstance(contacts, list):
            raise ValueError("Contacts must be a list")
        return {"position": p, "orientation_wxyz": q, "time_s": t, "matrix": matrix,
                "contacts": [self.contact(c, p, matrix) for c in contacts]}

    def supported(self, sample):
        return any(c["other_collider"] == "/World/Worktable/Top"
                   and c["normal_force_n"] >= .05 and abs(c["normal_world"][2]) >= .7
                   and abs(c["point_world"][2]-self.config["transfer"]["surface_z"]) <= .008
                   for c in sample["contacts"])

    def grasped(self, sample, selected):
        candidates = []
        for contact in sample["contacts"]:
            finger = self.config["gripper_colliders"].get(contact["other_collider"])
            if finger and contact["normal_force_n"] >= .05:
                if contact["region"] != selected:
                    return False
                candidates.append((contact, finger["hand"], finger["finger"]))
        for i, (a, hand_a, finger_a) in enumerate(candidates):
            for b, hand_b, finger_b in candidates[i+1:]:
                opposed = sum(x*y for x, y in zip(a["normal_world"], b["normal_world"])) < -.5
                distinct_points = math.dist(a["point_world"], b["point_world"]) >= .012
                if hand_a == hand_b and finger_a != finger_b and opposed and distinct_points:
                    return True
        return False

    def evaluate(self, state, persona, require_contacts=True):
        self.check_persona(persona)
        checks, metrics = {}, {"progress": 0.}
        try:
            cfg, limits = self.config, self.config["transfer"]
            name = next(iter(cfg["objects"]))
            final = state[name]
            final_p, final_q = vector(final["position"], 3), quaternion(final["orientation_wxyz"])
            start = self.initial_state()[name]
            goal = self.reference_state(persona)[name]
            goal_error = math.dist(final_p, goal["position"])
            metrics["goal_error_m"] = goal_error
            distance = math.dist(start["position"], goal["position"])
            metrics["progress"] = max(0., min(1., 1-goal_error/distance))
            checks["final_pose"] = goal_error <= limits["goal_tolerance_m"] and angle(final_q, goal["orientation_wxyz"]) <= .15
            raw = state.get("_trajectory", [])
            if not isinstance(raw, list) or len(raw) < 10:
                raise ValueError("At least ten timestamped trajectory samples are required")
            trace = [self.sample(sample) for sample in raw]
            pairs = list(zip(trace, trace[1:]))
            for a, b in pairs:
                dt = b["time_s"]-a["time_s"]
                if not 0 < dt <= limits["max_sample_gap_s"]+1e-9:
                    raise ValueError("Trajectory timestamps must increase without gaps")
                if math.dist(a["position"], b["position"])/dt > limits["max_speed_m_s"]+1e-9:
                    raise ValueError("Discontinuous or implausibly fast translation")
                if angle(a["orientation_wxyz"], b["orientation_wxyz"])/dt > limits["max_angular_speed_rad_s"]+1e-7:
                    raise ValueError("Discontinuous or implausibly fast rotation")
            checks["valid_trajectory"] = True
            checks["starts_at_shared_initial_pose"] = (math.dist(trace[0]["position"], start["position"]) <= .02
                and angle(trace[0]["orientation_wxyz"], start["orientation_wxyz"]) <= .1)
            checks["trace_matches_final_state"] = (math.dist(trace[-1]["position"], final_p) <= .003
                and angle(trace[-1]["orientation_wxyz"], final_q) <= .03)
            checks["sufficient_duration"] = trace[-1]["time_s"]-trace[0]["time_s"] >= .5
            end = trace[-1]["time_s"]
            settled = [(a, b) for a, b in pairs if b["time_s"] > end-.2+1e-9]
            checks["settled_at_goal"] = bool(settled) and all(
                math.dist(a["position"], b["position"])/(b["time_s"]-a["time_s"]) <= .02
                and angle(a["orientation_wxyz"], b["orientation_wxyz"])/(b["time_s"]-a["time_s"]) <= .1
                for a, b in settled)
            size = cfg["objects"][name]["size"]
            offset = cfg["objects"][name].get("bounds_offset", [0, 0, 0])
            bottom = []
            inside, upright = True, True
            for sample in trace:
                p, r = sample["position"], sample["matrix"]
                half = [sum(abs(r[i][j])*size[j]/2 for j in range(3)) for i in range(3)]
                center = [p[i]+sum(r[i][j]*offset[j] for j in range(3)) for i in range(3)]
                height = center[2]-half[2]-limits["surface_z"]
                bottom.append(height)
                upright &= r[2][2] >= .95
                inside &= all(limits["table_min_xy"][i] <= center[i]-half[i]
                              and center[i]+half[i] <= limits["table_max_xy"][i] for i in range(2))
            checks["upright_throughout"] = upright
            checks["within_table_and_lift_bounds"] = inside and min(bottom) >= -.008 and max(bottom) <= limits["max_lift_m"]
            moving = [(i, a, b, math.dist(a["position"][:2], b["position"][:2]))
                      for i, (a, b) in enumerate(pairs)
                      if math.dist(a["position"][:2], b["position"][:2]) > 1e-5]
            path = sum(d for _, _, _, d in moving)
            checks["meaningful_transport"] = distance*.9 <= path <= distance*4
            metrics["horizontal_path_m"] = path
            metrics["maximum_lift_m"] = max(bottom)
            kind, prefs = cfg["task_type"], self.personas[persona]["preferences"]
            if kind == "tabletop_transfer":
                obstacle = cfg["obstacle"]
                radius = math.hypot(size[0], size[1])/2
                lo = [obstacle["center"][i]-obstacle["size"][i]/2-radius-.005 for i in range(2)]
                hi = [obstacle["center"][i]+obstacle["size"][i]/2+radius+.005 for i in range(2)]
                checks["obstacle_clearance"] = all(segment_box(a["position"], b["position"], lo, hi) is None for a, b in pairs)
                crossings = []
                for a, b in pairs:
                    crossing = segment_box(a["position"], b["position"], lo, hi, axes=(1,))
                    if crossing is not None:
                        crossings.extend(a["position"][0]+u*(b["position"][0]-a["position"][0]) for u in crossing)
                checks["preferred_side"] = bool(crossings) and (max(crossings) < lo[0] if prefs["route"] == "left" else min(crossings) > hi[0])
            elif kind == "transport_orientation":
                def faces(sample):
                    r = sample["matrix"]
                    normal = [-r[i][1] for i in range(3)]
                    direction = [cfg["user_position"][i]-sample["position"][i] for i in range(3)]
                    direction[2] = 0.
                    norm = math.hypot(direction[0], direction[1])
                    cosine = sum(normal[i]*direction[i]/norm for i in range(3))
                    return cosine >= .85 if prefs["label"] == "toward_user" else cosine <= -.85
                # Turning, lifting or lowering the container in place where it starts or ends is not
                # transport: only motion farther than the goal tolerance from both ends is scored.
                ends = (trace[0]["position"][:2], trace[-1]["position"][:2])

                def away(sample):
                    return min(math.dist(sample["position"][:2], end) for end in ends) > limits["goal_tolerance_m"]
                transport = [(i, a, b, d) for i, a, b, d in moving if away(a) and away(b)]
                good = [(a, b, d) for _, a, b, d in transport if faces(a) and faces(b)]
                duration = sum(b["time_s"]-a["time_s"] for _, a, b, _ in transport)
                transport_path = sum(d for *_, d in transport)
                fraction = sum(d for _, _, d in good)/max(transport_path, 1e-12)
                metrics["transport_path_m"] = transport_path
                time_fraction = sum(b["time_s"]-a["time_s"] for a, b, _ in good)/max(duration, 1e-12)
                metrics.update({"preferred_orientation_distance_fraction": fraction, "preferred_orientation_moving_time_fraction": time_fraction})
                checks["preferred_transport_orientation"] = fraction >= .85 and time_fraction >= .85
            elif kind in ("lifted_transfer", "cup_grasp"):
                carried = []
                sliding = []
                for i, a, b, d in moving:
                    airborne = min(bottom[i], bottom[i+1]) >= .03 and not self.supported(a) and not self.supported(b)
                    carried.append((d, airborne))
                    sliding.append((d, max(abs(bottom[i]), abs(bottom[i+1])) <= .008 and self.supported(a) and self.supported(b)))
                air_fraction = sum(d for d, valid in carried if valid)/max(path, 1e-12)
                support_fraction = sum(d for d, valid in sliding if valid)/max(path, 1e-12)
                metrics.update({"airborne_distance_fraction": air_fraction, "supported_distance_fraction": support_fraction})
                if kind == "lifted_transfer":
                    if prefs["strategy"] == "carry":
                        checks["preferred_support_strategy"] = air_fraction >= .9 and max(bottom) >= .05
                        held_fraction = sum(d for _, a, b, d in moving if self.grasped(a, "body") and self.grasped(b, "body"))/max(path, 1e-12)
                        metrics["robot_supported_distance_fraction"] = held_fraction
                        checks["robot_support_while_carrying"] = held_fraction >= .9
                    else:
                        checks["preferred_support_strategy"] = support_fraction >= .9 and max(bottom) <= .012
                else:
                    selected = prefs["grasp_region"]
                    fraction = sum(d for _, a, b, d in moving if self.grasped(a, selected) and self.grasped(b, selected))/max(path, 1e-12)
                    metrics["preferred_grasp_distance_fraction"] = fraction
                    checks["carried_above_table"] = air_fraction >= .9
                    checks["preferred_grasp_contacts"] = fraction >= .9
            else:
                raise ValueError("Unsupported transfer task")
            sources = sorted({c["source"] for sample in trace for c in sample["contacts"]})
            metrics["contact_sources"] = sources
            metrics["evidence_kind"] = "synthetic_fixture" if "synthetic_fixture" in sources or state.get("_synthetic_fixture") else "recorded_trajectory"
        except (KeyError, TypeError, ValueError, IndexError, OverflowError, ZeroDivisionError) as exc:
            checks["valid_trajectory"] = False
            metrics["invalid_reason"] = str(exc)
        return {"success": bool(checks) and all(checks.values()), "checks": checks, "metrics": metrics,
                "persona": persona, "task_id": self.config["task_id"]}

    def reference_trajectory(self, persona):
        """Explicit synthetic acceptance fixture; never an executed robot demonstration."""
        self.check_persona(persona)
        return copy.deepcopy(self.read_config("trajectory_fixtures.json")[persona])

    def plan(self, persona):
        self.check_persona(persona)
        return {"instruction": self.config["instruction"], "persona": self.personas[persona],
                "note": "Trajectory task: reference poses only visualize the common endpoint; provide a physical manipulation policy."}
