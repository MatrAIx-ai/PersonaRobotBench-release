"""Final-state plus recorded-trajectory evaluation for tasks 88-92; no simulator imports.

In tasks 88-91 every user wants the same final arrangement, and in task 92 the other
roommates' things must stay untouched. The final state is scored by the task kit; each
user's process rule (``config/process_criteria.json``) is scored on a recorded trajectory,
``state["_trajectory"]``: timestamped samples of every object pose, every fixture joint
value, the robot base (pelvis) pose and both palm poses, captured by the Isaac Sim harness
(``scripts/process_task_isaac.py``). Which object a hand holds is inferred from geometry
(off every support surface and within reach of that palm), never from a policy's claims.

Rules
  order          ``groups``: each group's objects all come to rest before the next group's
  carrying       ``objects``, ``per_trip`` (1 or 2), ``midline_x``, ``toward`` (+1/-1): trips
                 are the base crossing the midline toward the destination while holding one of
                 the objects; 2 = every trip carries two, one per hand; 1 = never two at once
  base_zone      ``user_xy``, ``facing_xy`` and ``in_view_when_near`` (``near_m``,
                 ``half_angle_deg``, optional ``place_from: ahead_of_shoulder_line`` with
                 ``object``) or ``behind_shoulder_line`` (``margin_m``)
  fixture_speed  ``fixture``, ``closed_value``, ``window_deg`` and ``max_radps`` or
                 ``min_radps``: peak speed over the last ``window_deg`` before closing
  untouched      ``objects``, ``max_move_m``, ``max_turn_deg`` relative to the first sample
"""
import copy
import math

from scripts.task_kit import TaskLogic, rotation

DEFAULT_LIMITS = {"record_hz": 30.0, "max_sample_gap_s": 0.25, "min_duration_s": 1.0,
                  "max_object_speed_mps": 4.0, "max_base_speed_mps": 2.0, "max_fixture_speed": 8.0,
                  "start_tolerance_m": 0.02, "start_tolerance_rad": 0.1, "final_tolerance_m": 0.003,
                  "hold_radius_m": 0.16, "lift_clearance_m": 0.015, "rest_tolerance_m": 0.012,
                  "placed_tolerance_m": 0.01, "moved_threshold_m": 0.02}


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
    return [number(v) for v in value]


def quaternion(value):
    value = vector(value, 4)
    norm = math.sqrt(sum(v*v for v in value))
    if not .9 <= norm <= 1.1:
        raise ValueError("Quaternion must be normalized")
    return [v/norm for v in value]


def angle(a, b):
    return 2*math.acos(min(1.0, abs(sum(x*y for x, y in zip(a, b)))))


def pose(raw):
    if not isinstance(raw, dict):
        raise ValueError("Invalid pose")
    return {"position": vector(raw["position"], 3), "orientation_wxyz": quaternion(raw["orientation_wxyz"])}


class ProcessTaskLogic(TaskLogic):
    """Task-kit final-state checks plus the current user's process rules on a recorded trajectory."""

    def __init__(self, root):
        super().__init__(root)
        self.process = self.read_config("process_criteria.json")
        self.limits = {**DEFAULT_LIMITS, **self.config.get("trajectory", {})}

    def make_observation(self, state, persona):
        result = super().make_observation(state, persona)
        result["trajectory_required"] = True
        return result

    # --- trajectory parsing ---------------------------------------------------------
    def sample(self, raw):
        if not isinstance(raw, dict):
            raise ValueError("Invalid trajectory sample")
        t = number(raw["time_s"])
        if t < 0:
            raise ValueError("Negative timestamp")
        objects = {name: pose(raw["objects"][name]) for name in self.config["objects"]}
        fixtures = {name: number(raw["fixtures"][name]) for name in self.config.get("fixtures", {})}
        palms = {side: pose(raw["palms"][side]) for side in ("left", "right")}
        return {"time_s": t, "objects": objects, "fixtures": fixtures, "base": pose(raw["base"]), "palms": palms}

    def trace(self, state):
        raw = state.get("_trajectory")
        if not isinstance(raw, list) or len(raw) < 10:
            raise ValueError("At least ten timestamped trajectory samples are required")
        trace = [self.sample(s) for s in raw]
        lim = self.limits
        for a, b in zip(trace, trace[1:]):
            dt = b["time_s"]-a["time_s"]
            if not 0 < dt <= lim["max_sample_gap_s"]+1e-9:
                raise ValueError("Trajectory timestamps must increase without gaps")
            for name in self.config["objects"]:
                if math.dist(a["objects"][name]["position"], b["objects"][name]["position"])/dt > lim["max_object_speed_mps"]:
                    raise ValueError("Discontinuous or implausibly fast object motion: "+name)
            if math.dist(a["base"]["position"][:2], b["base"]["position"][:2])/dt > lim["max_base_speed_mps"]:
                raise ValueError("Discontinuous or implausibly fast base motion")
            for name in self.config.get("fixtures", {}):
                if abs(b["fixtures"][name]-a["fixtures"][name])/dt > lim["max_fixture_speed"]:
                    raise ValueError("Discontinuous or implausibly fast fixture motion: "+name)
        if trace[-1]["time_s"]-trace[0]["time_s"] < lim["min_duration_s"]:
            raise ValueError("Trajectory is too short")
        return trace

    # --- measurements -------------------------------------------------------------------
    def bottom(self, name, p):
        cfg = self.config["objects"][name]
        r = rotation(p["orientation_wxyz"])
        offset = cfg.get("bounds_offset", [0, 0, 0])
        center = p["position"][2]+sum(r[2][j]*offset[j] for j in range(3))
        return center-sum(abs(r[2][j])*cfg["size"][j]/2 for j in range(3))

    def lifted(self, name, p):
        """Off every support surface below it (counter, table, tray, shelf...)."""
        z = self.bottom(name, p)
        below = [s for s in self.config.get("trajectory_support_z", []) if s <= z+self.limits["rest_tolerance_m"]]
        return not below or z-max(below) > self.limits["lift_clearance_m"]

    def held(self, sample, names):
        """{hand: object} for lifted objects within reach of a palm (each object to its nearest palm)."""
        out = {}
        for name in names:
            p = sample["objects"][name]
            if not self.lifted(name, p):
                continue
            distances = {side: math.dist(p["position"], sample["palms"][side]["position"]) for side in ("left", "right")}
            side = min(distances, key=distances.get)
            if distances[side] <= self.limits["hold_radius_m"]:
                out.setdefault(side, []).append(name)
        return out

    def placed_times(self, trace):
        """Per moved object: the time after which it stays within `placed_tolerance_m` of its final position."""
        out = {}
        for name in self.config["objects"]:
            final = trace[-1]["objects"][name]["position"]
            start = trace[0]["objects"][name]["position"]
            if max(math.dist(s["objects"][name]["position"], start) for s in trace) <= self.limits["moved_threshold_m"]:
                continue
            index = 0
            for i, s in enumerate(trace):
                if math.dist(s["objects"][name]["position"], final) > self.limits["placed_tolerance_m"]:
                    index = i+1
            out[name] = trace[min(index, len(trace)-1)]["time_s"]
        return out

    # --- rules ----------------------------------------------------------------------------
    def rule(self, item, trace):
        kind = item["rule"]
        if kind == "order":
            placed = self.placed_times(trace)
            groups = item["groups"]
            complete = all(n in placed for g in groups for n in g)
            ok = complete and all(max(placed[a] for a in groups[k]) < min(placed[b] for b in groups[k+1])
                                  for k in range(len(groups)-1))
            return ok, {"placed_time_s": placed}
        if kind == "carrying":
            names, toward, midline = item["objects"], item.get("toward", 1), item["midline_x"]
            trips, most, two_hands = [], 0, True
            for a, b in zip(trace, trace[1:]):
                held = self.held(b, names)
                count = sum(len(v) for v in held.values())
                most = max(most, count)
                xa, xb = (a["base"]["position"][0]-midline)*toward, (b["base"]["position"][0]-midline)*toward
                if xa < 0 <= xb and count:
                    trips.append({"time_s": b["time_s"], "carried": sorted(n for v in held.values() for n in v)})
                    two_hands &= len(held) == 2 or item["per_trip"] == 1
            if item["per_trip"] == 1:
                ok = bool(trips) and most <= 1
            else:
                ok = bool(trips) and two_hands and all(len(t["carried"]) == item["per_trip"] for t in trips)
            return ok, {"trips": trips, "max_held_at_once": most}
        if kind == "base_zone":
            user, facing = item["user_xy"], item["facing_xy"]
            norm = math.hypot(*facing)
            facing = [facing[0]/norm, facing[1]/norm]
            rel = [[s["base"]["position"][0]-user[0], s["base"]["position"][1]-user[1]] for s in trace]
            ahead = [r[0]*facing[0]+r[1]*facing[1] for r in rel]
            if item["mode"] == "behind_shoulder_line":
                worst = max(ahead)
                return worst <= -item.get("margin_m", 0.0), {"furthest_ahead_m": worst}
            worst = 0.0
            for r, a in zip(rel, ahead):
                d = math.hypot(*r)
                if d < item["near_m"]:
                    worst = max(worst, math.degrees(math.acos(max(-1.0, min(1.0, a/max(d, 1e-9))))))
            ok = worst <= item["half_angle_deg"]
            detail = {"widest_angle_when_near_deg": worst, "came_within_m": min(math.hypot(*r) for r in rel)}
            if item.get("place_from") == "ahead_of_shoulder_line":
                placed = self.placed_times(trace).get(item["object"])
                index = next((i for i, s in enumerate(trace) if placed is not None and s["time_s"] >= placed), None)
                detail["placed_ahead_of_shoulder_line"] = index is not None and ahead[index] > 0
                ok = ok and detail["placed_ahead_of_shoulder_line"]
            return ok, detail
        if kind == "fixture_speed":
            name, window = item["fixture"], math.radians(item["window_deg"])
            values = [s["fixtures"][name] for s in trace]
            gap = [abs(v-item["closed_value"]) for v in values]
            peak = 0.0
            for i in range(len(values)-1):
                step = abs(values[i+1]-values[i])
                if step > 1e-6 and min(gap[i], gap[i+1]) <= window:
                    peak = max(peak, step/(trace[i+1]["time_s"]-trace[i]["time_s"]))
            closed = gap[-1] <= math.radians(item.get("closed_tolerance_deg", 3.0))
            ok = closed and (peak <= item["max_radps"] if "max_radps" in item else peak >= item["min_radps"])
            return ok, {"peak_radps": peak, "closed": closed}
        if kind == "untouched":
            moved = {}
            for name in item["objects"]:
                p0 = trace[0]["objects"][name]
                shift = max(math.dist(s["objects"][name]["position"], p0["position"]) for s in trace)
                turn = math.degrees(max(angle(s["objects"][name]["orientation_wxyz"], p0["orientation_wxyz"]) for s in trace))
                if shift > item.get("max_move_m", 0.02) or turn > item.get("max_turn_deg", 10.0):
                    moved[name] = {"moved_m": shift, "turned_deg": turn}
            return not moved, {"moved": moved}
        raise ValueError("Unknown process rule "+kind)

    # --- evaluation -------------------------------------------------------------------------
    def evaluate(self, state, persona, require_contacts=True):
        final = {k: v for k, v in state.items() if not k.startswith("_")}
        result = super().evaluate(final, persona, require_contacts)
        if "error" in result:
            return result
        checks, metrics = result["checks"], result["metrics"]
        try:
            trace = self.trace(state)
            initial, lim = self.initial_state(), self.limits
            first, last = trace[0], trace[-1]
            checks["recorded_trajectory_valid"] = True
            checks["starts_at_shared_initial_state"] = all(
                math.dist(first["objects"][n]["position"], initial[n]["position"]) <= lim["start_tolerance_m"]
                and angle(first["objects"][n]["orientation_wxyz"], initial[n]["orientation_wxyz"]) <= lim["start_tolerance_rad"]
                for n in self.config["objects"]) and all(
                abs(first["fixtures"][n]-initial[n]["joint_position"]) <= .02 for n in self.config.get("fixtures", {}))
            checks["trajectory_matches_final_state"] = all(
                math.dist(last["objects"][n]["position"], final[n]["position"]) <= lim["final_tolerance_m"]
                for n in self.config["objects"]) and all(
                abs(last["fixtures"][n]-final[n]["joint_position"]) <= .005 for n in self.config.get("fixtures", {}))
            details = {}
            for item in self.process[persona]:
                ok, detail = self.rule(item, trace)
                checks[item["name"]] = bool(ok)
                details[item["name"]] = detail
            metrics["process"] = details
            metrics["evidence_kind"] = "synthetic_fixture" if state.get("_synthetic_fixture") else "recorded_trajectory"
        except (KeyError, TypeError, ValueError, IndexError, OverflowError, ZeroDivisionError) as exc:
            checks["recorded_trajectory_valid"] = False
            metrics["invalid_reason"] = str(exc)
        result["success"] = bool(checks) and all(checks.values())
        return result

    def reference_trajectory(self, persona):
        """Explicit synthetic acceptance fixture; never an executed robot demonstration."""
        if persona not in self.personas:
            raise ValueError("Unknown persona: "+str(persona))
        return copy.deepcopy(self.read_config("trajectory_fixtures.json")[persona])
