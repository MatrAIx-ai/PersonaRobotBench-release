"""Geometry and observed-settling checks for the PDF's setup tasks.

An offline reference is checked with ``require_contacts=False``. Runtime callers
must supply measured velocities; neither authored poses nor missing telemetry
count as evidence that an arrangement has settled. Contact forces are not
available in this adapter, so support uses oriented bounds and surface geometry.
"""
import copy
import math

from scripts.task_kit import TaskLogic, dot, rotation, column, quat_multiply, joint_value


def _finite(values, length):
    return isinstance(values, (list, tuple)) and len(values) == length and all(
        isinstance(v, (float, int)) and not isinstance(v, bool) and math.isfinite(v) for v in values)


def stationary(pose):
    """A single measured final velocity sample, not a stability-duration claim."""
    return (_finite(pose.get("linear_velocity_m_s"), 3)
            and _finite(pose.get("angular_velocity_rad_s"), 3)
            and math.sqrt(sum(v*v for v in pose["linear_velocity_m_s"])) <= .015
            and math.sqrt(sum(v*v for v in pose["angular_velocity_rad_s"])) <= .1)


def coupled_fixture_targets(config, measured_positions):
    """Targets in radians for force-driven 1:1 follower hinges, not pose writes."""
    targets = {}
    for name, fixture in config.get("fixtures", {}).items():
        leader = fixture.get("coupled_to_fixture")
        if leader:
            value = measured_positions[leader]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError("Invalid measured coupling angle")
            targets[name] = min(math.radians(fixture["limits"][1]), max(math.radians(fixture["limits"][0]), value))
    return targets


class SetupTaskLogic(TaskLogic):
    def predicate(self, item, state, bb):
        kind = item["check"]
        if kind == "joint":
            value = float(state[item["fixture"]]["joint_position"])
            if self.config["fixtures"][item["fixture"]]["type"] == "revolute":
                value = math.degrees(value)
            lo, hi = item["range"]
            # USD stores orientations as float quaternions, introducing a few
            # millionths of a degree at a joint's authored endpoint.
            return math.isfinite(value) and lo-1e-4 <= value <= hi+1e-4
        if kind == "unchanged":
            cfg = self.config["objects"][item["object"]]
            pose = state[item["object"]]
            q = pose["orientation_wxyz"]
            q0 = cfg.get("initial_orientation_wxyz", [1, 0, 0, 0])
            return (math.dist(pose["position"], cfg["initial_position"]) <= item.get("position_tolerance", .008)
                    and abs(dot(q, q0))/math.sqrt(dot(q, q)*dot(q0, q0)) >= math.cos(math.radians(2)/2))
        if kind == "table_supported":
            bounds = bb[item["object"]]
            width, depth = self.config.get("table_top_size", [.65, .50])
            surface = self.config["table_base_height"] + state[item["fixture"]]["joint_position"]
            return (abs(bounds[0][2]-surface) <= .018
                    and bounds[0][0] >= -width/2 and bounds[1][0] <= width/2
                    and bounds[0][1] >= -depth/2 and bounds[1][1] <= depth/2
                    and dot(column(rotation(state[item["object"]]["orientation_wxyz"]), "z"), [0, 0, 1]) >= .98)
        if kind == "book_layout":
            return self._book_layout(item["strategy"], state, bb)
        return super().predicate(item, state, bb)

    def _book_layout(self, strategy, state, bb):
        cfg = self.config["objects"]
        rows = {key: [] for key in ("low", "eye", "high")}
        for name, obj in cfg.items():
            row = next((key for key in rows if self.predicate(
                {"check": "on_region", "object": name, "region": key}, state, bb)), None)
            if row is None:
                return False
            rows[row].append(name)
            if dot(column(rotation(state[name]["orientation_wxyz"]), "z"), [0, 0, 1]) < .98:
                return False
        if strategy == "topic":
            # Each topic is contiguous within a shelf; a topic may not be split.
            topic_rows = {}
            for row, names in rows.items():
                ordered = sorted(names, key=lambda n: state[n]["position"][0])
                closed, last = set(), None
                for name in ordered:
                    topic = cfg[name]["topic"]
                    if topic in topic_rows and topic_rows[topic] != row:
                        return False
                    topic_rows[topic] = row
                    if topic != last:
                        if topic in closed:
                            return False
                        if last is not None:
                            closed.add(last)
                        last = topic
            return True
        if strategy == "frequency":
            return all(name in rows["eye" if obj["frequent"] else "high"] for name, obj in cfg.items())
        if strategy == "appearance":
            if len(rows["eye"]) != len(cfg):
                return False
            ranks = [cfg[name]["visual_rank"] for name in sorted(rows["eye"], key=lambda n: state[n]["position"][0])]
            return ranks == sorted(ranks)
        raise ValueError("Unknown book organization strategy")

    def evaluate(self, state, persona, require_contacts=True):
        if persona not in self.personas:
            raise ValueError("Unknown persona: " + str(persona))
        try:
            if not isinstance(state, dict):
                raise ValueError("State must be a mapping")
            for name, cfg in self.config["objects"].items():
                pose = state[name]
                if not isinstance(pose, dict):
                    raise ValueError("Object pose must be a mapping: " + name)
                if not _finite(pose.get("position"), 3) or not _finite(pose.get("orientation_wxyz"), 4):
                    raise ValueError("Invalid pose for " + name)
                rotation(pose["orientation_wxyz"])
                # Validate telemetry even during offline scoring if it was supplied.
                for key in ("linear_velocity_m_s", "angular_velocity_rad_s"):
                    if key in pose and not _finite(pose[key], 3):
                        raise ValueError("Invalid telemetry for " + name)
            for name, fixture in self.config.get("fixtures", {}).items():
                pose = state[name]
                if not isinstance(pose, dict):
                    raise ValueError("Fixture pose must be a mapping: " + name)
                raw_value = pose["joint_position"]
                if isinstance(raw_value, bool) or not isinstance(raw_value, (int, float)):
                    raise ValueError("Fixture joint position must be a real number: " + name)
                value = float(raw_value)
                for key in ("linear_velocity_m_s", "angular_velocity_rad_s"):
                    if key in pose and not _finite(pose[key], 3):
                        raise ValueError("Invalid telemetry for " + name)
                lo, hi = fixture["limits"]
                if fixture["type"] == "revolute":
                    lo, hi = math.radians(lo), math.radians(hi)
                if not math.isfinite(value) or not lo-1e-4 <= value <= hi+1e-4:
                    raise ValueError("Fixture outside finite joint limits: " + name)
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            return {"success": False, "persona": persona, "checks": {"valid_state": False},
                    "metrics": {"progress": 0.0}, "error": str(exc)}
        result = super().evaluate(state, persona, require_contacts=False)
        if "error" in result:
            return result
        if require_contacts:
            for name, cfg in self.config["objects"].items():
                if cfg["movable"]:
                    result["checks"][name+"_stationary"] = stationary(state[name])
            for name in self.config.get("fixtures", {}):
                result["checks"][name+"_stationary"] = stationary(state[name])
            result["success"] = all(result["checks"].values())
        result["metrics"]["progress"] = self.setup_progress(state, require_contacts)
        result["evaluation_scope"] = ("observed_final_stationarity_and_geometric_support"
                                      if require_contacts else "offline_geometry_only")
        result["support_evidence"] = "Oriented bounds at configured surfaces; contact forces are not measured."
        return result

    def setup_progress(self, state, require_stationary=False):
        """Common work units deliberately do not depend on the selected persona."""
        bb = {name: self.bounds(name, state[name]) for name in self.config["objects"]}
        cfg = self.config
        def ready(name):
            return not require_stationary or stationary(state[name])
        def in_any(name, regions):
            return ready(name) and any(self.predicate(
                {"check": "on_region", "object": name, "region": region}, state, bb) for region in regions)
        mode = cfg.get("progress_mode", "regions")
        if mode == "tools_in_tray":
            return min(2, sum(in_any(n, ["tray"]) for n in cfg["objects"]))/2
        if mode in ("delivery_stages", "wrench_stages"):
            names = list(cfg["objects"])
            delivered = any(in_any(n, ["pickup"]) and self.predicate(
                {"check": "axis", "object": n, "axis": "Z", "direction": [0, 0, 1], "min_cos": .98}, state, bb)
                for n in names)
            # Delivery logically includes pickup; during transit height is only a
            # partial-progress proxy, never an assertion of a grasp/contact event.
            elevated = any(bb[n][0][2] > cfg["initial_surface_z"]+.045 for n in names)
            return 1.0 if delivered else (.5 if elevated else 0.0)
        if mode == "table_height":
            height = state["height"]["joint_position"]
            supported = self.predicate({"check": "table_supported", "object": "wood_block", "fixture": "height"}, state, bb)
            if not supported or not ready("wood_block") or (require_stationary and not stationary(state["height"])):
                return 0.0
            initial = cfg["fixtures"]["height"]["initial"]
            targets = cfg["height_presets"]
            return min(1.0, max(max(0.0, (height-initial)/(target-initial)) for target in targets))
        if mode == "fixtures":
            initial = self.initial_state()
            best = 0.0
            for persona, items in self.criteria.items():
                needed = [item for item in items if item["check"] == "joint" and not self.predicate(item, initial, {})]
                if needed:
                    best = max(best, sum(self.predicate(item, state, bb) and ready(item["fixture"]) for item in needed)/len(needed))
            return best
        regions = cfg.get("progress_regions", {})
        return sum(in_any(name, destinations) for name, destinations in regions.items())/max(1, len(regions))


def state_from_stage(stage, config):
    """Read coupled fixture joints in their parent link's frame."""
    from pxr import UsdGeom
    from scripts.task_kit import state_from_stage as base_read, quat_list
    state = base_read(stage, config)
    cache = UsdGeom.XformCache()
    for name, f in config.get("fixtures", {}).items():
        if not f.get("parent_fixture"):
            continue
        parent = config["fixtures"][f["parent_fixture"]]
        parent_matrix = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(parent["link_path"]))
        matrix = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(f["link_path"])) * parent_matrix.GetInverse()
        relative = dict(f, link_initial_position=f.get("parent_offset", [0, 0, 0]))
        state[name]["joint_position"] = joint_value(relative, list(matrix.ExtractTranslation()), quat_list(matrix.ExtractRotationQuat()))
    return state


def plan(logic, persona):
    from scripts.task_kit import plan as base_plan
    result = base_plan(logic, persona)
    result["evaluation_notes"] = "Reference target poses; an external joint controller must perform and settle the physical actions."
    return result
