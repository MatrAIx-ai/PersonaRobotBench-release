"""Shared, configuration-driven task kit for the tasks 46-65.

A task package keeps its geometry in ``build_scene.py`` and everything else in
``config/``: objects, fixtures (furniture joints), regions and landmarks live in
``task.json``; the two personas in ``personas.json``; per-persona success
predicates in ``success_criteria.json``; directly authored example outcomes in
``reference_goals.json``.  Evaluation reports a binary persona ``success`` and a
persona-independent ``progress`` score.  No simulator imports here.
"""
import copy
import json
import math
from pathlib import Path

# ----------------------------------------------------------------------------- geometry

def rotation(q):
    if len(q) != 4 or not all(math.isfinite(float(v)) for v in q):
        raise ValueError("Invalid orientation")
    norm = math.sqrt(sum(float(v)**2 for v in q))
    if norm < 1e-8:
        raise ValueError("Zero quaternion")
    w, x, y, z = (float(v)/norm for v in q)
    return [[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
            [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
            [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]]

def quat_axis_angle(axis, angle):
    a = AXES[axis] if isinstance(axis, str) else axis
    n = math.sqrt(sum(v*v for v in a))
    s = math.sin(angle/2)/n
    return [math.cos(angle/2), a[0]*s, a[1]*s, a[2]*s]

def quat_multiply(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return [w1*w2-x1*x2-y1*y2-z1*z2, w1*x2+x1*w2+y1*z2-z1*y2,
            w1*y2-x1*z2+y1*w2+z1*x2, w1*z2+x1*y2-y1*x2+z1*w2]

def wrap_angle(value):
    return math.atan2(math.sin(value), math.cos(value))

AXES = {"X": (1.0, 0.0, 0.0), "Y": (0.0, 1.0, 0.0), "Z": (0.0, 0.0, 1.0)}

def column(matrix, axis):
    index = "xyz".index(axis.lower())
    return [matrix[i][index] for i in range(3)]

def dot(a, b):
    return sum(x*y for x, y in zip(a, b))

def cross(a, b):
    return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]

def finite_vector(values, count):
    if len(values) != count or not all(math.isfinite(float(v)) for v in values):
        raise ValueError("Invalid vector")
    return [float(v) for v in values]

def joint_value(fixture, position, orientation):
    """Signed revolute angle (rad) or prismatic travel (m) of a link relative to its initial pose."""
    axis = AXES[fixture["axis"]]
    if fixture["type"] == "prismatic":
        p0 = fixture["link_initial_position"]
        return sum((position[i]-p0[i])*axis[i] for i in range(3))
    reference = [axis[2], axis[0], axis[1]]  # any vector not parallel to the axis
    v = cross(axis, reference)
    r0 = rotation(fixture.get("link_initial_orientation_wxyz", [1, 0, 0, 0]))
    r = rotation(orientation)
    v0 = [sum(r0[i][j]*v[j] for j in range(3)) for i in range(3)]
    w = [sum(r[i][j]*v[j] for j in range(3)) for i in range(3)]
    angle = math.atan2(dot(cross(v0, w), axis), dot(v0, w))
    # Knobs can turn past 180 deg: pick the representation inside the joint limits.
    lo, hi = (math.radians(v) for v in fixture.get("limits", (-180, 180)))
    candidates = [angle, angle+2*math.pi, angle-2*math.pi]
    inside = [a for a in candidates if lo-1e-3 <= a <= hi+1e-3]
    return inside[0] if inside else min(candidates, key=lambda a: min(abs(a-lo), abs(a-hi)))

def fold_angle(base_q, link_q, axis):
    parent, child = rotation(base_q), rotation(link_q)
    relative = [[sum(parent[k][i]*child[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
    return math.atan2(relative[0][2], relative[0][0]) if axis == "Y" else math.atan2(relative[2][1], relative[1][1])

# ----------------------------------------------------------------------------- task logic

class TaskLogic:
    def __init__(self, root):
        self.root = Path(root)
        self.config = self.read_config("task.json")
        self.personas = self.read_config("personas.json")
        self.criteria = self.read_config("success_criteria.json")

    def read_config(self, name):
        return json.loads((self.root/"config"/name).read_text())

    rotation = staticmethod(rotation)

    # --- states -----------------------------------------------------------------
    def initial_state(self):
        state = {}
        for name, cfg in self.config["objects"].items():
            state[name] = {"position": list(cfg["initial_position"]),
                           "orientation_wxyz": list(cfg.get("initial_orientation_wxyz", [1, 0, 0, 0]))}
            if cfg.get("fold_joints"):
                state[name]["fold_angles_rad"] = {key: float(j.get("initial_rad", 0.0)) for key, j in cfg["fold_joints"].items()}
        for name, fixture in self.config.get("fixtures", {}).items():
            # Config limits/initial are degrees for revolute joints (USD convention); states are radians or metres.
            initial = math.radians(fixture["initial"]) if fixture["type"] == "revolute" else float(fixture["initial"])
            state[name] = {"joint_position": initial}
        return state

    def reference_state(self, persona):
        state = self.initial_state()
        for name, target in self.read_config("reference_goals.json")[persona].items():
            state[name].update(copy.deepcopy(target))
        return state

    def make_observation(self, state, persona):
        if persona not in self.personas:
            raise ValueError("Unknown persona; use one of "+", ".join(sorted(self.personas)))
        keys = ("kind", "role", "label", "usage")
        return {"instruction": self.config["instruction"], "current_user": persona,
                "persona": {k: v for k, v in self.personas[persona].items() if k in ("name", "preferences", "preference_text")},
                "objects": state,
                "object_semantics": {n: {k: cfg[k] for k in keys if k in cfg} for n, cfg in self.config["objects"].items()},
                "fixture_semantics": {n: {k: f[k] for k in ("kind", "type", "axis", "limits", "unit") if k in f}
                                      for n, f in self.config.get("fixtures", {}).items()},
                "regions": self.config.get("regions", {}),
                "observation_source": "simulator_ground_truth; robot sensor streams are not configured"}

    # --- bounds -----------------------------------------------------------------
    def bounds(self, name, pose):
        cfg = self.config["objects"][name]
        position = finite_vector(pose["position"], 3)
        matrix = rotation(pose["orientation_wxyz"])
        corners = pose.get("world_corners")
        if corners is not None:
            if not corners or any(len(p) != 3 or not all(math.isfinite(float(v)) for v in p) for p in corners):
                raise ValueError("Invalid geometry bounds")
            return [min(p[i] for p in corners) for i in range(3)], [max(p[i] for p in corners) for i in range(3)]
        size = cfg["size"]
        offset = cfg.get("bounds_offset", [0, 0, 0])
        center = [position[i]+sum(matrix[i][j]*offset[j] for j in range(3)) for i in range(3)]
        half = [sum(abs(matrix[i][j])*size[j]/2 for j in range(3)) for i in range(3)]
        return [center[i]-half[i] for i in range(3)], [center[i]+half[i] for i in range(3)]

    # --- predicates ---------------------------------------------------------------
    def region(self, name):
        region = self.config["regions"][name]
        if "min_xyz" in region:
            return list(region["min_xyz"]), list(region["max_xyz"])
        lo = [region["min_xy"][0], region["min_xy"][1], region["surface_z"]]
        hi = [region["max_xy"][0], region["max_xy"][1], region["surface_z"]+region.get("height", 0.6)]
        return lo, hi

    def predicate(self, item, state, bb):
        kind = item["check"]
        tol = item.get("tolerance", 0.02)
        if kind in ("on_region", "inside", "center_inside") and isinstance(item["region"], list):
            return any(self.predicate({**item, "region": region}, state, bb) for region in item["region"])
        if kind == "on_region":
            lo, hi = self.region(item["region"])
            b = bb[item["object"]]
            return (all(b[0][i] >= lo[i]-1e-6 and b[1][i] <= hi[i]+1e-6 for i in range(2))
                    and abs(b[0][2]-lo[2]) <= tol)
        if kind == "inside":
            lo, hi = self.region(item["region"])
            b = bb[item["object"]]
            return all(b[0][i] >= lo[i]-tol and b[1][i] <= hi[i]+tol for i in range(3))
        if kind == "center_inside":
            lo, hi = self.region(item["region"])
            p = state[item["object"]]["position"]
            return all(lo[i]-tol <= p[i] <= hi[i]+tol for i in range(3))
        if kind == "on_object":
            b, base = bb[item["object"]], bb[item["other"]]
            p = state[item["object"]]["position"]
            return (base[0][0]-tol <= p[0] <= base[1][0]+tol and base[0][1]-tol <= p[1] <= base[1][1]+tol
                    and abs(b[0][2]-base[1][2]) <= tol)
        if kind in ("left_of", "right_of"):
            a, b = bb[item["object"]], bb[item["other"]]
            gap = b[0][0]-a[1][0] if kind == "left_of" else a[0][0]-b[1][0]
            ok = gap >= item.get("min_gap", 0.0)-1e-6
            if "max_gap" in item:
                ok &= gap <= item["max_gap"]+1e-6
            if "max_dy" in item:
                ok &= abs(state[item["object"]]["position"][1]-state[item["other"]]["position"][1]) <= item["max_dy"]
            return ok
        if kind == "near":
            a, b = bb[item["object"]], bb[item["other"]]
            return edge_distance(a, b, 3) <= item["max_distance"]
        if kind == "axis":
            matrix = rotation(state[item["object"]]["orientation_wxyz"])
            c = dot(column(matrix, item["axis"]), item["direction"])
            if "min_cos" in item and c < item["min_cos"]:
                return False
            if "max_cos" in item and c > item["max_cos"]:
                return False
            if "max_abs_cos" in item and abs(c) > item["max_abs_cos"]:
                return False
            return True
        if kind == "facing":
            matrix = rotation(state[item["object"]]["orientation_wxyz"])
            axis = item.get("axis", "Y")
            forward = column(matrix, axis.lstrip("-"))[:2]
            if axis.startswith("-"):
                forward = [-v for v in forward]
            if "landmark" in item:
                target = self.config["landmarks"][item["landmark"]]
                p = state[item["object"]]["position"]
                direction = [target[0]-p[0], target[1]-p[1]]
            else:
                direction = list(item["direction"][:2])
            n1, n2 = math.hypot(*forward), math.hypot(*direction)
            if n1 < 1e-6 or n2 < 1e-6:
                return False
            return math.degrees(math.acos(max(-1.0, min(1.0, dot(forward, direction)/(n1*n2))))) <= item["max_deg"]
        if kind == "joint":
            if "fixture" in item:
                value = float(state[item["fixture"]]["joint_position"])
                unit = self.config["fixtures"][item["fixture"]].get("unit", "rad")
                if not math.isfinite(value):
                    raise ValueError("Invalid joint value")
                if unit == "rad":
                    value = math.degrees(value)
            else:
                value = float(state[item["object"]]["fold_angles_rad"][item["key"]])
                if not math.isfinite(value):
                    raise ValueError("Invalid joint value")
                value = math.degrees(wrap_angle(value))
            lo, hi = item["range"]
            return lo-1e-6 <= value <= hi+1e-6
        if kind == "above":
            # stacked soft items (envelopes) nest into each other: compare centres instead of faces
            b, base = bb[item["other"]], None
            p, q = state[item["object"]]["position"], state[item["other"]]["position"]
            return (b[0][0]-tol <= p[0] <= b[1][0]+tol and b[0][1]-tol <= p[1] <= b[1][1]+tol
                    and p[2] >= q[2]+item.get("min_dz", 0.015))
        if kind == "in_container":
            b, c = bb[item["object"]], bb[item["other"]]
            p = state[item["object"]]["position"]
            return (c[0][0]-tol <= p[0] <= c[1][0]+tol and c[0][1]-tol <= p[1] <= c[1][1]+tol
                    and c[0][2]-tol <= b[0][2] <= c[1][2]+tol)
        if kind == "same_row":
            return abs(state[item["object"]]["position"][1]-state[item["other"]]["position"][1]) <= item.get("max_dy", 0.05)
        if kind == "not_inside":
            # The object's centre is in none of the regions (another user's item left out of the baskets).
            p = state[item["object"]]["position"]
            for region in (item["region"] if isinstance(item["region"], list) else [item["region"]]):
                lo, hi = self.region(region)
                if all(lo[i]-tol <= p[i] <= hi[i]+tol for i in range(3)):
                    return False
            return True
        raise ValueError("Unknown predicate "+kind)

    # --- evaluation -----------------------------------------------------------------
    def evaluate(self, state, persona, require_contacts=True):
        if persona not in self.personas:
            raise ValueError("Unknown persona; use one of "+", ".join(sorted(self.personas)))
        checks, metrics = {}, {}
        try:
            bb = {}
            for name, cfg in self.config["objects"].items():
                pose = state[name]
                for angle in pose.get("fold_angles_rad", {}).values():
                    if not math.isfinite(float(angle)):
                        raise ValueError("Invalid fold angle")
                bb[name] = self.bounds(name, pose)
                if not cfg["movable"]:
                    q0 = cfg.get("initial_orientation_wxyz", [1, 0, 0, 0])
                    q = pose["orientation_wxyz"]
                    checks[name+"_unchanged"] = (math.dist(pose["position"], cfg["initial_position"]) <= 0.005
                        and abs(dot(q, q0))/math.sqrt(dot(q, q)) >= math.cos(0.01))
            for name in self.config.get("fixtures", {}):
                if not math.isfinite(float(state[name]["joint_position"])):
                    raise ValueError("Invalid joint value")
            movable = [n for n, c in self.config["objects"].items() if c["movable"]]
            contained = {frozenset((i["object"], i["other"])) for items in self.criteria.values()
                         for i in items if i["check"] in ("in_container", "on_object")}
            # objects stacked through a chain (magazine on letter on letter) may touch each other too
            for items in self.criteria.values():
                stack = {}
                for i in items:
                    if i["check"] == "on_object":
                        stack[i["object"]] = i["other"]
                for top, base in stack.items():
                    below = stack.get(base)
                    while below:
                        contained.add(frozenset((top, below))); below = stack.get(below)
            for items in self.criteria.values():
                by_region = {}
                for i in items:
                    if i["check"] == "inside" and not isinstance(i["region"], list):
                        by_region.setdefault(i["region"], []).append(i["object"])
                for names in by_region.values():
                    for x in names:
                        for y in names:
                            if x != y:
                                contained.add(frozenset((x, y)))  # items sharing a tray or drawer may nest
            for i, a in enumerate(movable):
                for b in movable[i+1:]:
                    if frozenset((a, b)) in contained:
                        continue  # a container's box legitimately encloses its contents
                    # Resting contact (stacks) is allowed; interpenetration deeper than 4 mm is not.
                    thin = min(bb[a][1][2]-bb[a][0][2], bb[b][1][2]-bb[b][0][2])
                    checks[f"{a}_{b}_separate"] = penetration(bb[a], bb[b]) <= max(0.004, 0.6*thin)
            for item in self.criteria[persona]:
                checks[item["name"]] = bool(self.predicate(item, state, bb))
            metrics["progress"] = self.progress(state, bb)
            metrics["persona_checks_satisfied"] = sum(checks[i["name"]] for i in self.criteria[persona])/max(1, len(self.criteria[persona]))
        except (KeyError, TypeError, ValueError, OverflowError, ZeroDivisionError) as exc:
            return {"success": False, "checks": {"valid_state": False}, "error": str(exc), "metrics": {"progress": 0.0}}
        return {"success": bool(checks) and all(checks.values()), "persona": persona, "checks": checks, "metrics": metrics,
                "evaluation_scope": "physical_contact_required" if require_contacts else "geometry_only"}

    def progress(self, state, bb):
        """Persona-independent partial credit.

        For each persona, the units of work are the objects and fixtures whose predicates are not already
        satisfied in the initial scene; the persona's fraction is how many of those units the state satisfies.
        Progress is the better of the two fractions, so it is 0 initially, 1 for either complete outcome,
        and gives partial credit for work towards either outcome without knowing the current user.
        """
        if not hasattr(self, "_initial_bb"):
            initial = self.initial_state()
            self._initial_state = initial
            self._initial_bb = {n: self.bounds(n, initial[n]) for n in self.config["objects"]}
        best = 0.0
        for persona, items in self.criteria.items():
            units = {}
            for item in items:
                units.setdefault(item.get("fixture") or item["object"], []).append(item)
            needed = [u for u, its in units.items()
                      if not all(self.predicate(i, self._initial_state, self._initial_bb) for i in its)]
            if not needed:
                continue
            done = 0
            for unit in needed:
                try:
                    done += all(self.predicate(i, state, bb) for i in units[unit])
                except (KeyError, TypeError, ValueError):
                    pass
            best = max(best, done/len(needed))
        return best

def penetration(a, b):
    """Depth of the axis-aligned overlap of two boxes (<= 0 when they do not overlap)."""
    return min(min(a[1][i], b[1][i])-max(a[0][i], b[0][i]) for i in range(3))

def edge_distance(a, b, dimensions=2):
    return math.sqrt(sum(max(a[0][i]-b[1][i], b[0][i]-a[1][i], 0.0)**2 for i in range(dimensions)))

# ----------------------------------------------------------------------------- USD state readers

def quat_list(quaternion):
    return [float(quaternion.GetReal()), *map(float, quaternion.GetImaginary())]

def local_corners(stage, path):
    from pxr import Gf, Usd, UsdGeom
    prim = stage.GetPrimAtPath(path)
    cache = UsdGeom.XformCache()
    inverse = cache.GetLocalToWorldTransform(prim).GetInverse()
    points = []
    for child in Usd.PrimRange(prim):
        if not child.IsA(UsdGeom.Boundable):
            continue
        boundable = UsdGeom.Boundable(child)
        extent = UsdGeom.Boundable.ComputeExtentFromPlugins(boundable, Usd.TimeCode.Default()) or boundable.GetExtentAttr().Get()
        if not extent:
            continue
        matrix = cache.GetLocalToWorldTransform(child)*inverse
        for x in (extent[0][0], extent[1][0]):
            for y in (extent[0][1], extent[1][1]):
                for z in (extent[0][2], extent[1][2]):
                    points.append(list(matrix.Transform(Gf.Vec3d(x, y, z))))
    return points

def world_corners(points, position, quaternion):
    matrix = rotation(quaternion)
    return [[position[i]+sum(matrix[i][j]*p[j] for j in range(3)) for i in range(3)] for p in points]

def state_from_stage(stage, config):
    from pxr import UsdGeom
    cache = UsdGeom.XformCache()
    state = {}
    for name, cfg in config["objects"].items():
        matrix = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(cfg["prim_path"]))
        pos, q = list(matrix.ExtractTranslation()), quat_list(matrix.ExtractRotationQuat())
        state[name] = {"position": pos, "orientation_wxyz": q}
        if cfg.get("fold_joints"):
            corners = world_corners(local_corners(stage, cfg["prim_path"]), pos, q)
            state[name]["fold_angles_rad"] = {}
            for key, joint_cfg in cfg["fold_joints"].items():
                link = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(joint_cfg["link_path"]))
                link_pos, link_q = list(link.ExtractTranslation()), quat_list(link.ExtractRotationQuat())
                state[name]["fold_angles_rad"][key] = fold_angle(q, link_q, joint_cfg["axis"])
                corners.extend(world_corners(local_corners(stage, joint_cfg["link_path"]), link_pos, link_q))
            state[name]["world_corners"] = corners
    for name, fixture in config.get("fixtures", {}).items():
        matrix = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(fixture["link_path"]))
        pos, q = list(matrix.ExtractTranslation()), quat_list(matrix.ExtractRotationQuat())
        state[name] = {"joint_position": joint_value(fixture, pos, q)}
    return state

# ----------------------------------------------------------------------------- planning helper

def plan(logic, persona):
    goals = logic.read_config("reference_goals.json")[persona]
    actions = []
    for name, pose in goals.items():
        if name in logic.config["objects"]:
            actions.append({"action": "pick_place_and_release", "object": name, "target_position_m": pose["position"],
                            "target_orientation_wxyz": pose["orientation_wxyz"],
                            **({"target_fold_angles_rad": pose["fold_angles_rad"]} if "fold_angles_rad" in pose else {})})
        else:
            actions.append({"action": "operate_fixture", "fixture": name, "target_joint_position": pose["joint_position"],
                            "unit": logic.config["fixtures"][name].get("unit", "rad")})
    return {"instruction": logic.config["instruction"], "preferences": logic.personas[persona]["preferences"],
            "execution_status": "plan_only_requires_grasp_and_motion_controller", "actions": actions}
