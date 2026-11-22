"""Persona task definitions and geometric evaluation; no simulator imports."""
from pathlib import Path
import json
import math

ROOT = Path(__file__).resolve().parent

def read_config(name):
    return json.loads((ROOT / "config" / name).read_text())

CONFIG = read_config("task.json")
PERSONAS = read_config("personas.json")

def initial_state():
    state = {}
    for name, cfg in CONFIG["objects"].items():
        state[name] = {"position": list(cfg["initial_position"]),
                       "orientation_wxyz": list(cfg.get("initial_orientation_wxyz", [1, 0, 0, 0]))}
        if cfg.get("fold_joints"):
            state[name]["fold_angles_rad"] = {key: 0.0 for key in cfg["fold_joints"]}
    return state

def reference_state(persona):
    state = initial_state()
    for name, target in read_config("reference_goals.json")[persona].items():
        state[name].update(target)
    return state

def make_observation(state, persona):
    if persona not in PERSONAS:
        raise ValueError("Persona must be A or B")
    return {"instruction": CONFIG["instruction"], "current_user": persona,
            "persona": PERSONAS[persona], "objects": state,
            "object_semantics": {name: {key: cfg[key] for key in ("kind", "usage", "pair", "side") if key in cfg}
                                 for name, cfg in CONFIG["objects"].items()},
            "observation_source": "simulator_ground_truth; robot sensor streams are not configured"}

def rotation(q):
    if len(q) != 4 or not all(math.isfinite(float(v)) for v in q):
        raise ValueError("Invalid quaternion")
    norm = math.sqrt(sum(float(v)**2 for v in q))
    if norm < 1e-8:
        raise ValueError("Zero quaternion")
    w, x, y, z = (float(v) / norm for v in q)
    return [[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
            [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
            [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]]

def wrap_angle(value):
    return math.atan2(math.sin(value), math.cos(value))

def folded(name, pose):
    joints = CONFIG["objects"][name].get("fold_joints", {})
    values = pose.get("fold_angles_rad", {})
    return bool(joints) and all(key in values and abs(wrap_angle(values[key])) >= math.radians(150)
                                for key in joints)

def unfolded(name, pose):
    joints = CONFIG["objects"][name].get("fold_joints", {})
    values = pose.get("fold_angles_rad", {})
    return bool(joints) and all(key in values and abs(wrap_angle(values[key])) <= math.radians(20)
                                for key in joints)

def bounds(name, pose):
    cfg = CONFIG["objects"][name]
    position = pose["position"]
    if len(position) != 3 or not all(math.isfinite(float(v)) for v in position):
        raise ValueError("Invalid position")
    matrix = rotation(pose["orientation_wxyz"])
    # Runtime link corners give the actual articulated garment extent.
    corners = pose.get("world_corners")
    if corners is not None:
        if not corners or any(len(p) != 3 or not all(math.isfinite(float(v)) for v in p) for p in corners):
            raise ValueError("Invalid geometry bounds")
        return [min(p[i] for p in corners) for i in range(3)], [max(p[i] for p in corners) for i in range(3)]
    use_folded = cfg.get("fold_joints") and folded(name, pose)
    size = cfg["folded_size"] if use_folded else cfg["size"]
    offset = cfg.get("folded_offset", [0, 0, 0]) if use_folded else cfg.get("bounds_offset", [0, 0, 0])
    center = [position[i] + sum(matrix[i][j]*offset[j] for j in range(3)) for i in range(3)]
    half = [sum(abs(matrix[i][j])*size[j]/2 for j in range(3)) for i in range(3)]
    return [center[i]-half[i] for i in range(3)], [center[i]+half[i] for i in range(3)]

def edge_distance(a, b, dimensions=2):
    return math.sqrt(sum(max(a[0][i]-b[1][i], b[0][i]-a[1][i], 0.0)**2 for i in range(dimensions)))

def supported(bb, region, tolerance):
    return (all(bb[0][i] >= region["min_xy"][i]-1e-6 and bb[1][i] <= region["max_xy"][i]+1e-6 for i in range(2))
            and abs(bb[0][2] - region["surface_z"]) <= tolerance)

def evaluate(state, persona, require_contacts=True):
    if persona not in PERSONAS:
        raise ValueError("Persona must be A or B")
    checks, metrics = {}, {}
    prefs = PERSONAS[persona]["preferences"]
    try:
        bb = {name: bounds(name, state[name]) for name in CONFIG["objects"]}
        for name, cfg in CONFIG["objects"].items():
            for angle in state[name].get("fold_angles_rad", {}).values():
                if not math.isfinite(float(angle)):
                    raise ValueError("Invalid fold angle")
            if not cfg["movable"]:
                checks[name+"_unchanged"] = (math.dist(state[name]["position"], cfg["initial_position"]) <= 0.005
                    and abs(sum(a*b for a,b in zip(state[name]["orientation_wxyz"], cfg.get("initial_orientation_wxyz", [1,0,0,0])))) /
                    math.sqrt(sum(v*v for v in state[name]["orientation_wxyz"])) >= math.cos(0.02/2))
        movable = [name for name, cfg in CONFIG["objects"].items() if cfg["movable"]]
        for i, a in enumerate(movable):
            for b in movable[i+1:]:
                # Shoe shelves and closet storage are separated vertically.
                checks[f"{a}_{b}_not_overlapping"] = edge_distance(bb[a], bb[b], 3) > 0.001
        if CONFIG["task_type"] == "coffee":
            for name in movable:
                checks[name+"_on_counter"] = supported(bb[name], CONFIG["regions"]["counter"], 0.02)
                checks[name+"_upright"] = rotation(state[name]["orientation_wxyz"])[2][2] >= 0.97
                checks[name+"_clear_of_machine"] = edge_distance(bb[name], bb["machine"]) > 0.005
            distance = edge_distance(bb["mug"], bb["machine"])
            metrics["mug_machine_edge_distance_m"] = distance
            checks["mug_machine_preference"] = distance <= 0.16 if prefs["mug_distance"] == "near" else distance >= 0.30
            gap = bb["mug"][0][0]-bb["sugar"][1][0] if prefs["sugar_side"] == "left" else bb["sugar"][0][0]-bb["mug"][1][0]
            checks["sugar_side"] = gap >= 0.02-1e-6
            checks["sugar_beside_mug"] = edge_distance(bb["sugar"], bb["mug"]) <= 0.12 and abs(state["sugar"]["position"][1]-state["mug"]["position"][1]) <= 0.08
            neighbor = prefs["spoon_neighbor"]
            checks["spoon_beside_"+neighbor] = edge_distance(bb["spoon"], bb[neighbor]) <= 0.10
        elif CONFIG["task_type"] == "shoes":
            for name in movable:
                cfg = CONFIG["objects"][name]
                shelf = prefs[cfg["usage"]+"_shelf"]
                checks[name+"_on_"+shelf] = supported(bb[name], CONFIG["regions"][shelf], 0.02)
                checks[name+"_upright"] = rotation(state[name]["orientation_wxyz"])[2][2] >= 0.97
        elif CONFIG["task_type"] == "laundry":
            for name in movable:
                destination = prefs[name+"_storage"]
                if destination == "hanger":
                    box = CONFIG["regions"]["hanger"]
                    checks[name+"_inside_hanging_region"] = all(bb[name][0][i] >= box["min_xyz"][i]-0.005 and bb[name][1][i] <= box["max_xyz"][i]+0.005 for i in range(3))
                    checks[name+"_vertical"] = abs(rotation(state[name]["orientation_wxyz"])[2][1]) >= 0.97
                    checks[name+"_unfolded"] = unfolded(name, state[name])
                    # Runtime must also show physical contact with the hanger, not a held/hovering shirt.
                    if require_contacts:
                        checks[name+"_hanger_supported"] = bool(state[name].get("hanger_contact", False))
                else:
                    checks[name+"_in_"+destination] = supported(bb[name], CONFIG["regions"][destination], 0.03)
                    checks[name+"_horizontal"] = rotation(state[name]["orientation_wxyz"])[2][2] >= 0.97
                    if destination == "drawer":
                        checks[name+"_folded"] = folded(name, state[name])
        else:
            raise ValueError("Unknown task type")
    except (KeyError, TypeError, ValueError, OverflowError, ZeroDivisionError) as exc:
        return {"success": False, "checks": {"valid_state": False}, "error": str(exc)}
    return {"success": bool(checks) and all(checks.values()), "persona": persona, "checks": checks, "metrics": metrics, "evaluation_scope": "physical_contact_required" if require_contacts else "geometry_only"}


def expert_plan(persona):
    """Pick each shoe with a longitudinal flat-hand hover grasp and place forward-aligned on its shelf."""
    spec = read_config("benchmark.json")
    prefs = spec["process"]["personas"][persona]["preferences"]
    speed = 0.50 if prefs["pace"] == "brisk" else 0.16
    goal = reference_state(persona)
    hands = spec["expert"]["pick_side"][persona]
    seeds = spec["expert"]["place_ik_seed"][persona]
    order = [name for group in prefs["object_order"] for name in group]
    actions = []
    for name in order:
        target = goal[name]
        hint = {"position": list(target["position"]), "orientation_wxyz": list(target["orientation_wxyz"]),
                "yaw_free": False, "yaw_options_deg": [0]}
        actions.append({"skill": "pick", "object": name, "side": hands[name], "grasp_kind": "palm_down",
                        "speed_mps": speed, "place_hint": hint})
        place = {"skill": "place", "object": name, "position": list(target["position"]),
                 "orientation_wxyz": list(target["orientation_wxyz"]), "speed_mps": speed,
                 "approach": "from_above", "keep_level": True, "yaw_options_deg": [0],
                 "careful_folds": True, "ik_seed": seeds[name]}
        if prefs["pace"] == "brisk":
            place["near_target"] = {"radius_m": 0.12, "max_speed_mps": 0.20}
        actions.append(place)
    return actions
