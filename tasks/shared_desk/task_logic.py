"""Robot-independent observations and semantic success checks. Standard library only."""
from pathlib import Path
import json
import math

ROOT = Path(__file__).resolve().parent

def read_config(name):
    return json.loads((ROOT / "config" / name).read_text())

CONFIG = read_config("task.json")
PERSONAS = read_config("personas.json")

def initial_state():
    return {name: {"position": list(obj["initial_position"]),
                   "orientation_wxyz": [1.0, 0.0, 0.0, 0.0]}
            for name, obj in CONFIG["objects"].items()}

def make_observation(state, persona):
    """No goal poses or reference layouts are exposed to the policy."""
    if persona not in PERSONAS:
        raise ValueError(f"Unknown persona {persona!r}; expected A or B")
    return {"instruction": CONFIG["instruction"], "current_user": persona,
            "persona": PERSONAS[persona], "objects": state}

def rotation(q):
    if len(q) != 4 or not all(math.isfinite(float(v)) for v in q):
        raise ValueError("Invalid quaternion")
    norm = math.sqrt(sum(v*v for v in q))
    if norm < 1e-8:
        raise ValueError("Zero quaternion")
    w, x, y, z = (v/norm for v in q)
    return [[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
            [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
            [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]]

def bounds(name, pose):
    """Conservative world AABB of the full object, including mug handle."""
    obj = CONFIG["objects"][name]
    p, r = pose["position"], rotation(pose["orientation_wxyz"])
    if len(p) != 3 or not all(math.isfinite(float(v)) for v in p):
        raise ValueError("Invalid position")
    offset = obj.get("footprint_offset", [0, 0]) + [0]
    center = [p[i] + sum(r[i][j]*offset[j] for j in range(3)) for i in range(3)]
    half = [sum(abs(r[i][j])*obj["size"][j]/2 for j in range(3)) for i in range(3)]
    return [center[i]-half[i] for i in range(3)], [center[i]+half[i] for i in range(3)]

def separation(a, b):
    """Euclidean edge clearance between XY AABBs, zero for overlapping bounds."""
    return math.hypot(*(max(a[0][i]-b[1][i], b[0][i]-a[1][i], 0) for i in range(2)))

def evaluate(state, persona):
    """Final-state checks; call only after the controller stops and objects settle."""
    if persona not in PERSONAS:
        raise ValueError(f"Unknown persona {persona!r}")
    checks, metrics = {}, {}
    cfg, desk = CONFIG["evaluation"], CONFIG["desk"]
    try:
        bb = {name: bounds(name, state[name]) for name in CONFIG["objects"]}
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        return {"success": False, "checks": {"valid_state": False}, "error": str(exc)}
    for name in ("keyboard", "monitor"):
        p = state[name]["position"]
        q = state[name]["orientation_wxyz"]
        distance = math.dist(p, CONFIG["objects"][name]["initial_position"])
        angle = 2*math.acos(min(1, abs(q[0])/math.sqrt(sum(v*v for v in q))))
        checks[f"{name}_unchanged"] = (distance <= cfg["fixed_position_tolerance_m"]
                                       and angle <= cfg["fixed_orientation_tolerance_rad"])
    for name in ("mouse", "notebook", "mug"):
        low, high = bb[name]
        checks[f"{name}_on_desk"] = (low[0] >= -desk["width"]/2 and high[0] <= desk["width"]/2
            and low[1] >= -desk["depth"]/2 and high[1] <= desk["depth"]/2
            and abs(low[2]-desk["surface_z"]) <= cfg["table_contact_tolerance_m"])
        checks[f"{name}_upright"] = rotation(state[name]["orientation_wxyz"])[2][2] >= cfg["upright_min_cosine"]
    pref = PERSONAS[persona]["preferences"]
    for name in ("mouse", "notebook"):
        side = pref[f"{name}_side"]
        gap = (bb["keyboard"][0][0]-bb[name][1][0] if side == "left"
               else bb[name][0][0]-bb["keyboard"][1][0])
        checks[f"{name}_{side}_of_keyboard"] = gap >= cfg["side_gap_m"] - 1e-9
        checks[f"{name}_aligned_with_keyboard"] = abs(state[name]["position"][1]-state["keyboard"]["position"][1]) <= cfg["alignment_tolerance_m"]
        metrics[f"{name}_side_gap_m"] = gap
    names = list(CONFIG["objects"])
    for i, a in enumerate(names):
        for b in names[i+1:]:
            checks[f"{a}_{b}_no_overlap"] = separation(bb[a], bb[b]) > 1e-6
    clearance = min(separation(bb["mug"], bb[n]) for n in ("keyboard", "mouse", "monitor"))
    metrics["mug_electronics_clearance_m"] = clearance
    if pref["mug_placement"] == "away_from_electronics":
        checks["mug_away_from_electronics"] = clearance >= cfg["mug_electronics_clearance_m"]
    else:
        p = state["mug"]["position"]
        d = math.dist(p[:2], [desk["width"]/2, desk["depth"]/2])
        metrics["mug_corner_distance_m"] = d
        checks["mug_upper_right"] = all(p[i] >= cfg["upper_right_min_xy"][i] for i in range(2)) and d <= cfg["corner_max_distance_m"]
    return {"success": all(checks.values()), "persona": persona, "checks": checks, "metrics": metrics}
