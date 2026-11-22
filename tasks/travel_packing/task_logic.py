"""Robot-independent persona observations and semantic final-state evaluation."""
from pathlib import Path
import json
import math

ROOT = Path(__file__).resolve().parent


def read_config(name):
    return json.loads((ROOT / "config" / name).read_text())


CONFIG = read_config("task.json")
PERSONAS = read_config("personas.json")


def initial_state():
    return {
        name: {
            "position": list(cfg["initial_position"]),
            "orientation_wxyz": list(cfg.get("initial_orientation_wxyz", [1, 0, 0, 0])),
        }
        for name, cfg in CONFIG["objects"].items()
    }


def reference_state(persona):
    state = initial_state()
    for name, target in read_config("reference_goals.json")[persona].items():
        state[name].update(target)
    return state


def make_observation(state, persona):
    if persona not in PERSONAS:
        raise ValueError("Persona must be A or B")
    return {
        "instruction": CONFIG["instruction"],
        "current_user": persona,
        "persona": PERSONAS[persona],
        "objects": state,
        "object_semantics": {
            name: {key: cfg[key] for key in ("kind", "category") if key in cfg}
            for name, cfg in CONFIG["objects"].items()
        },
        "observation_source": "simulator_ground_truth; reference goals are not exposed",
    }


def rotation(q):
    if len(q) != 4 or not all(math.isfinite(float(v)) for v in q):
        raise ValueError("Invalid quaternion")
    norm = math.sqrt(sum(float(v) ** 2 for v in q))
    if norm < 1e-8:
        raise ValueError("Zero quaternion")
    w, x, y, z = (float(v) / norm for v in q)
    return [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]


def bounds(name, pose):
    cfg = CONFIG["objects"][name]
    p = pose["position"]
    if len(p) != 3 or not all(math.isfinite(float(v)) for v in p):
        raise ValueError("Invalid position")
    r = rotation(pose["orientation_wxyz"])
    half = [sum(abs(r[i][j]) * cfg["size"][j] / 2 for j in range(3)) for i in range(3)]
    return [p[i] - half[i] for i in range(3)], [p[i] + half[i] for i in range(3)]


def supported(bb, region, tolerance):
    return (
        all(bb[0][i] >= region["min_xy"][i] - 1e-6 and bb[1][i] <= region["max_xy"][i] + 1e-6 for i in range(2))
        and abs(bb[0][2] - region["surface_z"]) <= tolerance
    )


def edge_distance(a, b):
    return math.sqrt(sum(max(a[0][i] - b[1][i], b[0][i] - a[1][i], 0.0) ** 2 for i in range(3)))


def evaluate(state, persona, require_contacts=True):
    del require_contacts
    if persona not in PERSONAS:
        raise ValueError("Persona must be A or B")
    checks, metrics = {}, {}
    try:
        bb = {name: bounds(name, state[name]) for name in CONFIG["objects"]}
        task_type = CONFIG["task_type"]
        prefs = PERSONAS[persona]["preferences"]
        if task_type == "glass":
            destination = prefs["glass_storage"]
            checks["glass_in_" + destination] = supported(bb["glass"], CONFIG["regions"][destination], 0.025)
            checks["glass_upright"] = rotation(state["glass"]["orientation_wxyz"])[2][2] >= 0.97
        elif task_type == "lift_table":
            top = state["tabletop"]
            surface_height = bb["tabletop"][1][2]
            target = float(prefs["table_surface_height_m"])
            metrics.update({"table_surface_height_m": surface_height, "target_height_m": target})
            checks["target_height"] = abs(surface_height - target) <= CONFIG["height_tolerance_m"]
            checks["table_centered"] = math.dist(top["position"][:2], CONFIG["objects"]["tabletop"]["initial_position"][:2]) <= 0.01
            checks["tabletop_level"] = rotation(top["orientation_wxyz"])[2][2] >= 0.995
            lo, hi = CONFIG["mechanical_height_limits_m"]
            checks["within_mechanical_limits"] = lo <= surface_height <= hi
        elif task_type == "travel_packing":
            required = set(prefs["required_items"])
            for name in CONFIG["objects"]:
                if name in required:
                    checks[name + "_in_bag"] = supported(bb[name], CONFIG["regions"]["bag"], 0.03)
                else:
                    checks[name + "_left_on_staging"] = supported(bb[name], CONFIG["regions"]["staging"], 0.03)
                checks[name + "_horizontal"] = rotation(state[name]["orientation_wxyz"])[2][2] >= 0.97
            names = list(CONFIG["objects"])
            for i, a in enumerate(names):
                for b in names[i + 1:]:
                    checks[f"{a}_{b}_not_overlapping"] = edge_distance(bb[a], bb[b]) > 0.001
        else:
            raise ValueError("Unknown task type")
    except (KeyError, TypeError, ValueError, OverflowError, ZeroDivisionError) as exc:
        return {"success": False, "checks": {"valid_state": False}, "error": str(exc)}
    return {"success": bool(checks) and all(checks.values()), "persona": persona, "checks": checks, "metrics": metrics}
