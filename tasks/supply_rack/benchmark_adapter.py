"""Supply-rack scoring from native shelf contact filters and measured velocities.

The authored evaluator and all scene geometry are unchanged. Contact is never
inferred from an object's height or reference goal.
"""
import copy
import importlib.util
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("_supply_rack_native", ROOT / "task_logic.py")
_logic = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_logic)
CONFIG, PERSONAS = _logic.CONFIG, _logic.PERSONAS
read_config, initial_state = _logic.read_config, _logic.initial_state
reference_state, make_observation, rotation = _logic.reference_state, _logic.make_observation, _logic.rotation
ARRAY = "native/supply_rack/shelf_sensor_json"


def evaluate(state, persona, require_contacts=False):
    if not require_contacts:
        return _logic.evaluate(state, persona, scope="geometry_only")
    target = PERSONAS[persona]["target_shelf_z_m"]
    index = CONFIG["rack"]["shelf_heights"].index(target)
    measured = copy.deepcopy(state)
    for name in CONFIG["objects"]:
        body = measured[name]
        if "shelf_contacts" in body and "rest_by_shelf_s" in body:
            body["target_shelf_contact"] = body["shelf_contacts"][index]
            body["rest_duration_s"] = body["rest_by_shelf_s"][index]
    return _logic.evaluate(measured, persona, scope="runtime")


def _validated(payload):
    if not isinstance(payload, dict) or payload.get("origin") != "native_contact_filter":
        raise ValueError("Native shelf contact-filter evidence is required")
    rows = payload.get("rows", [])
    dt = float(CONFIG["physics_dt"])
    if len(rows) < 2:
        raise ValueError("Missing shelf contact measurement history")
    rest = {name: [0.] * 4 for name in CONFIG["objects"]}
    for i, row in enumerate(rows):
        if not math.isclose(float(row["time_s"]), i * dt, abs_tol=1e-8, rel_tol=0):
            raise ValueError("Shelf sensors must cover every physics tick from reset")
        for name in rest:
            body = row["objects"][name]
            contacts = body["shelf_contacts"]
            if len(contacts) != 4 or any(type(value) is not bool for value in contacts):
                raise ValueError("Expected four native shelf contact filters")
            vectors = [body["linear_velocity"], body["angular_velocity"]]
            if any(len(v) != 3 or not all(math.isfinite(float(x)) for x in v) for v in vectors):
                raise ValueError("Malformed measured body velocities")
            quiet = (np.linalg.norm(vectors[0]) < CONFIG["scoring"]["linear_speed_max_m_s"]
                     and np.linalg.norm(vectors[1]) < CONFIG["scoring"]["angular_speed_max_rad_s"])
            rest[name] = [previous + (dt if i else 0.) if quiet and contact else 0.
                          for previous, contact in zip(rest[name], contacts)]
    return rows, rest


def record_episode_evidence(episode, payload, *, synthetic=False):
    if (synthetic or episode.meta.get("physics") is not True or episode.meta.get("scope") != "runtime"
            or episode.meta.get("evaluation_fixture") or episode.meta.get("synthetic_fixture")):
        raise ValueError("Only measured runtime shelf sensors may be persisted")
    _validated(payload)
    episode.arrays[ARRAY] = np.frombuffer(json.dumps(payload, allow_nan=False).encode(), dtype=np.uint8).copy()
    episode.meta["native_evidence"] = {"array": ARRAY, "source": "native_contact_filter",
                                      "sample_hz": 1 / CONFIG["physics_dt"], "synthetic_fixture": False}


def _decode(episode):
    if (episode.meta.get("physics") is not True or episode.meta.get("scope") != "runtime"
            or episode.meta.get("evaluation_fixture") or episode.meta.get("synthetic_fixture")):
        raise ValueError("Measured shelf sensors are required")
    values = episode.arrays.get(ARRAY)
    if not isinstance(values, np.ndarray) or values.dtype != np.uint8 or values.ndim != 1:
        raise ValueError("Missing serialized shelf sensors")
    return _validated(json.loads(values.tobytes().decode()))


def with_evidence(state, episode):
    rows, rest = _decode(episode)
    result = copy.deepcopy(state)
    for name in CONFIG["objects"]:
        measured = rows[-1]["objects"][name]
        if not np.allclose(result[name]["position"], measured["position"], atol=1e-6, rtol=0):
            raise ValueError("Shelf sensor history does not end at the scored pose")
        result[name].update({key: measured[key] for key in ("linear_velocity", "angular_velocity", "shelf_contacts")})
        result[name]["rest_by_shelf_s"] = rest[name]
    return result


def execution_audit(episode):
    rows, _ = _decode(episode)
    end = float(episode.time[-1]) if len(episode.time) else math.inf
    return {"checks": {"measured_shelf_filters": True,
                       "shelf_history_covers_episode": rows[-1]["time_s"] >= end - 1.5 * CONFIG["physics_dt"]},
            "metrics": {"samples": len(rows), "contact_source": "native contact-force matrix"}}


def isaac_adapter(persona="A"):
    from isaacsim.core.experimental.prims import Articulation, RigidPrim
    from isaacsim.core.prims import RigidPrim as ContactPrim

    class SupplyRackTask:
        def __init__(self):
            self.persona = persona
            self.robot = Articulation("/World/Robot")
            self.objects = {name: RigidPrim(cfg["prim_path"], reset_xform_op_properties=True)
                            for name, cfg in CONFIG["objects"].items()}
            # Same four native contact filters as the task's own run_task.py.
            self.sensors = {name: ContactPrim(cfg["prim_path"], name="shelf_sensor_" + name,
                           reset_xform_properties=False, track_contact_forces=True,
                           contact_filter_prim_paths_expr=[f"/World/Rack/Shelf{i}" for i in range(4)],
                           max_contact_count=1024) for name, cfg in CONFIG["objects"].items()}
            self.rows, self.step_index, self.sensors_ready = [], 0, False

        def reset(self, persona=None, reset_objects=True):
            if persona is not None:
                self.persona = persona
            if reset_objects:
                for name, pose in initial_state().items():
                    self.objects[name].set_world_poses(positions=[pose["position"]], orientations=[pose["orientation_wxyz"]])
                    self.objects[name].set_velocities(linear_velocities=[[0, 0, 0]], angular_velocities=[[0, 0, 0]])

        def begin_benchmark_reset(self):
            self.rows, self.step_index = [], 0

        def object_state(self):
            result = {}
            for name, prim in self.objects.items():
                p, q = prim.get_world_poses()
                as_list = lambda value: np.asarray(value.numpy() if hasattr(value, "numpy") else value)[0].tolist()
                result[name] = {"position": as_list(p), "orientation_wxyz": as_list(q)}
            return result

        def observations(self):
            return make_observation(self.object_state(), self.persona)

        def record_step(self, dt, phase="policy", targets=None):
            if not self.sensors_ready:
                for sensor in self.sensors.values():
                    sensor.initialize()
                self.sensors_ready = True
            if dt == 0:
                self.rows, self.step_index = [], 0
            elif math.isclose(dt, CONFIG["physics_dt"], abs_tol=1e-10):
                self.step_index += 1
            else:
                raise ValueError("Shelf contact sensor clock changed")
            state = self.object_state()
            for name, sensor in self.sensors.items():
                velocity = np.asarray(sensor.get_velocities())[0]
                forces = np.asarray(sensor.get_contact_force_matrix(dt=CONFIG["physics_dt"]))
                if forces.shape != (1, 4, 3) or not np.isfinite(forces).all():
                    raise RuntimeError("Native shelf contact-filter matrix is unavailable")
                state[name].update(linear_velocity=velocity[:3].tolist(), angular_velocity=velocity[3:].tolist(),
                                   shelf_contacts=(np.linalg.norm(forces[0], axis=-1) > .01).tolist())
            self.rows.append({"time_s": self.step_index * CONFIG["physics_dt"], "objects": state})

        def benchmark_evidence(self):
            return {"origin": "native_contact_filter", "rows": copy.deepcopy(self.rows)}

    return SupplyRackTask()
