"""Standard-runner adapter for the trajectory-evaluated contributed tasks.

``scripts/persona_task_runner.py`` drives any package whose ``isaac_task.py``
exposes ``PersonalizedTask``. This adapter records the same per-step state
history as ``record_episode.py`` (fixture travel, velocities,
native PhysX robot contacts, readiness) through the runner's optional
``before_step``/``record_step`` hooks, and scores it with the package's
trajectory evaluator. It never commands fixtures; only robot drive targets are
applied through ``apply_joint_targets``.

The integrity-checked evidence archives (hashes, unintended-contact audit,
video) are produced by ``record_episode.py``; this adapter gives the common
launcher, inspect/reference/capture modes and external ``--policy`` factories.
"""
from __future__ import annotations

import importlib.util
import copy
import json
import math
import os
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]


def load_logic(root):
    spec = importlib.util.spec_from_file_location(root.name + "_logic", root / "task_logic.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TrajectoryTask:
    def __init__(self, root, persona="A"):
        import omni.usd
        from isaacsim.core.experimental.prims import Articulation, RigidPrim
        from .contacts import ContactLedger

        self.root = Path(root).resolve()
        self.config = json.loads((self.root / "config/task.json").read_text())
        self.personas = json.loads((self.root / "config/personas.json").read_text())
        if persona not in self.personas:
            raise ValueError("Unknown persona " + str(persona))
        self.persona = persona
        self.fixtures = json.loads((self.root / "config/fixture_metadata.json").read_text())
        self.logic = load_logic(self.root)
        self.dt = float(self.config["physics_dt"])
        self.stage = omni.usd.get_context().get_stage()
        self.robot = Articulation("/World/Robot")
        self.bodies = {f["name"]: RigidPrim(f["body_path"]) for f in self.fixtures}
        self.paths = {f["body_path"]: f["name"] for f in self.fixtures}
        self.ledger = ContactLedger(list(self.paths))
        self.seed = int(os.environ.get("PERSONABENCH_SEED", "0"))
        self.cue_time = None
        if self.root.name == "portrait_shutter_timing":
            explicit = os.environ.get("PERSONABENCH_CUE_TIME")
            explicit_cue = float(explicit) if explicit is not None else None
            if explicit_cue is not None and (not math.isfinite(explicit_cue) or explicit_cue < 0):
                raise ValueError("PERSONABENCH_CUE_TIME must be finite and non-negative")
            no_cue = os.environ.get("PERSONABENCH_NO_CUE") == "1"
            if no_cue and explicit_cue is not None:
                raise ValueError("PERSONABENCH_NO_CUE and PERSONABENCH_CUE_TIME are mutually exclusive")
            if not no_cue:
                rng = np.random.default_rng(self.seed)
                self.cue_time = explicit_cue if explicit_cue is not None else float(rng.uniform(*self.config["readiness_delay_range_s"]))
        self.readiness = False
        self._lamp_updated = False
        material = self.stage.GetPrimAtPath("/World/Looks/red/Surface")
        self._initial_lamp_color = material.GetAttribute("inputs:diffuseColor").Get() if material else None
        if self.cue_time is not None and (not math.isfinite(self.cue_time) or self.cue_time < 0):
            raise ValueError("PERSONABENCH_CUE_TIME must be finite and non-negative")
        self.trace = []
        self.initial_state = None
        self.step_index = 0
        self.annotators = {}
        self.render_products = []
        self._camera_frames = {}
        self._camera_metadata = {}
        self._camera_frame_step = None
        self._camera_sequence = 0
        self.capture_diagnostics = {"captures": 0, "physics_steps_added_by_capture": 0,
                                    "dispatcher_advanced_every_capture": True}

    # ---- physics tensor readiness ---------------------------------------
    def _tensors_valid(self):
        return self.robot.is_physics_tensor_entity_valid() and all(
            body.is_physics_tensor_entity_valid() for body in self.bodies.values())

    def _ensure_tensors(self):
        """Initialize the experimental-prim tensor views before the first recorded sample.

        The views are created by a physics-step callback that runs inside the Kit app
        loop. The common runner refreshes rendering without pumping that loop, so pump
        it here during initialization (reset precedes record_step(0.0)); this never
        happens inside a recorded rollout.
        """
        if self._tensors_valid():
            return
        if self.trace:
            raise RuntimeError("Physics tensor views became invalid during a recorded rollout")
        # The simulation view is created by SimulationManager.initialize_physics(), which the
        # timeline-play warm start normally runs inside the app loop. The common runner steps
        # physics and renders without pumping that loop, so initialize explicitly here; the
        # call is a no-op once physics has warmed up.
        from isaacsim.core.simulation_manager import SimulationManager
        SimulationManager.initialize_physics()
        if self._tensors_valid():
            return
        import omni.kit.app
        for _ in range(5):
            omni.kit.app.get_app().update()
            if self._tensors_valid():
                return
        raise RuntimeError("Robot physics tensor entity is not valid; play the timeline before resetting the task")

    # ---- recording -------------------------------------------------------
    def _observe(self, time_s, contacts, phase):
        self._ensure_tensors()
        from .motion import as_numpy, read_joint_positions

        positions, velocities, cross_axis = {}, {}, {}
        for f in self.fixtures:
            name = f["name"]
            p, _ = self.bodies[name].get_world_poses()
            linear, _ = self.bodies[name].get_velocities()
            p = as_numpy(p)[0]
            linear = as_numpy(linear)[0]
            index = "XYZ".index(f["axis"])
            direction = f.get("direction", 1)
            delta = p - np.array(f["position"])
            positions[name] = float(direction * delta[index])
            velocities[name] = float(direction * linear[index])
            cross_axis[name] = float(np.linalg.norm(np.delete(delta, index)))
        return {"time_s": time_s, "positions_m": positions, "velocities_m_s": velocities,
                "robot_contacts": contacts, "readiness": self.readiness, "phase": phase,
                "cross_axis_error_m": cross_axis,
                "robot_joint_positions_rad": read_joint_positions(self.robot)}

    def _update_readiness(self):
        """Apply the external cue at the observation's simulation time."""
        t_before = self.step_index * self.dt
        self.readiness = self.cue_time is not None and t_before >= self.cue_time
        if self.readiness and not self._lamp_updated:
            from pxr import Gf
            material = self.stage.GetPrimAtPath("/World/Looks/red/Surface")
            if material:
                material.GetAttribute("inputs:diffuseColor").Set(Gf.Vec3f(.15, .85, .28))
            self._lamp_updated = True
            self._camera_frame_step = None

    def before_step(self, dt):
        """Runner hook: called before every physics step of the evaluated rollout."""
        self._update_readiness()
        self.ledger.begin_step(self.step_index, dt)

    def record_step(self, dt):
        """Runner hook: dt == 0 records the initial sample; otherwise one row per physics step."""
        if dt == 0:
            self.trace = [self._observe(0., {name: False for name in self.bodies}, "initial")]
            self.step_index = 0
            from .snapshot import physical_snapshot
            self.initial_state = {key: copy.deepcopy(self.trace[0][key]) for key in (
                "positions_m", "velocities_m_s", "robot_joint_positions_rad")}
            self.initial_state.update(physical_snapshot(self.robot, self.bodies, self.stage, self.readiness))
            return
        contacts = {name: path in self.ledger.contact_bodies for path, name in self.paths.items()}
        self.step_index += 1
        self.trace.append(self._observe(self.step_index * self.dt, contacts, "policy"))

    # ---- kit-compatible interface ---------------------------------------
    def reset(self, persona=None, reset_objects=True):
        if persona is not None:
            if persona not in self.personas:
                raise ValueError("Unknown persona " + str(persona))
            self.persona = persona
        self._ensure_tensors()
        home = np.zeros((1, len(self.robot.dof_names)), dtype=np.float32)
        self.robot.set_dof_positions(home)
        self.robot.set_dof_velocities(np.zeros_like(home))
        self.robot.set_dof_position_targets(home)
        if reset_objects:
            for f in self.fixtures:
                body = self.bodies[f["name"]]
                body.set_world_poses(positions=[list(f["position"])], orientations=[[1., 0., 0., 0.]])
                body.set_velocities(linear_velocities=[[0., 0., 0.]], angular_velocities=[[0., 0., 0.]])
        self.trace = []
        self.step_index = 0
        self.readiness = False
        self._lamp_updated = False
        self.initial_state = None
        material = self.stage.GetPrimAtPath("/World/Looks/red/Surface")
        if material and self._initial_lamp_color is not None:
            material.GetAttribute("inputs:diffuseColor").Set(self._initial_lamp_color)
        self._camera_frames.clear()
        self._camera_metadata.clear()
        self._camera_frame_step = None
        self._camera_sequence = 0
        self.capture_diagnostics = {"captures": 0, "physics_steps_added_by_capture": 0,
                                    "dispatcher_advanced_every_capture": True}

    def enable_cameras(self, cameras=("/World/Cameras/Overview",), resolution=(640, 400)):
        import omni.replicator.core as rep
        from pxr import UsdGeom
        names = [path.rsplit("/", 1)[-1].lower() for path in cameras]
        if len(names) != len(set(names)) or any(name in self.annotators for name in names):
            raise ValueError("Camera names must be unique")
        if any(not self.stage.GetPrimAtPath(path).IsA(UsdGeom.Camera) for path in cameras):
            raise ValueError("Each camera must be the full path of an existing USD Camera prim")
        if len(resolution) != 2 or min(resolution) < 1:
            raise ValueError("Camera resolution must contain two positive dimensions")
        rep.orchestrator.set_capture_on_play(False)
        for path in cameras:
            product = rep.create.render_product(path, tuple(resolution))
            annotator = rep.AnnotatorRegistry.get_annotator("rgb")
            annotator.attach(product)
            self.render_products.append(product)
            self.annotators[path.rsplit("/", 1)[-1].lower()] = annotator
        self._camera_frame_step = None

    def _capture_cameras(self):
        """Wait for fresh RGB with both the physics counter and clock guarded."""
        import carb
        import omni.graph.core as og
        import omni.replicator.core as rep
        from isaacsim.core.simulation_manager import SimulationManager
        from .motion import as_numpy
        dispatcher = og.get_node_by_path("/Render/PostProcess/SDGPipeline/PostProcessDispatcher")
        before_compute = dispatcher.get_compute_count() if dispatcher else None
        before_steps = SimulationManager.get_num_physics_steps()
        before_time = SimulationManager.get_simulation_time()
        settings = carb.settings.get_settings()
        playing = settings.get_as_bool("/app/player/playSimulations")
        try:
            settings.set_bool("/app/player/playSimulations", False)
            rep.orchestrator.step(rt_subframes=1, delta_time=0., pause_timeline=False, wait_for_render=True)
        finally:
            settings.set_bool("/app/player/playSimulations", playing)
        added = SimulationManager.get_num_physics_steps() - before_steps
        dispatcher = og.get_node_by_path("/Render/PostProcess/SDGPipeline/PostProcessDispatcher")
        advanced = bool(dispatcher and dispatcher.get_compute_count() > (before_compute or 0))
        self.capture_diagnostics["captures"] += 1
        self.capture_diagnostics["physics_steps_added_by_capture"] += added
        self.capture_diagnostics["dispatcher_advanced_every_capture"] &= advanced
        if added or abs(SimulationManager.get_simulation_time() - before_time) > 1e-9:
            raise RuntimeError("Camera observation unexpectedly advanced physics")
        if not advanced:
            raise RuntimeError("Camera observation did not evaluate a fresh render graph")
        self._camera_sequence += 1
        for name, annotator in self.annotators.items():
            data = as_numpy(annotator.get_data())
            if data.ndim != 3 or data.shape[2] < 3 or not data.size:
                raise RuntimeError("Camera observation has no RGB frame: " + name)
            self._camera_frames[name] = data[..., :3].astype(np.uint8).copy()
            self._camera_metadata[name] = {
                "frame_index": self._camera_sequence, "physics_step": self.step_index,
                "time_s": self.step_index * self.dt, "capture_source": "fresh_replicator_graph",
            }
        self._camera_frame_step = self.step_index

    def observations(self):
        from .motion import as_numpy

        self._update_readiness()
        current = self.trace[-1] if self.trace else self._observe(self.step_index * self.dt, {n: False for n in self.bodies}, "initial")
        obs = {"instruction": self.config["instruction"], "current_user": self.persona,
               "persona": self.personas[self.persona], "persona_preferences": self.personas[self.persona],
               "time_s": self.step_index * self.dt, "readiness": self.readiness,
               "positions_m": dict(current["positions_m"]), "velocities_m_s": dict(current["velocities_m_s"]),
               "robot_contacts": dict(current["robot_contacts"]),
               "fixtures": {name: {"travel_m": current["positions_m"][name], "velocity_m_s": current["velocities_m_s"][name],
                                   "robot_contact": current["robot_contacts"][name]} for name in self.bodies},
               "objects": {},
               "observation_source": "simulator_ground_truth; fixture travel from rigid-body poses, contacts from native PhysX reports"}
        obs["robot"] = {"joint_names": list(self.robot.dof_names),
                        "joint_positions_rad": as_numpy(self.robot.get_dof_positions())[0].tolist(),
                        "joint_velocities_rad_s": as_numpy(self.robot.get_dof_velocities())[0].tolist()}
        if self.annotators:
            if self._camera_frame_step != self.step_index:
                self._capture_cameras()
            obs["cameras"] = {name: frame.copy() for name, frame in self._camera_frames.items()}
            obs["camera_metadata"] = copy.deepcopy(self._camera_metadata)
        return obs

    def apply_joint_targets(self, targets):
        from .motion import apply_targets
        self._ensure_tensors()
        if not all(math.isfinite(float(v)) for v in targets.values()):
            raise ValueError("Joint targets must be finite")
        apply_targets(self.robot, targets)

    def score(self):
        other = "B" if self.persona == "A" else "A"
        evaluation = self.logic.evaluate(self.trace, self.persona, self.config)
        wrong = self.logic.evaluate(self.trace, other, self.config)
        result = {"success": evaluation["success"], "persona": self.persona,
                  "checks": dict(evaluation.get("checks", {})),
                  "metrics": dict(evaluation.get("metrics", {})),
                  "valid_trace": evaluation.get("valid_trace", False),
                  "wrong_persona_success": wrong["success"],
                  "external_readiness_time_s": self.cue_time, "seed": self.seed,
                  "trace_samples": len(self.trace),
                  "initial_state": copy.deepcopy(self.initial_state),
                  "camera_capture_diagnostics": dict(self.capture_diagnostics),
                  "evaluation_scope": "trajectory evaluator over the recorded state history; "
                                      "integrity-checked archives come from record_episode.py"}
        if "safe_withheld" in evaluation:
            result["safe_withheld"] = evaluation["safe_withheld"]
        result["checks"]["wrong_persona_fails"] = not wrong["success"]
        result["final_object_state"] = {"fixtures": self.trace[-1]["positions_m"] if self.trace else {}}
        return result
