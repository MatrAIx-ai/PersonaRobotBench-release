"""Physical speaker adapter: measured local button travel and native G1 contacts."""
from pathlib import Path
import copy
import json
import math

import numpy as np
from scipy.spatial.transform import Rotation

from stamp_press_operation._support.motion import as_numpy, apply_targets, read_joint_positions
from stamp_press_operation._support.contacts import ContactLedger
from stamp_press_operation._support.fixtures import PressReleaseSensor

ROOT = Path(__file__).resolve().parent


class PersonalizedTask:
    def __init__(self, persona="A"):
        import omni.usd
        from isaacsim.core.experimental.prims import Articulation, RigidPrim

        self.config = json.loads((ROOT / "config/task.json").read_text())
        self.criteria = json.loads((ROOT / "config/success_criteria.json").read_text())
        self.personas = json.loads((ROOT / "config/personas.json").read_text())
        if persona not in self.personas:
            raise ValueError("Unknown persona")
        self.persona = persona
        self.stage = omni.usd.get_context().get_stage()
        self.robot = Articulation("/World/Robot")
        self.speaker = RigidPrim("/World/Speaker/Body")
        self.fixtures = json.loads((ROOT / "config/fixture_metadata.json").read_text())
        self.bodies = {f["name"]: RigidPrim(f["body_path"]) for f in self.fixtures}
        self.paths = {f["body_path"]: f["name"] for f in self.fixtures}
        self.ledger = ContactLedger(list(self.paths))
        self.speaker_initial = np.array(self.config.get("speaker", {}).get("position", [.22, -.13, .525]))
        self.origins = {f["name"]: np.array(f["position"]) - self.speaker_initial for f in self.fixtures}
        self.trace, self.step_index = [], 0
        self.annotators, self.render_products = {}, []
        self.volume_percent = self.config["initial_volume_percent"]
        self.volume_events = []
        self.sensors = self._sensors()

    def _sensors(self):
        return {name: PressReleaseSensor(self.criteria["press_on_m"], self.criteria["release_m"],
                                        self.criteria["debounce_s"]) for name in self.bodies}

    def _ensure_tensors(self):
        if self.robot.is_physics_tensor_entity_valid() and self.speaker.is_physics_tensor_entity_valid():
            return
        from isaacsim.core.simulation_manager import SimulationManager
        import omni.kit.app
        SimulationManager.initialize_physics()
        for _ in range(5):
            if self.robot.is_physics_tensor_entity_valid() and self.speaker.is_physics_tensor_entity_valid():
                return
            if self.trace:
                raise RuntimeError("Physics views became invalid during the recorded episode")
            omni.kit.app.get_app().update()
        raise RuntimeError("Physics views not initialized")

    def reset(self, persona=None, reset_objects=True):
        if persona is not None:
            if persona not in self.personas:
                raise ValueError("Unknown persona")
            self.persona = persona
        self._ensure_tensors()
        home = np.zeros((1, len(self.robot.dof_names)), dtype=np.float32)
        self.robot.set_dof_positions(home)
        self.robot.set_dof_velocities(np.zeros_like(home))
        self.robot.set_dof_position_targets(home)
        if reset_objects:
            self.speaker.set_world_poses(positions=[self.speaker_initial.tolist()], orientations=[[1., 0., 0., 0.]])
            self.speaker.set_velocities(linear_velocities=[[0., 0., 0.]], angular_velocities=[[0., 0., 0.]])
            for f in self.fixtures:
                body = self.bodies[f["name"]]
                body.set_world_poses(positions=[f["position"]], orientations=[[1., 0., 0., 0.]])
                body.set_velocities(linear_velocities=[[0., 0., 0.]], angular_velocities=[[0., 0., 0.]])
        self.trace, self.step_index = [], 0
        self.volume_percent, self.volume_events = self.config["initial_volume_percent"], []
        self.sensors = self._sensors()
        from painter_speaker_volume.scene import set_volume_display
        set_volume_display(self.stage, self.volume_percent)

    def _observe(self, time_s, contacts, phase):
        self._ensure_tensors()
        sp, sq = self.speaker.get_world_poses()
        sv, sw = self.speaker.get_velocities()
        sp, sq, sv, sw = [as_numpy(x)[0] for x in (sp, sq, sv, sw)]
        rotation = Rotation.from_quat(sq[[1, 2, 3, 0]]).as_matrix()
        positions, velocities, cross_axis, world_states = {}, {}, {}, {}
        for f in self.fixtures:
            name, body = f["name"], self.bodies[f["name"]]
            p, q = body.get_world_poses()
            v, w = body.get_velocities()
            p, q, v, w = [as_numpy(x)[0] for x in (p, q, v, w)]
            delta = rotation.T @ (p - sp) - self.origins[name]
            relative_velocity = rotation.T @ (v - sv - np.cross(sw, p - sp))
            axis = "XYZ".index(f["axis"])
            direction = f.get("direction", 1)
            positions[name] = float(direction * delta[axis])
            velocities[name] = float(direction * relative_velocity[axis])
            cross_axis[name] = float(np.linalg.norm(np.delete(delta, axis)))
            world_states[name] = {"position_m": p.tolist(), "orientation_wxyz": q.tolist(),
                                  "linear_velocity_m_s": v.tolist(), "angular_velocity_rad_s": w.tolist()}
        return {"time_s": time_s, "positions_m": positions, "velocities_m_s": velocities,
                "robot_contacts": contacts, "cross_axis_error_m": cross_axis,
                "robot_joint_positions_rad": read_joint_positions(self.robot),
                "robot_joint_velocities_rad_s": dict(zip(self.robot.dof_names,
                    as_numpy(self.robot.get_dof_velocities())[0].tolist())),
                "speaker_position_m": sp.tolist(), "speaker_orientation_wxyz": sq.tolist(),
                "speaker_linear_velocity_m_s": sv.tolist(), "speaker_angular_velocity_rad_s": sw.tolist(),
                "fixture_world_states": world_states, "phase": phase}

    def before_step(self, dt):
        self.ledger.begin_step(self.step_index, dt)

    def record_step(self, dt, phase="policy", targets=None):
        if dt == 0:
            self.step_index = 0
            self.trace = [self._observe(0., {n: False for n in self.bodies}, "initial")]
            self.trace[0]["volume_percent_from_physical_switch"] = self.volume_percent
            return
        self.step_index += 1
        contacts = {name: path in self.ledger.contact_bodies for path, name in self.paths.items()}
        row = self._observe(self.step_index * self.config["physics_dt"], contacts, phase)
        row["joint_targets_rad"] = dict(targets or {})
        for name, sensor in self.sensors.items():
            event = sensor.update(row["time_s"], row["positions_m"][name])
            if event is not None and event["kind"] == "press":
                delta = self.config["step_percent"] * (1 if name == "volume_up" else -1)
                self.volume_percent = max(0, min(100, self.volume_percent + delta))
                self.volume_events.append(dict(event, button=name, volume_percent=self.volume_percent))
                from painter_speaker_volume.scene import set_volume_display
                set_volume_display(self.stage, self.volume_percent)
        row["volume_percent_from_physical_switch"] = self.volume_percent
        self.trace.append(row)

    def observations(self):
        current = self.trace[-1] if self.trace else self._observe(0., {n: False for n in self.bodies}, "initial")
        obs = copy.deepcopy(current)
        obs.update(instruction=self.config["instruction"], current_user=self.persona,
                   persona=self.personas[self.persona], persona_preferences=self.personas[self.persona],
                   objects={"speaker": {"position": current["speaker_position_m"]}},
                   robot={"joint_names": list(self.robot.dof_names),
                          "joint_positions_rad": as_numpy(self.robot.get_dof_positions())[0].tolist(),
                          "joint_velocities_rad_s": as_numpy(self.robot.get_dof_velocities())[0].tolist()},
                   observation_source="Measured housing-relative cap displacement and native PhysX robot contacts")
        if self.annotators:
            obs["cameras"] = self._capture_cameras()
        return obs

    def apply_joint_targets(self, targets):
        if not all(math.isfinite(float(v)) for v in targets.values()):
            raise ValueError("Targets must be finite")
        apply_targets(self.robot, targets)

    def score(self):
        from painter_speaker_volume.task_logic import evaluate
        criteria = json.loads((ROOT / "config/success_criteria.json").read_text())
        result = evaluate(self.trace, self.persona, criteria)
        result["wrong_persona_success"] = evaluate(self.trace, "B" if self.persona == "A" else "A", criteria)["success"]
        result["trace_samples"] = len(self.trace)
        result["final_object_state"] = self.trace[-1] if self.trace else {}
        return result

    def enable_cameras(self, cameras=("/World/Cameras/Overview",), resolution=(640, 400)):
        import omni.replicator.core as rep
        rep.orchestrator.set_capture_on_play(False)
        for path in cameras:
            product = rep.create.render_product(path, tuple(resolution))
            annotator = rep.AnnotatorRegistry.get_annotator("rgb")
            annotator.attach(product)
            self.render_products.append(product)
            self.annotators[path.rsplit("/", 1)[-1].lower()] = annotator

    def _capture_cameras(self):
        import carb
        import omni.replicator.core as rep
        from isaacsim.core.simulation_manager import SimulationManager
        settings = carb.settings.get_settings()
        key = "/app/player/playSimulations"
        old = settings.get_as_bool(key)
        count = SimulationManager.get_num_physics_steps()
        try:
            settings.set_bool(key, False)
            rep.orchestrator.step(rt_subframes=1, delta_time=0., pause_timeline=False, wait_for_render=True)
        finally:
            settings.set_bool(key, old)
        if SimulationManager.get_num_physics_steps() != count:
            raise RuntimeError("Camera observation advanced physics")
        return {name: np.asarray(annotator.get_data())[..., :3].astype(np.uint8).copy()
                for name, annotator in self.annotators.items()}

    def close(self):
        self.ledger.close()
        for annotator in self.annotators.values():
            annotator.detach()
        for product in self.render_products:
            product.destroy()
