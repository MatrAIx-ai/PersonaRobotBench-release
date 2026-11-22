"""Isaac Sim adapter for exact-state observations, joint actions, reset, and scoring."""
import math
import re
import numpy as np
from isaacsim.core.experimental.prims import Articulation, RigidPrim
from task_logic import CONFIG, initial_state, make_observation, evaluate, read_config
from beverage_selection.trajectory import evaluate_trace
from beverage_selection._support.contacts import ContactLedger
from beverage_selection._support.global_contacts import GlobalRobotContacts
import copy
import json
from pathlib import Path


def as_numpy(value):
    return value.numpy() if hasattr(value, "numpy") else np.asarray(value)


class PersonalizedTask:
    def __init__(self, persona="A"):
        make_observation(initial_state(), persona)
        import omni.usd
        from beverage_selection._support.scene_setup import configure_stage
        configure_stage(omni.usd.get_context().get_stage())
        self.persona = persona
        self.dt = CONFIG['physics_dt']
        self.stage = omni.usd.get_context().get_stage()
        self.annotators = {}
        self.render_products = []
        self._camera_frames = {}
        self._camera_metadata = {}
        self._camera_frame_step = None
        self._camera_sequence = 0
        self.capture_diagnostics = {'captures': 0, 'physics_steps_added_by_capture': 0, 'dispatcher_advanced_every_capture': True}
        self.trace = []
        self.phase = 'initial'
        self.step_index = 0
        self.ledger = ContactLedger([c['prim_path'] for c in CONFIG['objects'].values()])
        self.contact_audit = GlobalRobotContacts()
        self.robot = Articulation("/World/Robot")
        # Read-only views of every native link, for sampled geometric auditing.
        self.robot_links = RigidPrim(self.robot.link_paths[0], reset_xform_op_properties=False)
        self.objects = {
            name: RigidPrim(cfg["prim_path"], reset_xform_op_properties=True)
            for name, cfg in CONFIG["objects"].items()
        }

    def object_state(self):
        state = {}
        for name, prim in self.objects.items():
            position, orientation = prim.get_world_poses()
            state[name] = {
                "position": as_numpy(position)[0].tolist(),
                "orientation_wxyz": as_numpy(orientation)[0].tolist(),
            }
        return state

    def observations(self):
        obs = make_observation(self.object_state(), self.persona)
        obs["robot"] = {
            "joint_names": list(self.robot.dof_names),
            "joint_positions_rad": as_numpy(self.robot.get_dof_positions())[0].tolist(),
            "joint_velocities_rad_s": as_numpy(self.robot.get_dof_velocities())[0].tolist(),
        }
        obs['time_s'] = self.step_index * CONFIG['physics_dt']
        obs['native_contacts'] = copy.deepcopy(self.ledger.current)
        if hasattr(self, 'camera_frame'):
            obs['camera'] = {'rgb': self.camera_frame.copy(), 'source': 'Isaac Sim RTX',
                             'physics_step': self.camera_step, 'time_s': self.camera_step * CONFIG['physics_dt']}
        if self.annotators:
            if self._camera_frame_step != self.step_index:
                self._capture_cameras()
            obs['cameras'] = {name: frame.copy() for name, frame in self._camera_frames.items()}
            obs['camera_metadata'] = copy.deepcopy(self._camera_metadata)
        return obs

    def reset(self, persona=None, reset_objects=True):
        if persona is not None:
            make_observation(initial_state(), persona)
            self.persona = persona
        if reset_objects:
            for name, pose in initial_state().items():
                prim = self.objects[name]
                prim.set_world_poses(positions=[pose["position"]], orientations=[pose["orientation_wxyz"]])
                prim.set_velocities(linear_velocities=[[0, 0, 0]], angular_velocities=[[0, 0, 0]])
        home = read_config("robot.json")["home_joint_positions_rad"]
        values = np.zeros((1, len(self.robot.dof_names)), dtype=np.float32)
        for i, name in enumerate(self.robot.dof_names):
            for pattern, target in home.items():
                if re.fullmatch(pattern, name):
                    values[0, i] = target
        settings = json.loads((Path(__file__).resolve().parent/'config/physical_execution.json').read_text())
        for name, target in settings['idle_arm_home_rad'].items():
            values[0, list(self.robot.dof_names).index(name)] = target
        self.trace = []
        self.step_index = 0
        self._camera_frame_step = None
        self._camera_frames.clear()
        self._camera_metadata.clear()
        if hasattr(self, 'camera_frame'):
            del self.camera_frame
        self.robot.set_dof_positions(values)
        self.robot.set_dof_velocities(np.zeros_like(values))
        self.robot.set_dof_position_targets(values)

    def apply_joint_targets(self, targets):
        names = list(self.robot.dof_names)
        unknown = set(targets) - set(names)
        if unknown:
            raise ValueError("Unknown robot joints: " + str(sorted(unknown)))
        if not all(math.isfinite(float(value)) for value in targets.values()):
            raise ValueError("Joint targets must be finite")
        if targets:
            self.robot.set_dof_position_targets(
                [list(targets.values())], dof_indices=[names.index(name) for name in targets]
            )

    def geometric_score(self):
        state = self.object_state()
        result = evaluate(state, self.persona)
        stationary = True
        for prim in self.objects.values():
            linear, angular = prim.get_velocities()
            stationary &= bool(
                np.linalg.norm(as_numpy(linear)[0]) < 0.015
                and np.linalg.norm(as_numpy(angular)[0]) < 0.1
            )
        result["checks"]["objects_stationary"] = stationary
        result["success"] &= stationary
        result["final_object_state"] = state
        return result

    def before_step(self, dt):
        if abs(dt - CONFIG['physics_dt']) > 1e-9:
            raise ValueError('Beverage recording requires the configured physics timestep')
        self.ledger.begin_step(self.step_index, dt)
        self.contact_audit.begin(self.phase, self.step_index)

    def record_step(self, dt):
        if dt == 0:
            self.trace = []
            self.step_index = 0
        else:
            if not self.trace:
                raise RuntimeError('Record the initial sample before advancing physics')
            self.step_index += 1
        unexpected = []
        for event in self.contact_audit.current if dt else []:
            actors = event['actors']
            # Foot-ground contacts are legitimate; native fingers may touch bottles.
            floor_foot = ('/World/Floor' in actors and any(p.endswith('_ankle_roll_link') for p in actors))
            finger_bottle = (any(p.startswith('/World/Objects/') for p in actors)
                             and any('/left_hand/' in p or '/right_hand/' in p for p in actors))
            if not floor_foot and not finger_bottle:
                unexpected.append(copy.deepcopy(event))
        link_poses = None
        if self.step_index % 12 == 0:
            positions, orientations = self.robot_links.get_world_poses()
            link_poses = {path: {'position':pos.tolist(),'orientation_wxyz':rot.tolist()}
                          for path,pos,rot in zip(self.robot.link_paths[0],as_numpy(positions),as_numpy(orientations))}
        self.trace.append({
            'link_poses': link_poses,
            'time_s': self.step_index * CONFIG['physics_dt'], 'phase': self.phase,
            'objects': self.object_state(),
            'velocities': {n: [as_numpy(v)[0].tolist() for v in body.get_velocities()]
                           for n, body in self.objects.items()},
            'joints': dict(zip(self.robot.dof_names, as_numpy(self.robot.get_dof_positions())[0].tolist())),
            'joint_velocities_rad_s': as_numpy(self.robot.get_dof_velocities())[0].tolist(),
            'contacts': copy.deepcopy(self.ledger.current) if dt else {},
            'unexpected_contacts': unexpected,
        })

    def score(self):
        result = evaluate_trace(self.trace, self.persona)
        result['geometric_diagnostic'] = self.geometric_score()
        result['wrong_persona_success'] = evaluate_trace(self.trace, 'B' if self.persona == 'A' else 'A')['success']
        result['final_object_state'] = self.object_state()
        return result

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
        from beverage_selection._support.motion import as_numpy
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

