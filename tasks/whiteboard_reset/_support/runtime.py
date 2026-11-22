"""Isaac Sim 6 recorder and joint-action adapter, for the whiteboard reset package.

Every physics step must call begin_step(dt) then record_step(dt). Observations
and scoring do not advance time. This module has not been executed in Isaac.
"""
import copy
import importlib
import math
import re
import numpy as np
import omni.usd
from isaacsim.core.experimental.prims import Articulation, RigidPrim, XformPrim
from pxr import UsdGeom, UsdPhysics, Gf, PhysicsSchemaTools
from .scene_state import ContactMapper, MarkCoverage, geometry_dimensions, read_pose


def as_numpy(value):
    return value.numpy() if hasattr(value, 'numpy') else np.asarray(value)


class MeasuredTask:
    def __init__(self, folder, persona='A'):
        self.logic = importlib.import_module(folder + '.task_logic')
        self.config = self.logic.CONFIG
        if persona not in self.logic.PERSONAS:
            raise ValueError('Unknown persona')
        self.persona = persona
        self.stage = omni.usd.get_context().get_stage()
        self.robot = Articulation('/World/Robot')
        self.bindings = self.logic.read_config('runtime.json').get('measurements', {})
        self.bodies, self.reset_poses = {}, {}
        cache = UsdGeom.XformCache()
        for prim in self.stage.Traverse():
            path = str(prim.GetPath())
            if prim.HasAPI(UsdPhysics.RigidBodyAPI) and not path.startswith('/World/Robot'):
                self.bodies[path] = RigidPrim(path)
                matrix = cache.GetLocalToWorldTransform(prim)
                q = matrix.ExtractRotationQuat()
                self.reset_poses[path] = (list(matrix.ExtractTranslation()), [q.GetReal(), *q.GetImaginary()])
        self.objects = {}
        for name, cfg in self.config['objects'].items():
            path = self.bindings.get(name, {}).get('body', cfg['prim_path'])
            self.objects[name] = self.bodies[path] if path in self.bodies else XformPrim(path)
        self.mapper = ContactMapper(self.config)
        self.trace, self.contacts, self.elapsed = [], [], 0.
        self.coverage = MarkCoverage(self.config, self.logic.CRITERIA)
        self.dt = self.config.get('physics_dt', 1/120)
        from omni.physx import get_physx_simulation_interface
        self.contact_subscription = get_physx_simulation_interface().subscribe_contact_report_events(self._contact_report)

    def _contact_report(self, headers, data):
        from omni.physx.bindings._physx import ContactEventType
        for header in headers:
            if header.type == ContactEventType.CONTACT_LOST:
                continue
            paths = [str(PhysicsSchemaTools.intToSdfPath(value)) for value in (header.collider0, header.collider1)]
            for index in range(header.contact_data_offset, header.contact_data_offset + header.num_contact_data):
                contact = data[index]
                self.contacts.extend(self.mapper.convert(*paths, contact.position, contact.normal, contact.impulse, self.dt))

    def object_state(self):
        result = {}
        for name, view in self.objects.items():
            state = read_pose(view)
            binding = self.bindings.get(name)
            if binding:
                q = state['orientation_wxyz']
                rotation = Gf.Rotation(Gf.Quatd(q[0], Gf.Vec3d(*q[1:])))
                offset = rotation.TransformDir(Gf.Vec3d(*binding['offset']))
                state['position'] = [v + offset[i] for i, v in enumerate(state['position'])]
                # Landmark orientation is defined by its physical parent, not a policy flag.
            state['dimensions_m'] = geometry_dimensions(self.stage, self.config['objects'][name]['prim_path'])
            result[name] = state
        return result

    def observations(self):
        return {'instruction': self.config['instruction'], 'current_user': self.persona,
                'persona': copy.deepcopy(self.logic.PERSONAS[self.persona]), 'objects': self.object_state(),
                'mark_opacity': copy.deepcopy(self.coverage.values),
                'robot': {'joint_names': list(self.robot.dof_names),
                          'joint_positions_rad': as_numpy(self.robot.get_dof_positions())[0].tolist(),
                          'joint_velocities_rad_s': as_numpy(self.robot.get_dof_velocities())[0].tolist()}}

    def reset(self, persona=None, reset_objects=True):
        if persona is not None:
            if persona not in self.logic.PERSONAS:
                raise ValueError('Unknown persona')
            self.persona = persona
        if not reset_objects:
            raise ValueError('Scored episodes require the common initial scene')
        for path, (position, orientation) in self.reset_poses.items():
            body = self.bodies[path]
            body.set_world_poses(positions=[position], orientations=[orientation])
            body.set_velocities(linear_velocities=[[0, 0, 0]], angular_velocities=[[0, 0, 0]])
        home = self.logic.read_config('robot.json')['home_joint_positions_rad']
        values = np.zeros((1, len(self.robot.dof_names)), dtype=np.float32)
        for i, name in enumerate(self.robot.dof_names):
            for pattern, value in home.items():
                if re.fullmatch(pattern, name):
                    values[0, i] = value
        self.robot.set_dof_positions(values)
        self.robot.set_dof_velocities(np.zeros_like(values))
        self.robot.set_dof_position_targets(values)
        self.trace, self.contacts, self.elapsed = [], [], 0.
        self.coverage = MarkCoverage(self.config, self.logic.CRITERIA)
        self._display_marks()
        self.record_step(0.)

    def begin_step(self, dt):
        if not math.isfinite(dt) or not 0 < dt <= self.logic.CRITERIA['max_sample_gap_s']:
            raise ValueError('Invalid physics timestep')
        self.dt = dt
        self.contacts = []  # no stale contact forces after release

    def record_step(self, dt):
        if not math.isfinite(dt) or dt < 0 or (self.trace and dt == 0):
            raise ValueError('Invalid sample time')
        self.elapsed += dt
        objects = self.object_state()
        sample = {'time_s': self.elapsed, 'objects': objects, 'contacts': copy.deepcopy(self.contacts)}
        sample['opacity'] = self.coverage.update(objects, self.contacts)
        self._display_marks()
        self.trace.append(sample)

    def _display_marks(self):
        for name, values in self.coverage.values.items():
            for i, value in enumerate(values):
                prim = self.stage.GetPrimAtPath(f'/World/Marks/{name}/cell_{i}/Shape')
                UsdGeom.Gprim(prim).CreateDisplayOpacityAttr([value])
                image = UsdGeom.Imageable(prim)
                image.MakeVisible() if value else image.MakeInvisible()

    def apply_joint_targets(self, targets):
        names = list(self.robot.dof_names)
        if set(targets) - set(names):
            raise ValueError('Unknown robot joints')
        if not all(math.isfinite(float(value)) for value in targets.values()):
            raise ValueError('Joint targets must be finite')
        if targets:
            self.robot.set_dof_position_targets([list(targets.values())], dof_indices=[names.index(n) for n in targets])

    def score(self):
        result = self.logic.evaluate(self.trace, self.persona)
        result.update(final_object_state=self.object_state(), trajectory=copy.deepcopy(self.trace),
                      trajectory_samples=len(self.trace))
        return result

    def close(self):
        self.contact_subscription = None
