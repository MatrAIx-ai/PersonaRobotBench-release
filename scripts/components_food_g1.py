"""Experimental native-G1 mounted peeler, preserving the existing food checker.

This uses the authored food fixture, not recovered human tool geometry. The
Cartesian actuator is removed. A rigid palm/tool mount and native G1 joint
drives provide all post-reset tool motion. Source recordings are never loaded
or changed. Admission to the unified runner requires new physical controls.
"""
from __future__ import annotations

import copy
import argparse
import functools
import math
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

import components_food as food
from components_g1_mounted_tool import PALM, plan_joint_path

SCOPE = 'AUTHORED_FIXED_BASE_G1_RIGID_PALM_PEELER_COARSE_BREAKABLE_MATERIAL'
_original_build = food.build_scene
_original_environment = food.FoodEnvironment


def build_scene(stage, clip, out, *, mount_offset_m=.05, mount_offset_vector_m=None,
                clear_workholding=False, retract_clearance_m=0., peel_radial_offset_m=0.,
                velocity_feedforward=False, control_horizon_s=0., control_prehold_s=None,
                native_episode_budget_s=300., solver_iterations=None,
                control_targets=(), **options):
    """Replace the actuator; optional authored jig repairs preserve food/bonds."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics
    from interaction_geometry import joint_graph, forward_kinematics, palm_ik, author_pose

    if clip not in food.PEELING_CLIPS:
        raise ValueError('G1 food candidate currently supports peeling only')
    if not math.isfinite(retract_clearance_m) or not 0. <= retract_clearance_m <= .06:
        raise ValueError('Invalid authored radial retract clearance')
    if not math.isfinite(peel_radial_offset_m) or not 0. <= peel_radial_offset_m <= .004:
        raise ValueError('Invalid authored blade/core clearance offset')
    if not math.isfinite(control_horizon_s) or control_horizon_s < 0:
        raise ValueError('Invalid auxiliary control horizon')
    if control_prehold_s is not None and (not math.isfinite(control_prehold_s) or control_prehold_s <= 0):
        raise ValueError('Invalid auxiliary reference prehold')
    if not math.isfinite(native_episode_budget_s) or not 0 < native_episode_budget_s <= 600:
        raise ValueError('Native episode budget must lie in (0,600] seconds')
    if solver_iterations is not None and (len(solver_iterations) != 2 or
            any(type(v) is not int or not 1 <= v <= 255 for v in solver_iterations)):
        raise ValueError('Native solver requires two integer iteration counts in [1,255]')
    legal_targets = {f'peel_strip_{i:02d}' for i in range(food.peel_geometry(clip)['count'])}
    if len(set(control_targets)) != len(control_targets) or not set(control_targets) <= legal_targets:
        raise ValueError('Invalid or duplicate auxiliary control targets')
    spec, center = _original_build(stage, clip, out, **options)
    if clear_workholding:
        # The legacy end bracket begins inside the commanded blade exit path.
        # Keep the same clamped core/bonds and move only this authored support
        # behind the exit, with a narrow, collidable central shaft to the core.
        # A shaft inside the core radius leaves the circumferential skin path free.
        from build_missing_task_models import rod
        geometry, path = food.peel_geometry(clip), food.peel_path(clip)
        clamp = stage.GetPrimAtPath('/World/Workholding/clamp')
        old_position = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(clamp).ExtractTranslation())
        new_position = center + [0., path['end_y']+.055, -.06]
        UsdGeom.Xformable(clamp).MakeMatrixXform().Set(Gf.Matrix4d().SetTranslate(Gf.Vec3d(*new_position)))
        shaft_start = center + [0., geometry['half_length'], 0.]
        shaft_end = center + [0., path['end_y']+.055, 0.]
        shaft = rod(stage, '/World/Workholding/clamp/core_shaft', shaft_start-new_position,
                    shaft_end-new_position, .008, (.35, .4, .45), collision=True)
        # Scale along the cylinder's local axis before rotating into world Y.
        shaft.SetXformOpOrder(sorted(shaft.GetOrderedXformOps(), key=lambda op:
            0 if op.GetOpType() == UsdGeom.XformOp.TypeTranslate else
            2 if op.GetOpType() == UsdGeom.XformOp.TypeScale else 1))
        spec['native_workholding_repair'] = dict(
            original_bracket_position_m=old_position.tolist(), bracket_position_m=new_position.tolist(),
            blade_path_end_y_m=float(center[1]+path['end_y']),
            bracket_front_y_m=float(new_position[1]-.035/2), shaft_radius_m=.008,
            shaft_start_m=shaft_start.tolist(), shaft_end_m=shaft_end.tolist(),
            core_fixed_joint_unchanged=True, food_geometry_and_bond_thresholds_unchanged=True,
            scope='Authored end-face jig clearance repair; not reconstructed source workholding')
    stage.GetPrimAtPath('/World/Robot').SetActive(True)
    # Authored robot placement, independent of the immutable human recording.
    # The bench/food/material and all their thresholds remain unchanged.
    translation = np.array([.30, -.20, 0.])
    robot = stage.GetPrimAtPath('/World/Robot')
    transform = UsdGeom.XformCache().GetLocalToWorldTransform(robot)
    transform.SetTranslateOnly(transform.ExtractTranslation()+Gf.Vec3d(*translation))
    UsdGeom.Xformable(robot).MakeMatrixXform().Set(transform)
    anchor = UsdPhysics.FixedJoint(stage.GetPrimAtPath('/World/Robot/TaskBaseAnchor'))
    if solver_iterations is not None:
        # Author before World/physics creation. A live USD setter/readback alone
        # does not establish that PhysX has adopted new solver iterations.
        root = anchor.GetPrim()
        if not root.HasAPI(UsdPhysics.ArticulationRootAPI):
            raise ValueError('Expected native G1 articulation root at base anchor')
        root.AddAppliedSchema('PhysxArticulationAPI')
        for name, value in zip(('solverPositionIterationCount', 'solverVelocityIterationCount'), solver_iterations):
            root.CreateAttribute('physxArticulation:'+name, Sdf.ValueTypeNames.Int).Set(value)
    anchor.CreateLocalPos0Attr(Gf.Vec3f(*(np.asarray(anchor.GetLocalPos0Attr().Get())+translation)))
    # Remove every fixture DOF and its anchor; retain the same physical blade.
    for child in list(stage.GetPrimAtPath('/World/ToolRobot').GetChildren()):
        if child.GetName() != 'wrist':
            stage.RemovePrim(child.GetPath())
    stage.RemovePrim('/World/ToolRobot/wrist/motor')
    tool = stage.GetPrimAtPath('/World/ToolRobot/wrist')
    if not tool or tool.HasAPI(UsdPhysics.ArticulationRootAPI):
        raise ValueError('Invalid retained tool body')
    q = dict(spec['initial_joint_positions_rad'])
    graph = joint_graph(stage)
    initial = forward_kinematics(*graph, q)[PALM]
    tool_start = center + food.ROBOT_HOME[:3]
    if not .03 <= mount_offset_m <= .3:
        raise ValueError('Authored native tool offset outside candidate range')
    offset = np.asarray([mount_offset_m, 0., 0.] if mount_offset_vector_m is None
                        else mount_offset_vector_m, dtype=float)
    if offset.shape != (3,) or not np.isfinite(offset).all() or not .03 <= np.linalg.norm(offset) <= .35:
        raise ValueError('Invalid authored tool mount vector')
    fitted, error = palm_ik(stage, q, 'left', tool_start-offset,
                            Rotation.from_euler('y', -.8).as_matrix() @ initial[:3, :3],
                            graph, movable_waist=True)
    if error['position_m'] > .005 or error['rotation_rad'] > .03:
        raise RuntimeError('Initial native G1 mounted-peeler IK failed: '+str(error))
    right_path = '/World/Robot/right_hand/right_hand_palm_link'
    right_rotation = forward_kinematics(*graph, fitted)[right_path][:3, :3]
    # Numerical initialization only: the lower pose is never authored or run.
    fitted, _ = palm_ik(stage, fitted, 'right', np.array([.35, -.65, 1.05]),
                       right_rotation, graph, movable_waist=False)
    right_park = np.array([.40, -.55, 1.15])
    fitted, park_error = palm_ik(stage, fitted, 'right', right_park, right_rotation,
                                graph, movable_waist=False)
    if park_error['position_m'] > .005 or park_error['rotation_rad'] > .03:
        raise RuntimeError('Initial idle-arm park IK failed: '+str(park_error))
    poses = forward_kinematics(*graph, fitted)
    author_pose(stage, poses)
    for prim in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot')):
        if prim.IsA(UsdPhysics.RevoluteJoint):
            drive = UsdPhysics.DriveAPI.Get(prim, 'angular')
            drive.CreateTargetPositionAttr(math.degrees(fitted[prim.GetName()]))
            prim.CreateAttribute('state:angular:physics:position', Sdf.ValueTypeNames.Float).Set(
                math.degrees(fitted[prim.GetName()]))
    palm = poses[PALM]
    local = palm[:3, :3].T @ (tool_start-palm[:3, 3])
    local_rotation = palm[:3, :3].T
    quat = Rotation.from_matrix(local_rotation).as_quat()
    mount = UsdPhysics.FixedJoint.Define(stage, '/World/FoodToolMount')
    mount.CreateBody0Rel().SetTargets([PALM])
    mount.CreateBody1Rel().SetTargets([tool.GetPath()])
    mount.CreateLocalPos0Attr(Gf.Vec3f(*local))
    mount.CreateLocalRot0Attr(Gf.Quatf(float(quat[3]), Gf.Vec3f(*quat[:3])))
    mount.CreateExcludeFromArticulationAttr(False)
    # Show the authored attachment explicitly; it is not scored as a grasp.
    from build_missing_task_models import rod
    rod(stage, '/World/ToolRobot/wrist/mount', -offset, np.zeros(3), .006,
        (.3, .35, .4), collision=False)
    # Independent collider-pair reports distinguish blade contact from an
    # accidental native hand/food contact. This changes observation only.
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            prim.AddAppliedSchema('PhysxContactReportAPI')
            prim.CreateAttribute('physxContactReport:threshold', Sdf.ValueTypeNames.Float).Set(0.)
    spec.update(scope=SCOPE, robot_embodiment='native_43dof_fixed_base_G1',
        tool_attachment='Physical fixed joint from left palm to retained peeler; no grasp/acquisition claim',
        g1_controller=dict(initial_joint_positions_rad=fitted,
            mount_position_palm=local.tolist(), mount_rotation_palm=local_rotation.tolist(),
            initial_ik_error=error, tool_body='/World/ToolRobot/wrist',
            native_limits_and_drive_efforts_preserved=True,
            authored_robot_translation_m=translation.tolist(),
            authored_palm_mount_pitch_bias_rad=-.8,
            authored_mount_offset_world_m=offset.tolist(),
            authored_right_palm_park_m=right_park.tolist(), right_park_ik_error=park_error,
            authored_radial_retract_clearance_m=retract_clearance_m,
            authored_peel_radial_offset_m=peel_radial_offset_m,
            velocity_feedforward=bool(velocity_feedforward),
            auxiliary_control_horizon_s=control_horizon_s,
            auxiliary_reference_prehold_s=control_prehold_s,
            auxiliary_control_targets=list(control_targets),
            native_solver_override_before_physics=solver_iterations,
            auxiliary_air_control_x_translation_m=-.16,
            native_episode_sim_budget_s=native_episode_budget_s,
            source_motion_loaded=False, original_checker_unchanged=True))
    stage.GetRootLayer().Save()
    stage.Flatten().Export(str(Path(out)/'initial_flattened.usda'))
    food.write_json(Path(out)/'scene.json', spec)
    return spec, center


class FoodG1Environment(_original_environment):
    """Existing material/action semantics with native measured robot actuation."""

    def auxiliary_control_targets(self, targets):
        """Bound an explicitly authored diagnostic; never hide remaining food."""
        selected = self.spec['g1_controller'].get('auxiliary_control_targets', [])
        if not selected:
            return targets
        if self.args.mode not in ('reference', 'wrong-persona'):
            raise ValueError('Diagnostic target subset cannot modify model execution')
        if not set(selected) <= set(targets):
            raise ValueError('Auxiliary target missing from actual remaining food')
        return [target for target in targets if target in selected]

    def __init__(self, args, app, stage, spec, center, telemetry=None):
        import omni.physx
        from omni.physx.bindings._physx import SimulationEvent
        from pxr import PhysicsSchemaTools, Usd, UsdPhysics
        from isaacsim.core.api import World
        from isaacsim.core.prims import Articulation, RigidPrim
        from interaction_geometry import joint_graph

        self.args, self.app, self.stage, self.spec, self.center = args, app, stage, spec, center
        self.telemetry = telemetry
        self.dt, self.time, self.counter = 1/480, 0., 0
        self.trace, self.frames, self.events, self.break_events = [], [], [], []
        self.broken, self.label = set(), 'reset'
        self.persona_hold_s = self.stationary_hold_run_s = self.peak_tool_contact_N = 0.
        self.last_measured_joints = self.first_contact_time = None
        self.last_tool_pose = None
        self.actions_processed, self.g1_paths = [], []
        self.raw_contact_pairs = {}
        self.contact_report_error = None
        self.mount_break_event = None
        self.world = World(physics_dt=self.dt, rendering_dt=self.dt,
                           physics_prim_path='/World/Physics', device='cpu')
        self.robot = self.world.scene.add(Articulation('/World/Robot', name='g1'))
        self.tool = self.world.scene.add(RigidPrim('/World/ToolRobot/wrist', name='peeler',
                                                   reset_xform_properties=False))
        self.names = [n for n in spec['objects'] if n not in ('knife', 'cutting_board')]
        self.body = self.world.scene.add(RigidPrim(
            [spec['objects'][n]['path'] for n in self.names], name='food',
            reset_xform_properties=False, track_contact_forces=True,
            contact_filter_prim_paths_expr=[['/World/ToolRobot/wrist'] for _ in self.names],
            max_contact_count=16384))
        robot_paths = [str(p.GetPath()) for p in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot'))
                       if p.HasAPI(UsdPhysics.RigidBodyAPI)]
        self.obstacle_paths = [spec['objects'][n]['path'] for n in self.names]
        self.obstacle_paths += [p for p in ('/World/Objects/cutting_board',
            '/World/Supports/workbench', '/World/Workholding/clamp')
            if stage.GetPrimAtPath(p) and stage.GetPrimAtPath(p).HasAPI(UsdPhysics.RigidBodyAPI)]
        self.robot_bodies = self.world.scene.add(RigidPrim(robot_paths, name='g1_readbacks',
            reset_xform_properties=False, track_contact_forces=True,
            contact_filter_prim_paths_expr=[self.obstacle_paths for _ in robot_paths],
            max_contact_count=32768))
        self.robot_body_paths = robot_paths
        self.unintended_contact_peak_N = 0.
        self.unintended_contact_peak_pair = None

        def on_event(event):
            if event.type == int(SimulationEvent.JOINT_BREAK):
                path = str(PhysicsSchemaTools.decodeSdfPath(*event.payload['jointPath']))
                if path == '/World/FoodToolMount':
                    # Exceptions raised inside the PhysX callback may be
                    # swallowed by the event dispatcher. Abort on the owning
                    # simulation thread immediately after fetch_results.
                    self.mount_break_event = dict(t=self.time, path=path, phase=self.label)
                    return
                self.broken.add(path)
                entry = dict(t=self.time, path=path, phase=self.label,
                    source='PhysX_JOINT_BREAK_event',
                    measured_tool_position_m=self.tool.get_world_poses()[0][0].tolist())
                self.break_events.append(entry)
                if self.telemetry:
                    self.telemetry.write(dict(kind='joint_break', event=entry))
                if self.first_contact_time is None:
                    self.first_contact_time = self.time

        self.subscription = omni.physx.get_physx_interface().get_simulation_event_stream_v2().create_subscription_to_pop(on_event)
        def on_contacts(headers, data):
            try:
                for header in headers:
                    pair = tuple(sorted(str(PhysicsSchemaTools.intToSdfPath(value))
                                        for value in (header.collider0, header.collider1)))
                    if not any(path.startswith(('/World/Robot/', '/World/ToolRobot/')) for path in pair):
                        continue
                    if not any(path.startswith(('/World/Objects/', '/World/Supports/', '/World/Workholding/')) for path in pair):
                        continue
                    contacts = data[header.contact_data_offset:header.contact_data_offset+header.num_contact_data]
                    if len(contacts) == 0:
                        continue
                    force = sum(float(np.linalg.norm(contact.impulse)) for contact in contacts)/self.dt
                    if not math.isfinite(force):
                        raise ValueError('Nonfinite raw PhysX contact impulse')
                    record = self.raw_contact_pairs.setdefault('|'.join(pair), dict(
                        colliders=list(pair), samples=0, peak_force_N=0., impulse_sum_Ns=0.,
                        first_time_s=self.time, last_time_s=self.time))
                    record['samples'] += 1
                    record['peak_force_N'] = max(record['peak_force_N'], force)
                    record['impulse_sum_Ns'] += force*self.dt
                    record['last_time_s'] = self.time
                    if self.telemetry:
                        self.telemetry.write(dict(kind='native_contact_report', t=self.time,
                            phase=self.label, colliders=list(pair), force_N=force,
                            contact_points=len(contacts)))
            except Exception as exc:
                self.contact_report_error = repr(exc)
        self.world.reset()
        self.joint_names = list(self.robot.dof_names)
        if len(self.joint_names) != 43:
            raise ValueError('Expected complete native 43-DOF G1')
        if self.telemetry is not None:
            self.telemetry.bind_native_joints(self.joint_names)
        self.contact_subscription = omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(on_contacts)
        self.graph = joint_graph(stage)
        binding = spec['g1_controller']
        self.mount_position = np.asarray(binding['mount_position_palm'])
        self.mount_rotation = np.asarray(binding['mount_rotation_palm'])
        q = np.array([binding['initial_joint_positions_rad'][n] for n in self.joint_names])
        # Initialization only. Never reset a pose after this point.
        self.robot.set_joint_positions(q[None])
        self.robot.set_joint_velocities(np.zeros_like(q)[None])
        self.robot.set_joint_position_targets(q[None])
        self.command = food.ROBOT_HOME.copy()
        self.sim = omni.physx.get_physx_simulation_interface()
        self.label = 'initial_settle'
        for _ in range(round(.8/self.dt)):
            self.advance_native(q)
        self.initial = copy.deepcopy(self.frames[-1])
        self.initial_broken = list(self.broken)

    def measured_tool_coordinates(self):
        position, quaternion = self.tool.get_world_poses()
        q = quaternion[0]
        matrix = Rotation.from_quat([*q[1:], q[0]]).as_matrix()
        angle = math.atan2(matrix[0, 2], matrix[0, 0])
        return np.r_[position[0]-self.center, angle]

    def advance_native(self, target, velocity=None):
        commanded = np.asarray(target, np.float32)
        commanded_velocity = np.zeros_like(commanded) if velocity is None else np.asarray(velocity, np.float32)
        if (commanded.shape != (43,) or commanded_velocity.shape != (43,)
                or not np.isfinite(np.r_[commanded, commanded_velocity]).all()
                or np.max(np.abs(commanded_velocity)) > .450001):
            raise ValueError('Invalid native joint position/velocity target')
        self.robot.set_joint_position_targets(commanded[None])
        if self.spec['g1_controller'].get('velocity_feedforward'):
            self.robot.set_joint_velocity_targets(commanded_velocity[None])
            accepted = self.robot.get_applied_actions()
            if (accepted is None or not np.array_equal(np.asarray(accepted.joint_positions), commanded[None])
                    or not np.array_equal(np.asarray(accepted.joint_velocities), commanded_velocity[None])):
                raise RuntimeError('Native position/velocity target readback differs from issued command')
        self.sim.simulate(self.dt, self.time)
        self.sim.fetch_results()
        self.check_native_observation()
        self.time += self.dt
        self.counter += 1
        force = np.linalg.norm(np.asarray(self.body.get_contact_force_matrix(dt=self.dt)), axis=-1)
        if not np.isfinite(force).all():
            raise RuntimeError('Nonfinite native tool/food contact measurement')
        peak = float(force.max())
        self.peak_tool_contact_N = max(self.peak_tool_contact_N, peak)
        contacts = np.linalg.norm(self.robot_bodies.get_contact_force_matrix(dt=self.dt), axis=-1)
        pair = np.unravel_index(int(contacts.argmax()), contacts.shape)
        if not np.isfinite(contacts).all():
            raise RuntimeError('Nonfinite native robot/environment contact measurement')
        if float(contacts[pair]) > self.unintended_contact_peak_N:
            self.unintended_contact_peak_N = float(contacts[pair])
            self.unintended_contact_peak_pair = [self.robot_body_paths[pair[0]], self.obstacle_paths[pair[1]]]
        self.record_native_step(peak, contacts, pair, commanded, commanded_velocity)

    def check_native_observation(self):
        if self.mount_break_event is not None:
            raise RuntimeError('Native palm/tool attachment broke: '+str(self.mount_break_event))
        if self.contact_report_error:
            raise RuntimeError('Native contact observation failed: '+self.contact_report_error)

    def record_native_step(self, peak, contacts, pair, commanded, commanded_velocity):
        if peak > .01 and self.label != 'initial_settle' and self.first_contact_time is None:
            self.first_contact_time = self.time
        measured = self.measured_tool_coordinates()
        position, quaternion = self.tool.get_world_poses()
        from food_fullrate_trace import tool_motion_rates
        rates = (tool_motion_rates(*self.last_tool_pose, position[0], quaternion[0], self.dt)
                 if self.last_tool_pose is not None else (math.inf, math.inf))
        stable = rates[0] < .001 and rates[1] < .01
        if self.label == 'hold' and self.first_contact_time is None and stable:
            self.stationary_hold_run_s += self.dt
            self.persona_hold_s = max(self.persona_hold_s, self.stationary_hold_run_s)
        else:
            self.stationary_hold_run_s = 0.
        self.last_measured_joints = measured.copy()
        self.last_tool_pose = (position[0].copy(), quaternion[0].copy())
        if self.telemetry:
            joints = self.robot.get_joint_positions()[0]
            self.telemetry.write(dict(kind='step', step=self.counter, t=self.time,
                phase=self.label, joints=joints.tolist(), joint_dtype=str(joints.dtype),
                commanded_joint_positions_rad=commanded.tolist(),
                commanded_joint_velocities_rad_s=commanded_velocity.tolist(),
                native_target_readback_verified=bool(self.spec['g1_controller'].get('velocity_feedforward')),
                tool_position_m=position[0].tolist(), tool_quaternion_wxyz=quaternion[0].tolist(),
                robot_obstacle_peak_N=float(contacts[pair]),
                robot_obstacle_peak_pair=[self.robot_body_paths[pair[0]], self.obstacle_paths[pair[1]]],
                measured_tool_coordinates=measured.tolist(), contact_peak_N=peak))
        if self.counter % 8 == 0:
            self.sample()

    def sample(self):
        row = super().sample()
        row['measured_tool_coordinates'] = self.measured_tool_coordinates().tolist()
        row['joint_units'] = ['rad']*len(self.joint_names)
        positions, quaternions = self.robot_bodies.get_world_poses()
        row['native_body_paths'] = self.robot_body_paths
        row['native_body_positions_m'] = positions.tolist()
        row['native_body_quaternions_wxyz'] = quaternions.tolist()
        tool_position, tool_quaternion = self.tool.get_world_poses()
        row['native_tool_position_m'] = tool_position[0].tolist()
        row['native_tool_quaternion_wxyz'] = tool_quaternion[0].tolist()
        return row

    def move(self, q, seconds, label):
        target = np.asarray(q, float)
        if target.shape != (4,) or not np.isfinite(target).all() or not math.isfinite(seconds) or seconds <= 0:
            raise ValueError('Invalid native mounted-peeler command')
        target = target.copy()
        settings = self.spec['g1_controller']
        offset = settings.get('authored_peel_radial_offset_m', 0.)
        if offset and (label.startswith(('peel_align_', 'peel_contact_')) or label == 'peel_retract'):
            radius = float(np.linalg.norm(target[[0, 2]]))
            original_radius = food.peel_geometry(self.args.clip)['strip_radius']
            # Some callers pass the already mapped command during retraction.
            # Apply the offset exactly once, without moving the food or skin.
            if math.isclose(radius, original_radius, abs_tol=1e-9):
                target[[0, 2]] *= (radius+offset)/radius
        if label == 'wrong_action_air_sweep':
            # The legacy Cartesian negative is outside the native arm workspace.
            # Move the authored air sweep into reach, still above/away from food.
            # No model skill can request this engineering-control-only label.
            if self.args.mode != 'wrong-action':
                raise ValueError('Auxiliary air sweep is not a model action')
            target[0] += settings['auxiliary_air_control_x_translation_m']
        if label == 'hold' and self.args.mode == 'reference' and settings.get('auxiliary_reference_prehold_s'):
            seconds = max(seconds, settings['auxiliary_reference_prehold_s'])
        if label == 'completion_window' and settings.get('auxiliary_control_horizon_s'):
            if self.args.mode == 'astra':
                raise ValueError('Auxiliary control horizon cannot modify model execution')
            seconds = max(seconds, settings['auxiliary_control_horizon_s']-self.time)
        clearance = settings.get('authored_radial_retract_clearance_m', 0.)
        if clearance and label == 'peel_retract' and self.label.startswith('peel_contact_'):
            # Withdraw away from the skin before travelling back past the end
            # face and shaft. This changes an explicitly authored robot skill,
            # never an archived human/source trajectory or task threshold.
            radial = self.command[[0, 2]]
            radius = float(np.linalg.norm(radial))
            if radius <= 0:
                raise ValueError('Missing radial peeling direction')
            outside = self.command.copy()
            outside[[0, 2]] += clearance*radial/radius
            self.move_direct(outside, seconds/3, 'peel_retract_lift')
            outside[1] = target[1]
            self.move_direct(outside, seconds/3, 'peel_retract_outside')
            self.move_direct(target, seconds/3, label)
            return
        self.move_direct(target, seconds, label)

    def move_direct(self, q, seconds, label):
        target = np.asarray(q, float)
        if target.shape != (4,) or not np.isfinite(target).all() or not math.isfinite(seconds) or seconds <= 0:
            raise ValueError('Invalid native mounted-peeler command')
        # A cuboid blade is invariant under a half turn about its local Y axis.
        # This controller symmetry is specific to the retained coarse collider;
        # it is not a claim about directional cutting by a real human peeler.
        blade_angle = (float(target[3])+math.pi/2) % math.pi-math.pi/2
        keys, minimum_duration, errors = plan_joint_path(self.stage, self.joint_names,
            self.robot.get_joint_positions()[0], self.center+target[:3], 0.,
            self.mount_position, self.mount_rotation, self.graph,
            target_rotation=Rotation.from_euler('y', blade_angle).as_matrix())
        duration = max(seconds, minimum_duration)
        self.label = label
        self.g1_paths.append(dict(phase=label, start_time_s=self.time,
            requested_duration_s=seconds, native_duration_s=duration,
            target_tool_position_m=(self.center+target[:3]).tolist(),
            requested_blade_angle_rad=float(target[3]), equivalent_cuboid_angle_rad=blade_angle,
            native_joint_rate_bound_rad_s=.45, ik_errors=errors,
            velocity_feedforward=bool(self.spec['g1_controller'].get('velocity_feedforward')),
            joint_names=self.joint_names, joint_target_keyframes_rad=np.asarray(keys).tolist()))
        ticks = max(1, math.ceil(duration/self.dt))
        self.g1_paths[-1]['executed_duration_s'] = ticks*self.dt
        for index in range(ticks):
            t = min(1., (index+1)/ticks)
            u = t*t*(3-2*t)*(len(keys)-1)
            low = min(int(u), len(keys)-2)
            target_joints = keys[low]*(1-(u-low))+keys[low+1]*(u-low)
            velocity = None
            if self.spec['g1_controller'].get('velocity_feedforward'):
                from components_g1_mounted_tool import sample_joint_path
                target_joints, velocity = sample_joint_path(keys, (index+1)*self.dt, ticks*self.dt)
            self.advance_native(target_joints, velocity)
        position, quaternion = self.tool.get_world_poses()
        actual_rotation = Rotation.from_quat([*quaternion[0, 1:], quaternion[0, 0]])
        desired_rotation = Rotation.from_euler('y', blade_angle)
        self.g1_paths[-1]['measured_endpoint'] = dict(
            position_m=position[0].tolist(), quaternion_wxyz=quaternion[0].tolist(),
            position_error_m=float(np.linalg.norm(position[0]-self.center-target[:3])),
            rotation_error_rad=float((actual_rotation.inv()*desired_rotation).magnitude()))
        self.command = target.copy()

    def observe(self):
        value = super().observe()
        value.update(scope=SCOPE, native_robot_joint_names=self.joint_names,
            measured_tool_coordinates=self.measured_tool_coordinates().tolist(),
            native_motion_time_note='Native IK uses at most 0.45 rad/s commanded rate; motion can exceed the fixture nominal duration.')
        return value


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--g1-tool-offset-m', nargs=3, type=float)
    parser.add_argument('--g1-clear-workholding', action='store_true')
    parser.add_argument('--g1-retract-clearance-m', type=float, default=0.)
    parser.add_argument('--g1-peel-radial-offset-m', type=float, default=0.)
    parser.add_argument('--g1-velocity-feedforward', action='store_true')
    parser.add_argument('--g1-control-horizon-s', type=float, default=0.)
    parser.add_argument('--g1-control-prehold-s', type=float)
    parser.add_argument('--g1-control-target', action='append', default=[])
    parser.add_argument('--g1-solver-iterations', nargs=2, type=int)
    parser.add_argument('--g1-max-sim-seconds', type=float, default=300.)
    native, remaining = parser.parse_known_args()
    mode_parser = argparse.ArgumentParser(add_help=False)
    mode_parser.add_argument('--mode')
    mode, _ = mode_parser.parse_known_args(remaining)
    if mode.mode == 'astra' and (native.g1_control_horizon_s or native.g1_control_prehold_s is not None or native.g1_control_target):
        parser.error('Auxiliary control timing cannot be used for model execution')
    sys.argv = [sys.argv[0], *remaining]
    food.build_scene = functools.partial(build_scene, mount_offset_vector_m=native.g1_tool_offset_m,
        clear_workholding=native.g1_clear_workholding,
        retract_clearance_m=native.g1_retract_clearance_m,
        peel_radial_offset_m=native.g1_peel_radial_offset_m,
        velocity_feedforward=native.g1_velocity_feedforward,
        control_horizon_s=native.g1_control_horizon_s,
        control_prehold_s=native.g1_control_prehold_s,
        control_targets=native.g1_control_target,
        solver_iterations=native.g1_solver_iterations,
        native_episode_budget_s=native.g1_max_sim_seconds)
    # Native joint-rate limits and safe radial withdrawals take longer than
    # the Cartesian fixture. The measured05 control needed197sim seconds,
    # beyond its140s cap. This explicit native runtime budget changes neither
    # task geometry nor success/persona thresholds, and is fixed before models.
    food.episode_seconds = lambda clip: native.g1_max_sim_seconds
    food.FoodEnvironment = FoodG1Environment
    food.SCOPE = SCOPE
    food.NATIVE_G1 = True
    food.ADDITIONAL_RUNTIME_SOURCES = [Path(__file__), Path(__file__).with_name('components_g1_mounted_tool.py')]
    return food.main()


if __name__ == '__main__':
    raise SystemExit(main())
