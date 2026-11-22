"""Native402 physics lifecycle for separately requested model goals.

The injected worker supplies the unchanged, qualified scene/reset/sensor ABI.
This session never executes its control plan. Every physical callback is written
before the goal controller validates it, including a failing or sleeping row.
"""
from __future__ import annotations
import json
from pathlib import Path
import time
import numpy as np

from arctic_g1_cycle_motor import GoalMotorController


BINDING_FIELDS = ('number', 'candidate_directory', 'candidate_spec', 'sensors',
                  'reset_state', 'contract', 'initial_settle_s',
                  'initial_penetration_limit_m', 'complete_geometry_audit')


def physics_binding(control):
    """Only physical conditions cross the control→model boundary, never a plan."""
    if control['number'] != 402 or control['initial_settle_s'] != 1.:
        raise ValueError('Unknown qualified native402 initial conditions')
    import copy
    return {name: copy.deepcopy(control[name]) for name in BINDING_FIELDS}


class CycleSession:
    def __init__(self, worker, binding, candidate, frozen, config, helpers,
                 kinematics, output, wall_start, wall_s, *, material_observer=None,
                 material_binding=None):
        if set(binding) != set(BINDING_FIELDS):
            raise ValueError('Model physics binding contains a plan or missing conditions')
        if not 60 <= wall_s <= 3600:
            raise ValueError('Bounded model worker wall time required')
        self.worker, self.binding, self.candidate, self.frozen = worker, binding, candidate, frozen
        self.config, self.helpers, self.kinematics = config, helpers, kinematics
        self.output = Path(output)
        self.wall_start, self.wall_s = wall_start, wall_s
        self.subscriptions = []
        self.app = None
        self.last_frame = None
        self.trace_context = None
        self.stream = None
        self.controller = None
        self.penetration = 0.
        self.frames = 0
        self.material_observer, self.material_binding = material_observer, material_binding
        self.material_captured = False

    def start(self, app):
        # Keep the owner strongly referenced until the caller closes the trace,
        # releases subscriptions and invokes the unchanged SDK cleanup helper.
        self.app = app
        if self.material_observer is None or self.material_binding is None:
            raise ValueError('Qualified first-callback material observer required')
        import omni.usd, omni.timeline, omni.physx, omni.kit.app
        import warp as wp
        omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate('isaacsim.core.experimental.prims', True)
        from isaacsim.core.experimental.prims import Articulation, RigidPrim
        from isaacsim.core.simulation_manager import SimulationManager
        w, binding, spec = self.worker, self.binding, self.candidate
        self.manager = SimulationManager
        SimulationManager.enable_usd_notice_handler(True)
        context = omni.usd.get_context()
        context.open_stage(str(Path(binding['candidate_directory']) / spec['scene']))
        for _ in range(5):
            app.update()
        w.rebind_stage(context.get_stage(), binding, spec, self.frozen)
        self.robot = Articulation(spec['articulation_path'], reset_xform_op_properties=False)
        self.passive = Articulation(spec['object_bodies'][0], reset_xform_op_properties=False)
        probe = RigidPrim(spec['observed_body_paths'], reset_xform_op_properties=False)
        self.reader = w.sensors.BoxUseReader(binding['sensors'], self.passive)
        if not w.reset.same_reset(w.reset.capture_object_reset(context.get_stage(), spec), binding['reset_state']):
            raise ValueError('Actual source pose differs before setup')
        w.native.register_existing_physics_scene(SimulationManager, context.get_stage())
        SimulationManager.setup_simulation(dt=spec['physics_dt_s'], device='cpu')
        if SimulationManager.get_active_physics_engine() != 'physx':
            raise RuntimeError('Actual native PhysX required')
        omni.timeline.get_timeline_interface().play()
        app.update()
        # Same successful qualified-runtime readback boundary, no object setter.
        index_probe = wp.array([0], dtype=wp.int32, device='cpu')
        if index_probe.numpy().tolist() != [0]:
            raise ValueError('Native CPU index probe changed')
        lower, upper = [w.sensors.array(v) for v in self.passive.get_dof_limits()]
        if (lower.shape != (1, 1) or upper.shape != (1, 1)
                or not np.allclose([lower[0, 0], upper[0, 0]],
                                   spec['source_binding']['object_joint_limits_rad'], atol=1e-6, rtol=0)):
            raise ValueError('Runtime native hinge limits differ')
        self.clock = w.native.PhysicsStepClock(expected_dt=spec['physics_dt_s'])
        self.carrier = w.motor.RampedController(w.motor.ActualRobot(self.robot), self.advance, spec, probe)
        self.boundary = w.reset.ResetBoundary(binding['reset_state'])
        self.initialization = self.boundary.apply(self.carrier, self.passive, self.output)
        self.subscriptions.append(omni.physx.get_physx_interface().subscribe_physics_step_events(self.clock.on_step))
        self.trace_context = w.open_trace(self.output / 'trace.jsonl.gz', 'xt')
        self.stream = self.trace_context.__enter__()
        self.controller = GoalMotorController(self.carrier, self.read_state, self.config,
            self.helpers, self.kinematics, w.base.validate_action, self.output / 'goal_motor_ledger.jsonl')
        self.controller.initial_settle()
        if self.clock.events != 240 or self.frames != 240:
            raise ValueError('Native initial settle callback count changed')
        # The same setup criterion is evaluated, rather than quietly ignored.
        if self.penetration > binding['initial_penetration_limit_m']:
            raise ValueError('Original initial robot-object penetration criterion failed')

    def advance(self):
        if time.monotonic() - self.wall_start > self.wall_s:
            raise TimeoutError('Authored-cycle model worker wall bound reached')
        before = self.clock.before_command()
        self.manager.step()
        self.clock.verify_command(before)
        self.boundary.require_fresh_contacts(self.clock.events)
        initial = self.clock.events <= 240
        row = self.reader.frame(t=self.clock.time, callback_index=self.clock.events,
                                phase='initial_settle' if initial else 'model_authorized_goal')
        self.capture_material(row)
        row.update(joint_names=self.carrier.names,
                   joint_positions_rad=self.worker.sensors.array(self.robot.get_dof_positions())[0].tolist(),
                   joint_targets_rad=[self.carrier.command[n] for n in self.carrier.names],
                   clock_source='sum_of_verified_actual_PhysX_callbacks')
        self.persist(row)
        if initial:
            raw = row['raw_normal']
            lookup = dict(zip(raw['occupied_indices'], raw['separations_m']))
            for counts, starts in zip(raw['pair_counts'], raw['pair_start_indices']):
                for count, offset in zip(counts[:len(self.binding['sensors']['robot_bodies'])], starts):
                    for index in range(offset, offset + count):
                        self.penetration = max(self.penetration, -float(lookup[index][0]))

    def capture_material(self, row):
        """Match the qualified observer's first-callback initialization order.

        Its dedicated native RigidPrim constructor flushes SDK changes. Moving
        that construction after settling changes the lifecycle even though the
        requested material operations only read values. Keep the original row,
        including invalid/sleep flags, and the original UNKNOWN-on-error policy.
        """
        if self.material_captured:
            return
        if row['callback_index'] != 1:
            raise ValueError('Material observer missed qualified first callback')
        self.material_captured = True
        try:
            receipt = self.material_observer.collect(self.reader, self.carrier,
                self.config, self.material_binding, row)
        except Exception as error:
            receipt = dict(status='UNKNOWN', reason=type(error).__name__+': '+str(error),
                           physics_configuration_changed=False)
        receipt.update(schema_version='arctic402.read_only_material_receipt/1',
            observer=self.material_binding['observer'], cooked_geometry=self.material_binding['cooked_geometry'])
        self.worker.base.save(self.output / 'native_material_receipt.json', receipt)

    def persist(self, row):
        # Do not remove invalid, sleeping or zero-force samples. The original
        # goal guard rejects after this durable row has been written.
        self.stream.write(json.dumps(row, allow_nan=False) + '\n')
        self.stream.flush()
        self.frames += 1
        self.last_frame = row

    def read_state(self):
        if self.last_frame is None:
            raise ValueError('No measured native callback available')
        if self.last_frame['callback_index'] != self.clock.events:
            raise ValueError('Latest measured frame differs from actual physics clock')
        # Physics does not advance during broker waiting. Return the last actual
        # callback unchanged; do not invent repeated samples or advance time.
        return self.last_frame

    def score(self):
        """Original sensor conversion and checker; separate model provenance."""
        w = self.worker
        telemetry = dict(schema_version=w.cycle.TRACE_SCHEMA,
            sample=self.frozen['contract']['sample'], contract_sha256=self.frozen['contract_sha256'],
            control=dict(w.CONTROL), provenance=dict(kind='robot_execution',
                producer='arctic.full_g1_authored_cycle_model/1',
                run_id=str(self.output.resolve()), clock='measured'),
            frames=[w.export_frame(row, self.binding['sensors'], self.frozen['contract'])
                    for row in w.iter_trace(self.output / 'trace.jsonl.gz')])
        return w.cycle.score_cycle(self.frozen, telemetry)

    def close_trace(self):
        try:
            if self.controller is not None:
                controller, self.controller = self.controller, None
                controller.close()
        finally:
            if self.trace_context is not None:
                context, self.trace_context = self.trace_context, None
                context.__exit__(None, None, None)

    def release_callbacks(self):
        while self.subscriptions:
            self.subscriptions.pop().unsubscribe()
