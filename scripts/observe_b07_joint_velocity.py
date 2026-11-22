"""Read-only joint/link velocity instrumentation of the fixed 456 action.

All dynamics, targets, time step and frozen criteria remain those of the
retained 240 Hz first-action diagnostic. Additional reads must be checked
against that baseline before interpreting them. No fresh model inference.
"""
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

import replay_b07_first_action_diagnostic as baseline
import v2d_arctic_policy_episode as runner
import v2d_laptop_episode as core


def main():
    original_setup = runner.setup

    def record(c, command):
        core = runner.core
        core.record(c, command)
        if '_joint_velocity_observer' not in c:
            from pxr import Usd, UsdPhysics
            joints = {p.GetName(): UsdPhysics.RevoluteJoint(p) for p in Usd.PrimRange(c['stage'].GetPrimAtPath('/World/Robot'))
                      if p.IsA(UsdPhysics.RevoluteJoint)}
            parents, children, axes, mapping = [], [], [], []
            for name in c['names']:
                joint = joints[name]
                body0, body1 = joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()
                if len(body0) != 1 or len(body1) != 1:
                    raise ValueError('Expected a two-body revolute joint: '+name)
                parent, child = str(body0[0]), str(body1[0])
                parents.append(c['body_paths'].index(parent))
                children.append(c['body_paths'].index(child))
                rotation = joint.GetLocalRot0Attr().Get()
                quat = [*rotation.GetImaginary(), rotation.GetReal()]
                axis = np.eye(3)['XYZ'.index(joint.GetAxisAttr().Get())]
                local_axis = Rotation.from_quat(quat).apply(axis)
                axes.append(local_axis)
                mapping.append(dict(joint=name, parent=parent, child=child,
                    axis_in_parent_body=local_axis.tolist()))
            c['_joint_velocity_observer'] = np.array(parents), np.array(children), np.array(axes)
            snapshot = c['out']/'velocity_observer_snapshot.py'
            snapshot.write_bytes(Path(__file__).read_bytes())
            binding = dict(schema='b07_readonly_joint_link_velocity.v1', mapping=mapping,
                observer_sha256=core.sha(snapshot), core_sha256=core.sha(Path(core.__file__)),
                scope=__doc__, world_velocity_source='RigidPrim.get_velocities',
                projection='dot(omega_child_world-omega_parent_world, R_parent_world * joint_local_axis0)',
                physical_interventions=[], new_model_calls=0)
            core.atomic_json(c['out']/'velocity_observer_binding.json', binding)
            c['provenance']['readonly_velocity_observer'] = dict(observer_sha256=binding['observer_sha256'],
                binding_sha256=core.sha(c['out']/'velocity_observer_binding.json'), physical_interventions=[])
        parents, children, axes = c['_joint_velocity_observer']
        row = c['trace'][-1]
        velocity = np.array(c['bodies'].get_velocities(), copy=True)
        q = row['body_quaternion_wxyz'][parents]
        world_axis = Rotation.from_quat(q[:, [1, 2, 3, 0]]).apply(axes)
        projected = ((velocity[children, 3:]-velocity[parents, 3:])*world_axis).sum(axis=1)
        row.update(body_velocity_world_m_s_rad_s=velocity,
            joint_velocity_from_link_twist_rad_s=projected,
            joint_velocity_second_read_rad_s=np.asarray(c['robot'].get_joint_velocities())[0].copy(),
            joint_axis_world=world_axis)

    def setup(*args, **kwargs):
        c = original_setup(*args, **kwargs)
        if c['clip_id'] != 456:
            raise ValueError('This diagnostic is restricted to the verified 456 discrepancy')
        c['record_fn'] = record
        return c

    runner.setup = setup
    return baseline.main()


if __name__ == '__main__':
    raise SystemExit(main())
