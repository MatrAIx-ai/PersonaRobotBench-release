"""Check nonintervention and compare joint API velocity to link-relative twist.

Neither the projected twist nor pose finite difference replaces the frozen
checker. They diagnose whether the reported state channels agree.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Usd, UsdPhysics

from audit_b07_astra_evidence import read, sha


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--baseline', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    e = read(a.input/'episode.json'); baseline = read(a.baseline/'episode.json')
    binding = read(a.input/'velocity_observer_binding.json')
    for folder, metadata in [(a.input, e), (a.baseline, baseline)]:
        if metadata['status'] != 'MEASURED_RETAINED_ACTION_ENGINEERING_REPLAY' or metadata['model_calls']:
            raise ValueError('Expected completed engineering replay without inference')
        if sha(folder/'measured_state.npz') != metadata['trace_sha256'] or sha(folder/'asset_scene.usdc') != metadata['asset_scene_sha256']:
            raise ValueError('Unbound measured inputs')
    if sha(a.input/'velocity_observer_snapshot.py') != binding['observer_sha256']:
        raise ValueError('Observer snapshot binding failed')
    with np.load(a.input/'measured_state.npz', allow_pickle=False) as z, np.load(a.baseline/'measured_state.npz', allow_pickle=False) as old:
        equality = {key:bool(np.array_equal(z[key], old[key])) for key in old.files}
        if not all(equality.values()):
            raise ValueError('Additional observations changed baseline arrays: '+str([k for k,v in equality.items() if not v]))
        velocity = z['joint_velocity_rad_s']; twist = z['joint_velocity_from_link_twist_rad_s']; t = z['time_s']
        if not all(np.isfinite(value).all() for value in [velocity, twist, z['body_velocity_world_m_s_rad_s']]):
            raise ValueError('Nonfinite observed velocity')
        if not np.array_equal(velocity, z['joint_velocity_second_read_rad_s']):
            raise ValueError('Repeated joint API reads differ')
        caps = np.asarray(e['provenance']['joint_max_velocities_rad_s'])
        residual = velocity-twist
        first = np.flatnonzero((np.abs(velocity)-caps).max(axis=1)>1e-6)
        cases = []
        if len(first):
            frame = first[0]; joint = (np.abs(velocity[frame])-caps).argmax()
            cases.append(dict(kind='FIRST_API_SPEED_EXCEEDANCE', frame=int(frame), joint=e['joint_names'][joint],
                time_s=float(t[frame]), joint_api_velocity_rad_s=float(velocity[frame,joint]),
                projected_link_relative_velocity_rad_s=float(twist[frame,joint]), cap_rad_s=float(caps[joint])))
        frame, joint = np.unravel_index(np.argmax(np.abs(velocity)-caps), velocity.shape)
        cases.append(dict(kind='PEAK_API_SPEED_EXCESS', frame=int(frame), joint=e['joint_names'][joint],
            time_s=float(t[frame]), joint_api_velocity_rad_s=float(velocity[frame,joint]),
            projected_link_relative_velocity_rad_s=float(twist[frame,joint]), cap_rad_s=float(caps[joint]),
            pose_finite_difference_rad_s=float((z['joint_position_rad'][frame,joint]-z['joint_position_rad'][frame-1,joint])/(t[frame]-t[frame-1])) if frame else None))
        # Independently check position coordinates using both joint frames.
        stage = Usd.Stage.Open(str(a.input/'asset_scene.usdc'))
        joints = {p.GetName(): UsdPhysics.RevoluteJoint(p) for p in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot')) if p.IsA(UsdPhysics.RevoluteJoint)}
        paths = z['body_paths'].tolist(); position_residual = []
        for index, name in enumerate(e['joint_names']):
            joint = joints[name]; body0, body1 = str(joint.GetBody0Rel().GetTargets()[0]), str(joint.GetBody1Rel().GetTargets()[0])
            quat0, quat1 = joint.GetLocalRot0Attr().Get(), joint.GetLocalRot1Attr().Get()
            r0 = Rotation.from_quat([*quat0.GetImaginary(), quat0.GetReal()])
            r1 = Rotation.from_quat([*quat1.GetImaginary(), quat1.GetReal()])
            parent = Rotation.from_quat(z['body_quaternion_wxyz'][:, paths.index(body0)][:, [1,2,3,0]])
            child = Rotation.from_quat(z['body_quaternion_wxyz'][:, paths.index(body1)][:, [1,2,3,0]])
            quat = (r0.inv()*parent.inv()*child*r1).as_quat()
            axis = 'XYZ'.index(joint.GetAxisAttr().Get())
            observed_angle = 2*np.arctan2(quat[:,axis], quat[:,3])
            error = np.arctan2(np.sin(observed_angle-z['joint_position_rad'][:,index]), np.cos(observed_angle-z['joint_position_rad'][:,index]))
            position_residual.append(dict(joint=name, max_wrapped_position_residual_rad=float(abs(error).max())))
        result = dict(schema='b07_joint_link_velocity_consistency.v1', scope=__doc__, id=e['id'],
            frames=len(t), baseline_arrays_exact_equal=equality, additional_reads_nonintervention_verified=True,
            max_joint_api_vs_link_twist_residual_rad_s=float(abs(residual).max()),
            api_cap_exceedance_frames=int(((abs(velocity)-caps).max(axis=1)>1e-6).sum()),
            projected_link_twist_cap_exceedance_frames=int(((abs(twist)-caps).max(axis=1)>1e-6).sum()),
            max_joint_position_vs_body_pose_residual_rad=max(r['max_wrapped_position_residual_rad'] for r in position_residual),
            position_coordinate_checks=position_residual, counterexamples=cases,
            per_joint_velocity_residuals=[dict(joint=name,max_abs_residual_rad_s=float(abs(residual[:,i]).max())) for i,name in enumerate(e['joint_names'])],
            trace_sha256=e['trace_sha256'], baseline_trace_sha256=baseline['trace_sha256'],
            observer_binding_sha256=sha(a.input/'velocity_observer_binding.json'), auditor_sha256=sha(Path(__file__)),
            no_scoring_or_threshold_change=True, new_model_calls=0)
    with a.output.open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(json.dumps({k:v for k,v in result.items() if k not in ['baseline_arrays_exact_equal','position_coordinate_checks','per_joint_velocity_residuals']}))


if __name__ == '__main__':
    main()
