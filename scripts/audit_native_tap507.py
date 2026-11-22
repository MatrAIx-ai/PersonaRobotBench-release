"""Read-only original flow and full-rate body audit of an actual507 model run."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Usd, UsdPhysics

from native_tap507_qualification import SOURCE, sha


def audit(evidence,source=SOURCE):
    from native_tap507_control_flow_audit import derive
    from interaction_scoring import score
    from audit_native_articulated import palm_chain
    from components_g1_mounted_tool import PALM, tool_from_palm
    evidence = Path(evidence); read = lambda name: json.loads((evidence/name).read_text())
    report, spec, trace, frames = map(read, ('verification.json', 'scene.json', 'trace.json', 'measurements.json'))
    number=source['number']
    if number!=507:
        from native_tap_source_equivalence import source_for,FAMILY
        if source!=source_for(number):raise ValueError('Unreviewed tap actual source')
        for payload in (report,spec):
            if payload.get('source_clip_id')!=number or payload.get('mechanics_template_clip_id')!=507 or payload.get('native_family')!=FAMILY:raise ValueError('Tap actual template/source metadata differs')
    if (report.get('status') != 'EXECUTED' or report.get('error') or report.get('finalization_errors')
            or report.get('source_sample') != source or spec.get('source_sample') != source
            or spec.get('number') != number or report.get('parameters', {}).get('mode') != 'astra'
            or report.get('parameters', {}).get('clip') != number or report.get('reference_actions_supplied') is not False):
        raise ValueError('No completed exact507 actual model episode')
    if not report.get('astra_decisions') or report['model_calls'] != len(report['astra_decisions']):
        raise ValueError('Actual accepted model decisions missing or count changed')
    with np.load(evidence/'raw_flow_particles.npz', allow_pickle=False) as raw:
        points, times, steps, ids = [raw[key] for key in ('positions', 'times', 'steps', 'particle_ids')]
    if (points.shape != (len(frames), 8820, 3) or spec['particle_count'] != 8820 or len(trace) != len(frames)
            or not np.array_equal(ids, np.arange(8820)) or not np.isfinite(points).all()
            or not np.array_equal(steps, np.arange(1, len(frames)+1)*4)
            or not np.array_equal(times, [f['t'] for f in frames])):
        raise ValueError('Raw flow sampling, particle conservation or clock differs')
    rows = derive(points, times, spec)
    if any(row['signed_crossings_in_window'] != frame['signed_crossings_in_window']
            or row['reservoir_fraction'] != frame['reservoir_fraction']
            or row['flow_m3_s'] != measurement['measurements']['outlet_flow']['value']
            for row, frame, measurement in zip(rows, trace, frames)):
        raise ValueError('Original measured particle crossings do not reproduce')
    initial = [i for i, row in enumerate(trace) if row['phase'] == 'initial_settle']
    if not initial: raise ValueError('Missing original reset measurements')
    task, bound, data = score(spec, spec['config'], frames[initial[-1]], frames)
    if rows[-1]['reservoir_fraction'] < spec['flow_measurement']['minimum_reservoir_fraction']:
        task.update(outcome='NOT_EVALUABLE', reason='Reservoir exhausted; waiting for depletion cannot count as operating the valve')
    if task != report['task_checker'] or bound != read('checker_config.json') or data != read('checker_input.json'):
        raise ValueError('Original task checker/result/input mismatch')
    stage = Usd.Stage.Open(str(evidence/'initial.usda')); binding = spec['native_g1']
    limits = {p.GetName():np.deg2rad([UsdPhysics.RevoluteJoint(p).GetLowerLimitAttr().Get(),
                UsdPhysics.RevoluteJoint(p).GetUpperLimitAttr().Get()]) for p in stage.Traverse() if p.IsA(UsdPhysics.RevoluteJoint)}
    count = 0; inventory = names = previous = None; unintended = []; phases = {}
    maxima = dict(tool_position_error_m=0., tool_rotation_error_rad=0., actual_mount_position_error_m=0.,
        actual_mount_rotation_error_rad=0., measured_joint_limit_excursion_rad=0., actual_joint_velocity_rad_s=0.,
        joint_target_error_rad=0., commanded_joint_velocity_rad_s=0., commanded_target_rate_rad_s=0.)
    checks = dict(original_particle_crossings_reproduced=True, original_checker_reproduced=True,
        complete240hz_native_trace=True, complete43joint_targets_read_back=True,
        complete_native_body_shapes=True, finite_native_body_state=True, unit_body_quaternions=True,
        original_native_command_limits=True, original_native_target_rate_bound=True,
        original_native_velocity_target_bound=True, no_reported_unintended_rigid_contact=True,
        no_mount_break=report.get('mount_break') is None, no_contact_report_error=report.get('contact_report_error') is None,
        no_particle_or_object_pose_commands=all(report.get(k) == 0 for k in ('object_pose_updates_after_reset',
            'external_object_forces', 'robot_object_constraints', 'particle_pose_updates_after_reset',
            'particle_creation_or_deletion_after_reset')))
    with gzip.open(evidence/'native_steps.jsonl.gz', 'rt') as stream:
        for line in stream:
            row = json.loads(line)
            if row['kind'] == 'contact':
                if row['category'] == 'unintended' and row['impulse_Ns'] > 0.: unintended.append(row)
                continue
            if row['kind'] != 'step': raise ValueError('Unknown native row')
            count += 1
            if row['step'] != count or abs(row['t']-count/240) > 1e-8: raise ValueError('Incomplete native clock')
            if inventory is None:
                inventory, names = row['body_paths'], row['joint_names']
                if len(inventory) != 47 or len(set(inventory)) != 47 or len(names) != 43 or set(names) != set(limits):
                    raise ValueError('Native body/joint inventory differs')
                palm_index, tool_index = inventory.index(PALM), inventory.index('/World/NativeContactTool')
                fk = palm_chain(stage, names); bounds = np.asarray([limits[n] for n in names])
            if row['body_paths'] != inventory or row['joint_names'] != names: raise ValueError('Native inventory changed mid-episode')
            pos, quat, vel = [np.asarray(row[k]) for k in ('positions_m', 'quaternions_wxyz', 'velocities')]
            q, target, qd, velocity = [np.asarray(row[k]) for k in ('joint_positions_rad', 'commanded_joint_positions_rad',
                'joint_velocities_rad_s', 'commanded_joint_velocities_rad_s')]
            if (pos.shape != (47,3) or quat.shape != (47,4) or vel.shape != (47,6)
                    or any(a.shape != (43,) for a in (q, target, qd, velocity))
                    or not np.isfinite(np.r_[pos.ravel(), quat.ravel(), vel.ravel(), q, target, qd, velocity]).all()):
                raise ValueError('Malformed or nonfinite full-rate native state')
            checks['complete43joint_targets_read_back'] &= row['target_readback_verified'] is True
            checks['unit_body_quaternions'] &= bool(np.max(abs(np.linalg.norm(quat,axis=1)-1)) < 1e-5)
            checks['original_native_command_limits'] &= bool(np.all(target >= bounds[:,0]-1e-7) and np.all(target <= bounds[:,1]+1e-7))
            checks['original_native_velocity_target_bound'] &= bool(np.max(abs(velocity)) <= .450001)
            if previous is not None:
                delta = float(np.max(abs(target-previous)))
                checks['original_native_target_rate_bound'] &= delta <= .45/240+2e-7
                maxima['commanded_target_rate_rad_s'] = max(maxima['commanded_target_rate_rad_s'], delta*240)
            previous = target
            maxima['measured_joint_limit_excursion_rad'] = max(maxima['measured_joint_limit_excursion_rad'], float(np.maximum(bounds[:,0]-q, q-bounds[:,1]).max()))
            maxima['joint_target_error_rad'] = max(maxima['joint_target_error_rad'], float(np.max(abs(q-target))))
            maxima['actual_joint_velocity_rad_s'] = max(maxima['actual_joint_velocity_rad_s'], float(np.max(abs(qd))))
            maxima['commanded_joint_velocity_rad_s'] = max(maxima['commanded_joint_velocity_rad_s'], float(np.max(abs(velocity))))
            rotation = Rotation.from_quat(quat[tool_index][[1,2,3,0]]).as_matrix()
            desired, desired_rotation = tool_from_palm(fk(target), binding['mount_position_palm'], binding['mount_rotation_palm'])
            pe = float(np.linalg.norm(pos[tool_index]-desired)); re = float(Rotation.from_matrix(desired_rotation.T@rotation).magnitude())
            maxima['tool_position_error_m'] = max(maxima['tool_position_error_m'], pe)
            maxima['tool_rotation_error_rad'] = max(maxima['tool_rotation_error_rad'], re)
            palm = np.eye(4); palm[:3,:3] = Rotation.from_quat(quat[palm_index][[1,2,3,0]]).as_matrix(); palm[:3,3] = pos[palm_index]
            mounted, mounted_rotation = tool_from_palm(palm, binding['mount_position_palm'], binding['mount_rotation_palm'])
            maxima['actual_mount_position_error_m'] = max(maxima['actual_mount_position_error_m'], float(np.linalg.norm(mounted-pos[tool_index])))
            maxima['actual_mount_rotation_error_rad'] = max(maxima['actual_mount_rotation_error_rad'], float(Rotation.from_matrix(mounted_rotation.T@rotation).magnitude()))
            phase = phases.setdefault(row['phase'], dict(samples=0, peak_tool_tracking_m=0., peak_tool_rotation_rad=0.))
            phase['samples'] += 1; phase['peak_tool_tracking_m'] = max(phase['peak_tool_tracking_m'], pe); phase['peak_tool_rotation_rad'] = max(phase['peak_tool_rotation_rad'], re)
    if count == 0 or count//4 != len(frames) or abs(report['final_sim_seconds']-count/240) > 1e-8:
        raise ValueError('Incomplete full-rate native trace')
    checks['no_reported_unintended_rigid_contact'] = not unintended
    files = ('verification.json','scene.json','trace.json','measurements.json','checker_config.json','checker_input.json',
        'execution_events.json','native_paths.json','native_steps.jsonl.gz','raw_flow_particles.npz','initial.usda','original_sdk_tap.usda')
    return dict(status='PASS' if all(checks.values()) else 'FAIL', clip_id=number, source_sample=source,
        task_checker=task, task_success={'PASS':True,'FAIL':False}.get(task['outcome']), model_calls=report['model_calls'],
        source_persona_success=None, checks=checks, native_steps=count, original_flow_frames=len(frames), particle_count=8820,
        final_sim_seconds=report['final_sim_seconds'], final_flow_m3_s=rows[-1]['flow_m3_s'], reservoir_fraction=rows[-1]['reservoir_fraction'],
        body_count=len(inventory), maxima=maxima, phases=phases, unintended_contacts=unintended,
        evidence_sha256={name:sha(evidence/name) for name in files}, analyzer_sha256=sha(__file__),
        new_model_calls=0, new_simulations=0,
        scope='Original flow accounting, native command limits, finite full-rate body state and reported unintended rigid contact. '
              'Measured tracking/mount deviations and actual limit excursions retained; no invented tracking tolerance, fluid-realism, grasp or balance certificate.')


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--evidence', type=Path, required=True); p.add_argument('--out', type=Path, required=True)
    p.add_argument('--clip',type=int,default=507)
    args = p.parse_args()
    if args.clip==507:source=SOURCE
    else:
        from native_tap_source_equivalence import source_for
        source=source_for(args.clip)
    value = audit(args.evidence,source)
    with args.out.open('x') as stream: json.dump(value, stream, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps({k:value[k] for k in ('status','task_success','native_steps','model_calls')}))


if __name__ == '__main__': main()
