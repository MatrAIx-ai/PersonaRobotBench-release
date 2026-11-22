# Corrects rejected v1 USD-angle/radian units before any native launch.
"""One measured source406 thumb-load correction after cooked-normal repair.

Current force plus unchanged native drive Jacobians determine one prospective
1.5 N controller target. This is not a success-threshold change or model action.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from pxr import Usd, UsdPhysics

SDK_GAINS_SOURCE = Path("/home/haichao/code/PersonaRobotBench/.venv-isaac6-v2d/lib/python3.12/site-packages/isaacsim/exts/isaacsim.core.experimental.prims/isaacsim/core/experimental/prims/impl/articulation.py")

def angular_force_stiffness_per_radian(usd_stiffness, drive_type):
    if drive_type != "force" or not np.isfinite(usd_stiffness) or usd_stiffness <= 0:
        raise ValueError("Finite positive force-drive stiffness required")
    return float(usd_stiffness * 180. / np.pi)

import arctic_persona_pilot as common
import arctic_g1_kinematics as ik
import arctic_g1_grasp_run as worker


def prepare(candidate, original_plan, fit_path, diagnosis, out):
    sdk_source = SDK_GAINS_SOURCE.read_text()
    common.require('1.0 / np.deg2rad(1.0 / stiffness)' in sdk_source, 'Installed native gain unit conversion changed')
    model, spec = ik.load_candidate(candidate)
    common.require(spec['number'] == 406, 'Exact source406 only')
    measured = json.loads(diagnosis.read_text())
    common.require(measured['source'] == 406 and measured['input_rows'] == 960
                   and measured['dropped_rows'] == 0, 'Expected complete measured control05')
    for ref in measured['inputs']:
        common.verify(ref)
    quality = measured['original_physical_quality']
    common.require(measured['original_task_outcome'] == 'PASS'
                   and quality['checks']['force_vector_cosine_max']['passed'] is True
                   and quality['checks']['selected_force_min_N']['passed'] is True
                   and quality['checks']['opposing_force_min_N']['passed'] is False,
                   'This one correction is only for the observed isolated thumb-load deficit')
    fit = json.loads(fit_path.read_text())['results'][0]
    feature = fit['features'][1]
    common.require(feature['link'] == 'right_thumb_elastomer', 'Wrong exact cooked pad')
    source_plan = json.loads(original_plan.read_text())
    worker.validate_plan(source_plan, spec)
    q = dict(spec['initial_joint_positions_rad'])
    for action in source_plan['steps']:
        q.update(action['joint_targets_rad'])
    local = np.r_[feature['point_body_m'], 1.]
    pose = model.forward(q, feature['body'])
    point = (pose @ local)[:3]
    normal = pose[:3, :3] @ feature['outward_normal_body']
    stage = Usd.Stage.Open(str(candidate/spec['scene']))
    terms = []
    for name, value in q.items():
        if not name.startswith('right_'):
            continue
        lo, hi = spec['joints'][name]['limits_rad']
        delta = 1e-6 if value + 1e-6 < hi else -1e-6
        derivative = ((model.forward({**q, name: value + delta}, feature['body']) @ local)[:3] - point) / delta
        jacobian = float(derivative @ normal)
        if abs(jacobian) < 1e-9:
            continue
        drive = UsdPhysics.DriveAPI(stage.GetPrimAtPath(spec['joints'][name]['path']), 'angular')
        stiffness = float(drive.GetStiffnessAttr().Get())
        drive_type = drive.GetTypeAttr().Get()
        stiffness_per_rad = angular_force_stiffness_per_radian(stiffness, drive_type)
        cap = float(drive.GetMaxForceAttr().Get())
        common.require(stiffness > 0 and cap > 0, 'Native drive metadata unavailable')
        terms.append(dict(joint=name, normal_jacobian_m_per_rad=jacobian,
            original_usd_angular_stiffness_per_degree=stiffness, native_force_drive_type=drive_type,
            native_stiffness_per_radian=stiffness_per_rad, original_max_force=cap,
            compliance_m_per_N=jacobian*jacobian/stiffness_per_rad,
            incremental_torque_at_target_Nm=1.5*abs(jacobian)))
    compliance = sum(t['compliance_m_per_N'] for t in terms)
    force = measured['tail_feature_diagnostics'][feature['link']]['normal_force_N']['median']
    correction = (1.5 - force) * compliance
    common.require(0 < force < 1 and 0 < correction < .005,
                   'Reject absent contact or an unbounded load correction')
    common.require(all(t['incremental_torque_at_target_Nm'] < t['original_max_force'] for t in terms),
                   'Prospective incremental load exceeds a native motor cap')
    target = point + correction * normal
    names = [n for n in q if n.startswith('right_thumb_')]
    low = [spec['joints'][n]['limits_rad'][0] for n in names]
    high = [spec['joints'][n]['limits_rad'][1] for n in names]
    def evaluate(x):
        pose = model.forward({**q, **dict(zip(names, x))}, feature['body'])
        return (pose @ local)[:3], pose[:3, :3] @ feature['outward_normal_body']
    def residual(x):
        p, n = evaluate(x)
        return np.r_[(p-target)/.001, (n-normal)/.05]
    solution = least_squares(residual, [q[n] for n in names], bounds=(low, high),
        max_nfev=400, xtol=1e-12, ftol=1e-12, gtol=1e-12)
    p, n = evaluate(solution.x)
    position_error = float(np.linalg.norm(p-target))
    normal_error = float(np.arccos(np.clip(n @ normal, -1, 1)))
    targets = dict(zip(names, map(float, solution.x)))
    out.mkdir(parents=True, exist_ok=False)
    result = dict(schema='arctic.persona20.cooked_thumb_load_correction/2', source=406,
        status='CPU_THUMB_TARGET_REACHED' if position_error <= .0002 and normal_error <= .025 else 'CPU_THUMB_TARGET_UNREACHED',
        measured_original_force_median_N=force, private_control_load_target_N=1.5,
        unchanged_physical_minimum_N=1., native_drive_terms=terms,
        original_free_chain_compliance_m_per_N=compliance, additional_normal_target_m=correction,
        target_rule='(1.5 N - original full-tail median thumb force) * sum(J_normal^2 / K_rad), K_rad = original_USD_K * 180/pi',
        normal_displacement_is_not_actual_penetration=True, target_feature_world_m=target.tolist(),
        position_residual_m=position_error, normal_residual_rad=normal_error, thumb_targets_rad=targets,
        arm_palm_middle_other_fingers_unchanged=True, native_scene_material_drive_caps_and_criteria_unchanged=True,
        original_source_arrays_changed=False, new_simulations=0, model_calls=0,
        force_success_inferred=False, full_path_screen='REQUIRED_BEFORE_NEW_NATIVE_CONTROLS',
        limitations=['First-order free-chain compliance omits the simultaneous middle contact and solver coupling.',
            'USD angular stiffness is converted from per-degree to per-radian exactly as the installed Articulation.get_gains USD path. '
            'This estimate remains a prospective controller calibration, not measured runtime gains or observed force.',
            'The whole path and all contact pairs must be retained; new own P/F/F decides qualification.'],
        inputs=[common.artifact(p) for p in (candidate/'g1_candidate.json', candidate/spec['scene'],
            original_plan, fit_path, diagnosis, SDK_GAINS_SOURCE, Path(__file__), Path(ik.__file__))])
    if result['status'] == 'CPU_THUMB_TARGET_REACHED':
        plan = dict(source_plan, steps=[*source_plan['steps'], dict(joint_targets_rad=targets, duration_s=2.)])
        worker.validate_plan(plan, spec)
        common.write(out/'positive_motor_plan.json', plan)
        result['plan'] = common.artifact(out/'positive_motor_plan.json')
    common.write(out/'proof.json', result)
    print(json.dumps({k:result[k] for k in ('status','measured_original_force_median_N',
        'original_free_chain_compliance_m_per_N','additional_normal_target_m','position_residual_m','normal_residual_rad')}))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('candidate', 'original-plan', 'fit', 'diagnosis', 'out'):
        p.add_argument('--'+name, type=Path, required=True)
    a = p.parse_args()
    prepare(a.candidate.resolve(), a.original_plan.resolve(), a.fit.resolve(), a.diagnosis.resolve(), a.out.resolve())
