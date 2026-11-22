"""One bounded406 thumb load correction from measured native compliance.

Two closed controls and unchanged native joint stiffness determine one correction.
No source, scene, native drive, force threshold or scored outcome is changed.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
import arctic_persona_pilot as common
import arctic_g1_kinematics as ik
import arctic_g1_grasp_run as worker



def calibrate(previous, current):
    key='right_thumb_elastomer'
    a=previous['tail_feature_diagnostics'][key];b=current['tail_feature_diagnostics'][key]
    f0=a['normal_force_N']['median'];f1=b['normal_force_N']['median']
    lag0=a['actual_minus_command_normal_m']['median'];lag1=b['actual_minus_command_normal_m']['median']
    common.require(f0==0 and 0<f1<1 and lag1>lag0,'Calibration requires unloaded then subthreshold loaded native thumb')
    compliance=(lag1-lag0)/(f1-f0)
    target=1.5
    correction=(target-f1)*compliance
    common.require(np.isfinite(correction) and 0<correction<.005,'Reject unbounded measured load correction')
    return {'previous_median_normal_force_N':f0,'current_median_normal_force_N':f1,
        'previous_normal_lag_m':lag0,'current_normal_lag_m':lag1,
        'empirical_normal_compliance_m_per_N':compliance,
        'private_control_load_target_N':target,'unchanged_physical_minimum_N':1.0,
        'additional_command_normal_m':correction,'fit_uses_model_outcomes':False,
        'target_is_controller_parameter_not_checker_threshold':True}


def prepare(candidate, original_plan, fit_path, previous_diagnosis, diagnosis, out):
    model,spec=ik.load_candidate(candidate);common.require(spec['number']==406,'Exact measured406 control repair only')
    d=json.loads(diagnosis.read_text());common.require(d['source']==406 and d['input_rows']==1080 and d['dropped_rows']==0,'Complete original406 calibration required')
    previous=json.loads(previous_diagnosis.read_text())
    common.require(previous['source']==406 and previous['input_rows']==960 and previous['dropped_rows']==0,'Previous complete960-row calibration required')
    for record in (previous,d):
        for ref in record['inputs']:common.verify(ref)
    source_plan=json.loads(original_plan.read_text());worker.validate_plan(source_plan,spec)
    q=dict(spec['initial_joint_positions_rad'])
    for step in source_plan['steps']:q.update(step['joint_targets_rad'])
    feature=json.loads(fit_path.read_text())['results'][0]['features'][1]
    common.require(feature['link']=='right_thumb_elastomer','Measured opposing pad differs')
    pose=model.forward(q,feature['body']);local=np.r_[feature['point_body_m'],1.]
    point=(pose@local)[:3];pad_normal=pose[:3,:3]@feature['outward_normal_body']
    calibration=calibrate(previous,d)
    correction=calibration['additional_command_normal_m']
    common.require(0.<correction<.005,'Single calibration correction must be positive and below prospective5mm engineering bound')
    # The pad outward normal points into the opposing object surface; moving
    # along this normal compensates the measured positive separation offset.
    target=point+correction*pad_normal
    names=[n for n in q if n.startswith('right_thumb_')]
    low=np.array([spec['joints'][n]['limits_rad'][0] for n in names]);high=np.array([spec['joints'][n]['limits_rad'][1] for n in names])
    def measurements(x):
        current={**q,**dict(zip(names,x))};t=model.forward(current,feature['body'])
        return (t@local)[:3],t[:3,:3]@feature['outward_normal_body']
    def residual(x):
        p,n=measurements(x);return np.r_[(p-target)/.001,(n-pad_normal)/.05]
    result=least_squares(residual,[q[n] for n in names],bounds=(low,high),max_nfev=400,xtol=1e-12,ftol=1e-12,gtol=1e-12)
    p,n=measurements(result.x);position=float(np.linalg.norm(p-target));normal=float(np.arccos(np.clip(np.dot(n,pad_normal),-1,1)))
    targets={n:float(v) for n,v in zip(names,result.x)}
    out.mkdir(parents=True,exist_ok=False)
    proof={'schema':'arctic.persona20.measured_thumb_load_correction/1','source':406,
        'status':'CPU_THUMB_TARGET_REACHED' if position<=.0002 and normal<=.025 else 'CPU_THUMB_TARGET_UNREACHED',
        'correction_rule':'Two measured fixed-tail native compliance estimates; one1.5N authored positive-control load target, no change to1N quality threshold or model policy.',
        'calibration':calibration,
        'force_direction_not_guaranteed':True,
        'load_extrapolation_warning':'Measured nonzero load only0.161N;1.5N is an explicit prospective extrapolation, not measured success. Cooked contact normals and all original gates must be checked.',
        'normal_displacement_m':correction,'initial_feature_world_m':point.tolist(),'target_feature_world_m':target.tolist(),
        'palm_arm_middle_and_unused_fingers_unchanged':True,'thumb_targets_rad':targets,'solver_evaluations':int(result.nfev),
        'position_residual_m':position,'normal_residual_rad':normal,
        'native_limits_materials_drives_scene_source_and_checkers_unchanged':True,'new_model_calls':0,'new_simulations':0,
        'force_success_inferred':False,'full_path_collision_gate':'REQUIRES_SAME_NATIVE_INPUT_HULL_SCREEN_BEFORE_NEW_CONTROLS',
        'inputs':[common.artifact(p) for p in [candidate/'g1_candidate.json',original_plan,fit_path,previous_diagnosis,diagnosis,Path(__file__),Path(ik.__file__)]]}
    if proof['status']=='CPU_THUMB_TARGET_REACHED':
        plan={**source_plan,'steps':[*source_plan['steps'],{'joint_targets_rad':targets,'duration_s':2.}]}
        worker.validate_plan(plan,spec);common.write(out/'positive_motor_plan.json',plan);proof['plan']=common.artifact(out/'positive_motor_plan.json')
    common.write(out/'proof.json',proof);print(json.dumps(proof,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['candidate','original-plan','fit','previous-diagnosis','diagnosis','out']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();prepare(a.candidate.resolve(),a.original_plan.resolve(),a.fit.resolve(),a.previous_diagnosis.resolve(),a.diagnosis.resolve(),a.out.resolve())
