"""One bounded thumb target proposal from measured control08 loaded response.

The earlier 37um action is an existing same-scene response measurement. Its
endpoint secant is not a quasi-static stiffness certificate. This single
prospective estimate must pass fresh original native controls; no search.
"""
import argparse
import gzip
import json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
import arctic_persona_pilot as common
import arctic_g1_kinematics as ik
import arctic_g1_grasp_run as worker


def bounded_secant(displacement, before_force, after_force, target=1.5):
    vals=np.array([displacement,before_force,after_force,target])
    common.require(np.isfinite(vals).all() and 0<displacement<.0001 and 0<before_force<after_force<target,
                   'Positive resolved original loaded response required')
    stiffness=(after_force-before_force)/displacement
    increment=(target-after_force)/stiffness
    common.require(0<increment<=.001,'One prospective additional motion is limited to1mm, no clipping/search')
    return float(stiffness),float(increment)


def prepare(candidate,episode,fit_path,out):
    model,spec=ik.load_candidate(candidate);common.require(spec['number']==406,'Exact406 only')
    v=json.loads((episode/'verification.json').read_text());job=json.loads(common.verify(v['job']).read_text())
    common.require(v['physical_execution_completed'] and v['number']==406 and v['mode']=='positive' and
        v['strict_task_outcome']=='PASS' and job['candidate_spec']==common.artifact(candidate/'g1_candidate.json'),'Exact08 own measured control required')
    checks=v['physical_quality']['checks']
    common.require([k for k,x in checks.items() if not x['passed']]==['opposing_force_min_N'],'Isolated opposing load deficit only')
    trace=episode/'trace.jsonl.gz';common.require(common.sha(trace)==v['trace_sha256'],'Changed historical trace')
    source_plan=json.loads(common.verify(job['motor_plan_file']).read_text());events=json.loads((episode/'motor_execution_events.json').read_text())['events']
    common.require(len(source_plan['steps'])==len(events)==6 and all(e['action']==a for e,a in zip(events,source_plan['steps'])),'Exact original six actions required')
    with gzip.open(trace,'rt') as stream:frames=[json.loads(line) for line in stream]
    common.require(len(frames)==v['trace_frames'] and all(x['contact_measurements_valid'] for x in frames),'No dropped/invalid observations')
    boundary=events[-1]['start_s'];before=min(frames,key=lambda x:abs(x['t']-boundary))
    common.require(abs(before['t']-boundary)<1e-7,'Existing final action start must be a recorded same-step endpoint')
    tail=frames[-v['final_tail_rows']:]
    fit=json.loads(fit_path.read_text())['results'][0];feature=fit['features'][1]
    common.require(feature['link']=='right_thumb_elastomer','Original cooked opposing feature only')
    start=dict(spec['initial_joint_positions_rad'])
    for a in source_plan['steps'][:-1]:start.update(a['joint_targets_rad'])
    final={**start,**source_plan['steps'][-1]['joint_targets_rad']}
    local=np.r_[feature['point_body_m'],1.];pa=model.forward(start,feature['body']);pb=model.forward(final,feature['body'])
    normal=pb[:3,:3]@feature['outward_normal_body'];normal=normal/np.linalg.norm(normal)
    delta=(pb@local)[:3]-(pa@local)[:3];displacement=float(delta@normal)
    common.require(np.linalg.norm(delta-displacement*normal)<1e-7,'Original increment was not purely normal')
    f0=float(before['thumb_contact_patch']['normal_force_N']);f1=float(np.median([r['thumb_contact_patch']['normal_force_N'] for r in tail]))
    stiffness,increment=bounded_secant(displacement,f0,f1)
    target=(pb@local)[:3]+increment*normal;names=[n for n in final if n.startswith('right_thumb_')]
    def evaluate(x):
        pose=model.forward({**final,**dict(zip(names,x))},feature['body']);return (pose@local)[:3],pose[:3,:3]@feature['outward_normal_body']
    def residual(x):
        point,norm=evaluate(x);return np.r_[(point-target)/.001,(norm-normal)/.05]
    bounds=([spec['joints'][n]['limits_rad'][0] for n in names],[spec['joints'][n]['limits_rad'][1] for n in names])
    solved=least_squares(residual,[final[n] for n in names],bounds=bounds,max_nfev=400,xtol=1e-12,ftol=1e-12,gtol=1e-12)
    point,norm=evaluate(solved.x);error=float(np.linalg.norm(point-target));angle=float(np.arccos(np.clip(norm@normal,-1,1)))
    common.require(error<=.0002 and angle<=.025,'Bounded native IK failed')
    targets=dict(zip(names,map(float,solved.x)));action=dict(joint_targets_rad=targets,duration_s=2.)
    proposed=dict(source_plan,steps=[*source_plan['steps'],action]);worker.validate_plan(proposed,spec)
    inputs=[common.artifact(p) for p in [candidate/'g1_candidate.json',candidate/spec['scene'],episode/'verification.json',trace,
        episode/'motor_execution_events.json',common.verify(job['motor_plan_file']),fit_path,Path(__file__),Path(ik.__file__)]]
    out.mkdir(parents=True,exist_ok=False);common.write(out/'positive_motor_plan.json',proposed)
    report=dict(schema='arctic406.measured_loaded_response_proposal/1',source=406,status='CPU_ONLY_NOT_NATIVE_QUALIFIED',
        existing_calibration_action_index=5,start_frame_time_s=before['t'],final_original_tail_rows=len(tail),
        measured_start_force_N=f0,measured_tail_median_force_N=f1,existing_normal_increment_m=displacement,
        measured_endpoint_secant_N_per_m=stiffness,prospective_private_control_force_N=1.5,
        additional_normal_target_m=increment,maximum_admitted_increment_m=.001,
        normal_position_error_m=error,normal_angle_error_rad=angle,thumb_targets_rad=targets,
        original_six_actions_identical=proposed['steps'][:-1]==source_plan['steps'],
        no_arm_middle_or_other_finger_target_change=True,scene_materials_drives_solver_and_criteria_unchanged=True,
        rules_not_searched=True,qualification=False,new_model_calls=0,new_simulations=0,inputs=inputs,
        limitations=['The initial endpoint immediately follows acquisition; the secant includes transient/contact-topology effects and is not certified quasi-static stiffness.',
            'The single engineering1.5N target predates this proposed action; neither original1N acceptance nor any persona criterion changes.',
            'Extrapolation is bounded to1mm and must pass full original geometry/native controls; no expected success assigned.'])
    common.write(out/'proof.json',report)
    for ref in inputs:common.verify(ref)
    print(json.dumps({k:report[k] for k in ['status','measured_start_force_N','measured_tail_median_force_N','measured_endpoint_secant_N_per_m','additional_normal_target_m','normal_position_error_m','normal_angle_error_rad']}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('candidate','episode','fit','out'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();prepare(a.candidate.resolve(),a.episode.resolve(),a.fit.resolve(),a.out.resolve())
