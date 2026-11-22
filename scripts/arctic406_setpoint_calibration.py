"""One fixed target inverse-calibration at the predeclared1.5N engineering setpoint.

No new threshold, target-force search or hold-time search. A prefix of the old
command curve is followed by the same native final hold; only a fresh full
control result can establish qualification.
"""
import argparse
import copy
import gzip
import json
from pathlib import Path
import sys
import numpy as np
FROZEN=Path('/home/haichao/code/PersonaRobotBench-arctic416-immutable-producer-20261113')
sys.path.insert(0,str(FROZEN/'scripts'))
import arctic_g1_grasp_run as worker
import prepare_arctic_g1_candidate as base


def first_crossing(rows,target):
    if not rows or not 0<rows[0]['thumb_contact_patch']['normal_force_N']<target:
        raise ValueError('Need observed loaded starting force below the fixed setpoint')
    for before,after in zip(rows,rows[1:]):
        a=before['thumb_contact_patch']['normal_force_N'];b=after['thumb_contact_patch']['normal_force_N']
        if not all(np.isfinite([a,b,target])):raise ValueError('Nonfinite observed force')
        if a<target<=b:
            return before,after,float((target-a)/(b-a))
    raise ValueError('No observed crossing; no extrapolation or alternative target admitted')


def curve_fraction(start,end,target):
    a=np.asarray(start,float);b=np.asarray(end,float);t=np.asarray(target,float);delta=b-a
    if np.linalg.norm(delta)==0:raise ValueError('Old control segment must move')
    f=float((t-a)@delta/(delta@delta));error=float(np.max(np.abs(t-(a+f*delta))))
    if not 0<f<1 or error>1e-12:raise ValueError('New command is not an interior prefix of original joint-space curve')
    return f,error


def prepare(package_path,response_path,out):
    old=json.loads(package_path.read_text());candidate=Path(old['candidate']);spec=base.preflight(candidate)
    assert spec['number']==406
    prior=json.loads((Path(old['jobs']['positive'])/'job.json').read_text());plan=json.loads(Path(prior['motor_plan_file']['path']).read_text())
    assert len(plan['steps'])==7
    e=package_path.parent/'native_controls_run01/positive_episode';v=json.loads((e/'verification.json').read_text())
    assert v['physical_execution_completed'] and v['number']==406 and v['mode']=='positive'
    raw=e/'trace.jsonl.gz';assert base.digest(raw)==v['trace_sha256']
    response=json.loads(response_path.read_text());assert response['source']==406 and response['prospective_private_control_force_N']==1.5
    for ref in response['inputs']:assert base.artifact(ref['path'])==ref
    events=json.loads((e/'motor_execution_events.json').read_text())['events'];assert len(events)==7
    assert all(x['action']==a for x,a in zip(events,plan['steps']))
    with gzip.open(raw,'rt') as f:frames=[json.loads(x) for x in f]
    assert len(frames)==v['trace_frames'] and all(r['contact_measurements_valid'] for r in frames)
    rows=[r for r in frames if events[-1]['start_s']-1e-8<=r['t']<=events[-1]['end_s']+1e-8]
    before,after,w=first_crossing(rows,1.5)
    assert before['joint_names']==after['joint_names']
    q={n:(1-w)*a+w*b for n,a,b in zip(before['joint_names'],before['joint_targets_rad'],after['joint_targets_rad'])}
    start=dict(spec['initial_joint_positions_rad'])
    for a in plan['steps'][:-1]:start.update(a['joint_targets_rad'])
    end={**start,**plan['steps'][-1]['joint_targets_rad']};names=list(start)
    fraction,residual=curve_fraction([start[n] for n in names],[end[n] for n in names],[q[n] for n in names])
    targets={n:q[n] for n in plan['steps'][-1]['joint_targets_rad']};assert len(targets)==5 and all(n.startswith('right_thumb_') for n in targets)
    new=copy.deepcopy(plan);new['steps'][-1]['joint_targets_rad']=targets
    worker.validate_plan(new,spec);assert new['steps'][:-1]==plan['steps'][:-1]
    out.mkdir(parents=True,exist_ok=False);base.save(out/'positive_motor_plan.json',new)
    wrong_job=json.loads((Path(old['jobs']['wrong_action'])/'job.json').read_text());wrong=json.loads(Path(wrong_job['motor_plan_file']['path']).read_text())
    wrong_new=copy.deepcopy(wrong);wrong_new['steps'][-1]['joint_targets_rad']=targets;worker.validate_plan(wrong_new,spec)
    ws=dict(spec['initial_joint_positions_rad'])
    for a in wrong['steps'][:-1]:ws.update(a['joint_targets_rad'])
    we={**ws,**wrong['steps'][-1]['joint_targets_rad']};wt={**ws,**targets}
    wrong_fraction,wrong_residual=curve_fraction([ws[n] for n in names],[we[n] for n in names],[wt[n] for n in names])
    base.save(out/'wrong_motor_plan.json',wrong_new)
    refs=[]
    for role in ('positive','no_action','wrong_action'):
        motor=None if role=='no_action' else out/('positive_motor_plan.json' if role=='positive' else 'wrong_motor_plan.json')
        fresh=worker.prepare(candidate,out/role,mode=role,motor_plan=motor,selected='right_middle_elastomer',opposing='right_thumb_elastomer',part='base')
        previous=json.loads((Path(old['jobs'][role])/'job.json').read_text())
        assert all(fresh[k]==previous[k] for k in ('sensors','reset_state','initial_settle_s','final_hold_s','clock','motor_interpolation'))
        refs.append(dict(job=str(out/role)))
    base.save(out/'source_control_conditions.json',refs)
    paths=[package_path,response_path,e/'verification.json',raw,e/'motor_execution_events.json',candidate/'g1_candidate.json',candidate/spec['scene'],Path(__file__)]
    # Old collision evidence is reused as an audit of the larger continuous
    # command curve. Its original sparse-sampling limitations remain explicit.
    handoff=json.loads((package_path.parent/'review_handoff.json').read_text())
    audits={k:handoff[k] for k in ('positive_path','wrong_path')}
    for ref in audits.values():assert base.artifact(ref['path'])==ref
    proof=dict(schema='arctic406.fixed_setpoint_inverse_calibration/1',status='CPU_PREPARED_NOT_EXECUTED',source=406,
        fixed_setpoint_N=1.5,setpoint_origin=base.artifact(response_path),old_actual_task=v['strict_task_outcome'],old_actual_physical=v['physical_quality']['status'],
        bracketing_frames=[dict(t=r['t'],thumb_force_N=r['thumb_contact_patch']['normal_force_N'],middle_force_N=r['selected_contact_patch']['normal_force_N']) for r in (before,after)],
        interpolation_weight=w,positive_joint_curve_fraction=fraction,positive_collinearity_residual_rad=residual,
        wrong_joint_curve_fraction=wrong_fraction,wrong_collinearity_residual_rad=wrong_residual,
        original_six_positive_actions_unchanged=True,original_last_action_duration_s=new['steps'][-1]['duration_s'],native_final_hold_s=prior['final_hold_s'],
        scene_and_all_numeric_criteria_unchanged=True,old_partial_contact_success_not_qualification=True,
        original_path_audits=audits,source_arrays_changed=False,new_model_calls=0,new_simulations=0,qualification=False,
        limitations=['Inverse calibration uses a measured moving-response crossing, not a certified static equilibrium. Complete new hold and all original checks are still required.',
            'Geometric command curve is an exact prefix of previously audited curves; old sampled input-hull audits do not establish continuous/cooked-hull/self-collision or dynamic safety.',
            'No other force setpoint, duration or target is searched. If this fixed inverse target fails, further static target tuning is not authorized by this plan.'],
        inputs=[base.artifact(p) for p in paths])
    base.save(out/'proof.json',proof);print(json.dumps({k:proof[k] for k in ('status','fixed_setpoint_N','bracketing_frames','positive_joint_curve_fraction','wrong_joint_curve_fraction')}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('package','response','out'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();prepare(a.package.resolve(),a.response.resolve(),a.out.resolve())
