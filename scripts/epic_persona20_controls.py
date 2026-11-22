"""CPU-only nonvacuity checks; numerical fixtures are never physical controls."""
import argparse
import json
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import numpy as np


def drawer_plan(job,out):
    job=Path(job).resolve();sys.path.insert(0,str(job/'scripts'));sys.path.insert(0,str(job))
    import components_articulated_g1 as native
    from interaction_geometry import joint_graph
    spec=native.fixture.make_spec(505)
    with tempfile.TemporaryDirectory(prefix='epic20-drawer-plan-') as temporary:
        stage=native.build_native_scene(Path(temporary)/'scene.usda',spec);binding=spec['native_g1'];graph=joint_graph(stage)
        names=list(binding['initial_joint_positions_rad']);q=np.array([binding['initial_joint_positions_rad'][n] for n in names])
        current=np.array(binding['initial_tool_position_m']);position=0.;elapsed=1.;rows=[]
        for skill in ['open_step','close_step','open_step','close_step','open_step']:
            end,targets=native.drawer_motion_targets(spec,position,1 if skill=='open_step' else -1,current,1.)
            start=elapsed
            for phase,target,seconds in targets:
                keys,minimum,_,_=native.plan_native_line(stage,names,q,q,target,graph,binding)
                elapsed+=math.ceil(max(seconds,minimum)*480)/480;q=np.asarray(keys[-1]);current=np.asarray(target)
            elapsed+=.6;position=end
            rows.append(dict(skill=skill,start_s=start,end_s=elapsed,ideal_drawer_position_m=position,budget_fits=elapsed<=99.))
    value=dict(schema='epic_persona20.ideal_native_drawer_budget.v1',scope='CPU nominal command feasibility only; not a contact/physical success test.',
        rows=rows,one_reversal_recovery_fits=rows[2]['budget_fits'],two_reversal_recoveries_fit=rows[4]['budget_fits'],
        models=0,simulations=0,measured_trajectory_modified=False)
    Path(out).write_text(json.dumps(value,indent=2)+'\n');print(json.dumps(value))


def tap_numeric(frozen,out):
    from epic_persona20_score import low_motion
    frozen=Path(frozen);rows=[]
    for n in (507,508,523,538,557,558,577,578):
        criterion=json.loads((frozen/f'clip{n}/private_criterion.json').read_text());low,high=criterion['parameters']['range']
        controls=[]
        for pause in (0.,1.2,3.5,6.):
            duration=1.2;end=1+pause+duration+2.5
            times=np.arange(1/240,end+1e-9,1/240);u=np.clip((times-1-pause)/duration,0,1)
            position=.055*(3*u*u-2*u*u*u);points=np.c_[position,position*0,position*0]
            phases=['initial_settle' if t<=1 else 'observe' if t<=1+pause else 'open_valve' if t<=1+pause+duration else 'flow_settle' for t in times]
            metric=low_motion(times,points,1,end,phases=phases,excluded=['flow_settle'])
            full=low_motion(times,points,1,end)
            controls.append(dict(policy_hold_s=pause,nominal_active_s=duration,absolute_end_after_completion_s=end+1,
                policy_observe_actions_s=([5.,pause-5.] if pause>5. else [pause] if pause else []),
                original12s_budget_fits=end+1<=12,metric=metric,full_window_diagnostic=full,
                persona_pass=low<=metric['fraction']<=high))
        outcomes={r['persona_pass'] for r in controls if r['original12s_budget_fits']}
        rows.append(dict(clip_id=n,source_range=[low,high],literal_nonvacuous=[low,high]!=[0,1],controls=controls,
            numerical_pass_and_fail=outcomes=={True,False}))
    value=dict(schema='epic_persona20.tap_metric_numerical_controls.v1',scope='Analytical smoothstep traces and allowed observe durations; no native tracking/contact/flow success inferred.',
        rows=rows,all_ranges_discriminate=all(r['literal_nonvacuous'] and r['numerical_pass_and_fail'] for r in rows),models=0,simulations=0)
    Path(out).write_text(json.dumps(value,indent=2)+'\n');print(json.dumps({k:v for k,v in value.items() if k!='rows'}))


def tap_native_budget(job,out):
    job=Path(job).resolve();sys.path.insert(0,str(job/'scripts'));sys.path.insert(0,str(job))
    from pxr import Usd,UsdPhysics
    import native_tap507_qualification as q
    import components_tap507_g1_astra as wrapper
    from interaction_geometry import joint_graph
    core=wrapper.load_core(job);stage=Usd.Stage.Open(str(job/'candidate/candidate.usda'))
    binding=json.loads((job/'candidate/native_binding.json').read_text());names=list(binding['initial_joint_positions_rad'])
    positions=np.array([binding['initial_joint_positions_rad'][n] for n in names])
    limits={p.GetName():np.deg2rad([UsdPhysics.RevoluteJoint(p).GetLowerLimitAttr().Get(),UsdPhysics.RevoluteJoint(p).GetUpperLimitAttr().Get()]) for p in stage.Traverse() if p.IsA(UsdPhysics.RevoluteJoint)}
    manifest=json.loads((job/'native_tap507_qualification.json').read_text())
    scene=json.loads((Path(manifest['controls'][0]['package'])/'positive01/scene.json').read_text())
    env=SimpleNamespace(scene=SimpleNamespace(stage=stage),spec=scene,names=names,command=positions.copy(),bounds=limits,
        graph=joint_graph(stage),robot=SimpleNamespace(get_joint_positions=lambda:positions[None]),dt=1/240,steps=240,time=1.)
    target=core.b01_tap.ORIGIN+np.array([.055,0.,0.])
    _,minimum,_,_=core.plan_native_line(stage,names,positions,positions,target,env.graph,scene['native_g1'])
    rows=[]
    for hold in (0.,1.2,3.5,6.):
        env.steps=240;accepted=[]
        for duration in ([5.,hold-5.] if hold>5 else [hold] if hold else []):
            action=dict(skill='observe',object='target',target='work',speed_scale=1.,grip_scale=1.,duration_s=duration)
            rejection=wrapper.preflight_action(env,action,core)
            if rejection:raise ValueError(rejection)
            accepted.append(action);env.steps+=math.ceil(duration/env.dt)
        action=dict(skill='open',object='target',target='work',speed_scale=1.,grip_scale=1.,duration_s=1.)
        rejection=wrapper.preflight_action(env,action,core)
        if rejection:raise ValueError(rejection)
        accepted.append(action)
        rows.append(dict(policy_hold_s=hold,accepted_actions=accepted,nominal_native_minimum_move_s=minimum,
            actual_nominal_open_s=max(1.2,minimum),predicted_absolute_steps_after_completion=env.steps+math.ceil(max(1.2,minimum)/env.dt)+600+240,
            complete_preflight_accepts=True))
    value=dict(schema='epic_persona20.tap_native_budget.v1',scope='Fresh CPU path planning and exact original whole-action guard; no actual motion or task outcome.',
        job=str(job),rows=rows,model_budget=q.BUDGET,source_hashes={str(job/'scripts'/n):q.sha(job/'scripts'/n) for n in ['components_tap507_g1_astra.py','native_tap507_core.py','native_tap507_qualification.py']},models=0,simulations=0)
    Path(out).write_text(json.dumps(value,indent=2)+'\n');print(json.dumps(value))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='mode',required=True)
    drawer=sub.add_parser('drawer');drawer.add_argument('--job',type=Path,required=True);drawer.add_argument('--out',type=Path,required=True)
    tap=sub.add_parser('tap');tap.add_argument('--frozen',type=Path,required=True);tap.add_argument('--out',type=Path,required=True)
    native=sub.add_parser('tap-native');native.add_argument('--job',type=Path,required=True);native.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    if args.out.exists():raise FileExistsError(args.out)
    if args.mode=='drawer':drawer_plan(args.job,args.out)
    elif args.mode=='tap':tap_numeric(args.frozen,args.out)
    else:tap_native_budget(args.job,args.out)
