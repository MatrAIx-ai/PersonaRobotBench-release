#!/usr/bin/env python3
"""Own-source CPU box controls from a separately qualified406 engineering prior.

This only authors auxiliary G1 reset, a declared static support and private motor
targets. It never modifies released motion, claims inherited qualification or
commands object poses during simulation. Every recipient needs its own P/F/F.
"""
import argparse
import copy
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import types
import numpy as np
import arctic_persona_pilot as common

ALLOWED = {401:'s01/box_grab_01',410:'s7/box_grab_01',426:'s04/box_grab_01',440:'s05/box_grab_01'}
PRODUCERS = {False:'7f480c76f7526619d221099c127073e2f71b6567', True:'55de25c5edc05cde9b60f78aaa1f2e42e42eb3d4'}
STAGING = Path('/home/haichao/code/persona_pilot_staging/validation_runs/arctic_persona20_20261114')


def read(path):
    return json.loads(Path(path).read_text())


def private_support_author(path, record, number):
    common.require(number in ALLOWED,'Unsupported exact box source')
    payload=path.read_bytes()
    common.require(len(payload)==record['bytes'] and hashlib.sha256(payload).hexdigest()==record['sha256'],
                   'Private support source differs from the checked producer')
    module=types.ModuleType('_persona20_private_support_'+str(number));module.__file__=str(path)
    exec(compile(payload,str(path),'exec'),module.__dict__)
    previous=module.NUMBERS;module.NUMBERS=(number,)
    return module,previous


def yaw_change(delta, reference_base, recipient_base):
    rotation = delta[:3,:3] @ reference_base[:3,:3] @ recipient_base[:3,:3].T
    return float(np.rad2deg(np.arctan2(rotation[1,0],rotation[0,0])))


def properties(prim):
    return {'type':prim.GetTypeName(), 'attributes':{a.GetName():(str(a.GetTypeName()),repr(a.Get())) for a in prim.GetAttributes()},
            'relationships':{r.GetName():list(map(str,r.GetTargets())) for r in prim.GetRelationships()}}


def fixed_scene_properties(stage):
    return {str(p.GetPath()):properties(p) for p in stage.Traverse()
        if not str(p.GetPath()).startswith('/World/Robot') and str(p.GetPath())!='/World/Table'}


def read_baseline(episode, number, *, require_static=False, include_frames=False):
    report = read(episode/'verification.json')
    trace = episode/'trace.jsonl.gz'
    common.require(report['number']==number and report['model_calls']==0 and report['physical_execution_completed'],
                   'Own baseline must be a completed zero-model native execution')
    payload=trace.read_bytes()
    common.require(hashlib.sha256(payload).hexdigest()==report['trace_sha256'],'Native trace changed')
    frames=[]
    for line in gzip.decompress(payload).splitlines():
        row=json.loads(line)
        common.require(row['contact_measurements_valid'] and not any(row['object_sleep_states'].values()),
                       'Baseline contact/body state is not valid and awake')
        frames.append(row)
    common.require(len(frames)==report['trace_frames'],'Baseline row count differs')
    row=next(x for x in frames if x['t']>=1.-1e-6)
    common.require(abs(row['t']-1)<1e-6,'Missing one-second native initial settling boundary')
    if require_static:
        maximum=0.
        for x in frames:
            if x['t']<row['t']:continue
            for n,b in row['bodies'].items():
                if not n.startswith('/World/Object/'):continue
                for field in ('position_m','quaternion_wxyz'):
                    maximum=max(maximum,float(np.max(np.abs(np.asarray(x['bodies'][n][field])-b[field]))))
        common.require(maximum<1e-4,
            f'Own passive object not settled for this static engineering transfer (max pose component change {maximum}); native task thresholds unchanged')
    return (row,report,frames) if include_frames else (row,report)


def screen(candidate, plan_path, body_poses, out, modules, envelope=None):
    ik,base,audit,Usd,UsdGeom=modules
    import itertools
    def moved(row,delta):
        result=dict(row)
        for name in ('inner','outer'):
            normals=row[name][:,:3]@delta[:3,:3].T
            result[name]=np.c_[normals,row[name][:,3]-normals@delta[:3,3]]
        corners=np.array(list(itertools.product(*zip(row['low'],row['high']))))
        pts=corners@delta[:3,:3].T+delta[:3,3];result['low'],result['high']=pts.min(0),pts.max(0)
        return result
    spec,colliders,disabled,unsupported,_=audit.inventory(candidate)
    common.require(spec['number'] in ALLOWED and not unsupported,'Unsupported source/collider')
    model,_=ik.load_candidate(candidate);stage=Usd.Stage.Open(str(candidate/spec['scene']));cache=UsdGeom.XformCache()
    scene=[]
    pose_cases=envelope if envelope is not None else [dict(t_s=1.,bodies=body_poses)]
    for row in colliders:
        if row['role']=='table':scene.append(row)
        elif row['role']=='object':
            before=np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(row['owner'])),float).T
            for case in pose_cases:
                b=case['bodies'][row['owner']];after=ik.pose_matrix(b['position_m'],b['quaternion_wxyz'])
                item=moved(row,after@np.linalg.inv(before));item['passive_t_s']=case['t_s'];scene.append(item)
    scene_low=np.asarray([r['low'] for r in scene]);scene_high=np.asarray([r['high'] for r in scene])
    robots=[r for r in colliders if r['role']=='robot'];initial=model.poses(spec['initial_joint_positions_rad'])
    current=dict(spec['initial_joint_positions_rad']);plan=read(plan_path);samples=[];pairs=[]
    for step,action in enumerate(plan['steps']):
        end,_=base.validate_action(action,spec['joints'],current)
        for u in np.linspace(0,1,25):
            fraction=float(u*u*(3-2*u))
            q={n:current[n] if fraction==0 or current[n]==end[n] else end[n] if fraction==1 else current[n]+fraction*(end[n]-current[n]) for n in current}
            poses=model.poses(q);count=0
            for original in robots:
                a=moved(original,poses[original['owner']]@np.linalg.inv(initial[original['owner']]))
                possible=np.flatnonzero(np.all(np.minimum(a['high'],scene_high)>=np.maximum(a['low'],scene_low)-1e-8,axis=1))
                for index in possible:
                    b=scene[index]
                    outer=audit.convex_intersection_radius(a['outer'],b['outer'])
                    if outer<=1e-7:continue
                    inner=audit.convex_intersection_radius(a['inner'],b['inner']);count+=1
                    pairs.append(dict(step=step,fraction=float(u),robot_body=a['owner'],robot_collider=a['path'],
                        scene_body=b['owner'],scene_collider=b['path'],scene_role=b['role'],passive_t_s=b.get('passive_t_s'),
                        inner_intersection_radius_m=inner,outer_intersection_radius_m=outer))
            samples.append(dict(step=step,fraction=float(u),intersecting_pairs=count))
        current=end
    forbidden=[r for r in pairs if r['scene_role']=='table' or not r['robot_body'].startswith('/World/Robot/RightHand/')]
    report=dict(status='CPU_PATH_INPUT_HULL_DIAGNOSIS',source=spec['number'],samples=samples,intersections=pairs,
        table_or_nonright_hand_intersections=forbidden,native_robot_colliders=len(robots),disabled_colliders=disabled,
        maximum_input_intersection_radius_m=max((r['outer_intersection_radius_m'] for r in pairs),default=0),
        inputs=[common.artifact(candidate/'g1_candidate.json'),common.artifact(plan_path),common.artifact(__file__)],
        passive_pose_mode='all_observed_post_one_second_poses' if envelope is not None else 'static_one_second_baseline',
        passive_pose_cases=len(pose_cases),
        scope='25 smooth native interpolation samples per step against every declared measured passive pose case and shorter support; an engineering input-hull screen, not a claim of static bodies or a continuous/self-collision/cooked-hull/force certificate.',
        model_calls=0,new_simulations=0,native_qualification=False)
    common.write(out,report)
    common.require(not forbidden,'Authored approach intersects support or a non-right-hand body; retain diagnosis before native')
    return report


def prepare(number,passive,reference_package,out,passive_pose_mode='static'):
    common.require(number in ALLOWED and not out.exists(),'Exact assigned source and fresh output required')
    ownplan=read(passive/'plan.json');manifest=read(ownplan['manifest']['path']);producer=Path(manifest['producer_root'])
    common.require(ownplan['source']==number and manifest['producer_commit']==PRODUCERS[number==410],'Wrong own frozen native producer')
    os.environ['PRB_ARCTIC_REGISTRY_B05']='1'
    if number==410:os.environ['PRB_ARCTIC_REGISTRY_PRIMARY410']='1'
    sys.path.insert(0,str(producer/'scripts'))
    import arctic_frozen_control_launcher as frozen
    import arctic_g1_kinematics as ik
    import prepare_arctic_g1_candidate as base
    import arctic_g1_grasp_run as worker
    import author_arctic_g1_reset_pose as reset
    import author_arctic_g1_placement as placement
    import audit_arctic_g1_initial_collisions as audit
    from arctic_control_relocation import exact_source
    from pxr import Usd,UsdGeom
    frozen.read_manifest(ownplan['manifest']['path'],ownplan['manifest']['sha256'])
    ownjob=read(passive/'no_action_job/job.json')
    common.require(ownjob['candidate_spec']==ownplan['candidate'],
                   'Passive baseline belongs to another same-source candidate')
    frozen.verify_receipt(manifest,passive/'executed_origins.json',ownjob)
    guard=read(passive/'guard01/guard.json')
    common.require(guard['status']=='exited' and guard['child_exit_code']==0 and guard['stop_reason'] is None,'Own passive infrastructure incomplete')
    parent=common.verify(ownplan['candidate']).parent;ownspec=base.preflight(parent)
    common.require(ownspec['number']==number and ownspec['source']['source_sample']['sample_id']==ALLOWED[number],'Wrong exact source identity')
    source_proof=exact_source(ownspec,producer)
    ref=read(reference_package);reference=Path(ref['candidate']);oldmodel,old=ik.load_candidate(reference)
    common.require(old['number']==406,'Engineering prior must be the independently measured406 control')
    refep=reference_package.parent/'native_controls_run01/positive_episode'
    reference_job_path=Path(ref['jobs']['positive'])/'job.json';reference_job=read(reference_job_path)
    common.require(reference_job['candidate_spec']==ref['candidate_spec']==common.artifact(reference/'g1_candidate.json')
                   and ref['scene']==common.artifact(reference/old['scene']),
                   'Engineering prior baseline and FK candidate differ')
    reference_manifest=frozen.read_manifest(ref['producer_manifest']['path'],ref['producer_manifest']['sha256'])
    frozen.verify_receipt(reference_manifest,refep.parent/'positive_executed_modules.json',reference_job)
    for r in (ref['candidate_spec'],ref['scene'],ref['original_candidate']):common.verify(r)
    oldrow,oldreport=read_baseline(refep,406)
    common.require(oldreport['job']==common.artifact(reference_job_path) and oldreport['mode']=='positive',
                   'Reference verification belongs to another condition')
    common.require(oldreport['strict_task_outcome']=='PASS' and oldreport['physical_quality']['status']=='PASS','Reference406 has not passed its own positive task/physical control')
    common.require(passive_pose_mode in ('static','envelope'),'Unknown engineering pose mode')
    ownrow,ownreport,ownframes=read_baseline(passive/'no_action_episode',number,
        require_static=passive_pose_mode=='static',include_frames=True)
    common.require(ownreport['mode']=='no_action' and ownreport['job']==common.artifact(passive/'no_action_job/job.json'),'Wrong own passive mode/job')
    body=old['object_bodies'][0]
    def pose(row):
        b=row['bodies'][body];return ik.pose_matrix(b['position_m'],b['quaternion_wxyz'])
    delta=pose(ownrow)@np.linalg.inv(pose(oldrow))
    feature_file=STAGING/'source406_middle_search03/cpu_fit.json'
    feature=read(feature_file)['results'][0]['pair']['points'][0]
    feature=np.asarray(feature)@delta[:3,:3].T+delta[:3,3]
    # A private module copy extends only the engineering helper's source-ID
    # allowlist. Native producer globals, source adapters and checkers never change.
    support_path=producer/'scripts/prepare_arctic_g1_box_grab.py'
    # Execute the checked bytes directly; a stale timestamp-valid pyc must not
    # substitute other code for the source recorded in the producer manifest.
    support,original_allowlist=private_support_author(support_path,manifest['files']['scripts/prepare_arctic_g1_box_grab.py'],number)
    primary_support_adapter=None
    if number==410:
        # New raw-object410 has no historical family field. Use its explicit
        # source verifier and geometry reader, returning the original spec
        # unchanged; never manufacture a historical replay binding.
        adapter_path=Path(__file__).with_name('arctic_persona20_primary410_support.py')
        adapter_bytes=adapter_path.read_bytes();adapter=types.ModuleType('_primary410_box_support')
        adapter.__file__=str(adapter_path)
        exec(compile(adapter_bytes,str(adapter_path),'exec'),adapter.__dict__)
        support.inspect=adapter.inspect
        primary_support_adapter=common.artifact(adapter_path)
    out.mkdir(parents=True)
    support.author_support(parent,out/'support',feature)
    reset.author(out/'support',out/'reference_reset',joint_targets_rad=old['initial_joint_positions_rad'])
    ownmodel,_=ik.load_candidate(out/'reference_reset');wrist=old['hand_mounts']['right']['wrist_body']
    desired=delta@oldmodel.forward(old['initial_joint_positions_rad'],wrist)
    yaw=yaw_change(delta,oldmodel.world_from_base,ownmodel.world_from_base)
    placement.author(out/'reference_reset',out/'placement',neutral_wrist_position_m=desired[:3,3].tolist(),yaw_delta_degrees=yaw)
    model,spec=ik.load_candidate(out/'placement');target=ik.matrix_pose(desired)
    reset_fit=model.solve(spec['initial_joint_positions_rad'],target['position_m'],target['orientation_wxyz'],body=wrist,
        position_tolerance_m=1e-6,orientation_tolerance_rad=1e-5,restarts=1,max_nfev=500)
    common.require(reset_fit['success'],'Own initial native arm IK unreached')
    reset.author(out/'placement',out/'candidate',joint_targets_rad=reset_fit['joint_targets_rad'])
    model,spec=ik.load_candidate(out/'candidate');current=dict(spec['initial_joint_positions_rad']);prior=dict(old['initial_joint_positions_rad'])
    oldjob=read(Path(ref['jobs']['positive'])/'job.json');oldplan=read(common.verify(oldjob['motor_plan_file']))
    plan=copy.deepcopy(oldplan);fits=[]
    for i,action in enumerate(plan['steps']):
        prior,_=base.validate_action(oldplan['steps'][i],old['joints'],prior)
        target=ik.matrix_pose(delta@oldmodel.forward(prior,wrist));seed=dict(current);seed.update(action['joint_targets_rad'])
        fit=model.solve(seed,target['position_m'],target['orientation_wxyz'],body=wrist,
            position_tolerance_m=1e-6,orientation_tolerance_rad=1e-5,restarts=1,max_nfev=500)
        common.require(fit['success'],f'Own arm waypoint{i} unreached')
        action['joint_targets_rad'].update(fit['joint_targets_rad']);current,_=base.validate_action(action,spec['joints'],current);fits.append(fit)
    common.require(fixed_scene_properties(Usd.Stage.Open(str(parent/ownspec['scene'])))==
                   fixed_scene_properties(Usd.Stage.Open(str(out/'candidate'/spec['scene']))),'Nonrobot/nonsupport scene properties changed')
    initial=audit.audit(out/'candidate');common.write(out/'initial_collision_audit.json',initial)
    common.require(initial['status']=='NO_POSITIVE_VOLUME_ROBOT_SCENE_INPUT_OVERLAP','Own initial collision screen rejected')
    wrong=copy.deepcopy(plan)
    for a in wrong['steps']:
        for n in a['joint_targets_rad']:
            if n.startswith(('right_index_','right_middle_','right_ring_','right_pinky_','right_thumb_')):a['joint_targets_rad'][n]=0.
    body_poses={n:ownrow['bodies'][n] for n in spec['object_bodies']}
    envelope=None
    if passive_pose_mode=='envelope':
        # These mildly rocking boxes are not static clones. Keep the exact1s
        # target seed, but screen every observed later pose rather than silently
        # increasing the static gate. Native own controls remain authoritative.
        envelope=[dict(t_s=row['t'],bodies={n:row['bodies'][n] for n in spec['object_bodies']})
            for row in ownframes if row['t']>=ownrow['t']]
        common.require(envelope,'No recorded passive pose envelope')
        common.require(common.sha(passive/'no_action_episode/trace.jsonl.gz')==ownreport['trace_sha256'],
                       'Own passive trace changed during preparation')
        common.write(out/'passive_pose_envelope.json',dict(source=number,
            original_trace=common.artifact(passive/'no_action_episode/trace.jsonl.gz'),
            baseline_time_s=ownrow['t'],poses=envelope,frames_dropped_inside_interval=0,
            scope='Every raw post1s measured passive pose; not a static-body or future dynamics guarantee'))
    for name,value in [('positive',plan),('wrong_action',wrong)]:
        common.write(out/(name+'_motor_plan.json'),value)
        screen(out/'candidate',out/(name+'_motor_plan.json'),body_poses,out/(name+'_path.json'),(ik,base,audit,Usd,UsdGeom),envelope)
    rows=[]
    for mode in ('positive','no_action','wrong_action'):
        job=out/(mode+'_job');motor=None if mode=='no_action' else out/(mode+'_motor_plan.json')
        worker.prepare(out/'candidate',job,mode=mode,motor_plan=motor,selected='right_middle_elastomer',opposing='right_thumb_elastomer',part='base');rows.append({'job':str(job)})
    common.write(out/'source_control_conditions.json',rows)
    common.require(common.sha(passive/'no_action_episode/trace.jsonl.gz')==ownreport['trace_sha256']
                   and common.sha(refep/'trace.jsonl.gz')==oldreport['trace_sha256'],
                   'A qualified passive/reference trace changed before preparation closed')
    common.write(out/'preparation.json',dict(status='CPU_OWN_BOX_CONTROLS_READY_REQUIRES_NATIVE_PFF',source=number,
        source_id=ALLOWED[number],candidate=common.artifact(out/'candidate/g1_candidate.json'),exact_source=source_proof,
        reference_package=common.artifact(reference_package),reference_positive=common.artifact(refep/'verification.json'),
        own_passive=common.artifact(passive/'no_action_episode/verification.json'),
        inputs=[common.artifact(p) for p in (Path(__file__),feature_file,passive/'executed_origins.json',reference_package,oldjob['motor_plan_file']['path'])],
        native_base_transform=delta.tolist(),authored_robot_yaw_change_deg=yaw,reset_ik=reset_fit,waypoint_ik=fits,
        private_support_author_scope=dict(source=common.artifact(support_path),original_ids=original_allowlist,local_copy_ids=[number],native_module_globals_modified=False,
            primary410_geometry_adapter=primary_support_adapter,historical_family_fields_injected=False),
        passive_pose_mode=passive_pose_mode,passive_pose_envelope=None if envelope is None else common.artifact(out/'passive_pose_envelope.json'),
        original_source_arrays_changed=False,original_object_properties_changed=False,original_criteria_changed=False,
        source_persona_outcome='NOT_VALIDATED',new_simulations=0,model_calls=0,reference_outcomes_inherited=False))
    print(json.dumps(dict(status='CPU_OWN_BOX_READY_FOR_FRESH_CONTROLS',source=number,candidate=str(out/'candidate'))))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--number',type=int,choices=sorted(ALLOWED),required=True)
    for n in ('passive','reference-package','out'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--passive-pose-mode',choices=('static','envelope'),default='static',
                   help='Explicit envelope screens every observed post1s pose; native task/physical gates remain unchanged.')
    a=p.parse_args();prepare(a.number,a.passive.resolve(),a.reference_package.resolve(),a.out.resolve(),a.passive_pose_mode)
