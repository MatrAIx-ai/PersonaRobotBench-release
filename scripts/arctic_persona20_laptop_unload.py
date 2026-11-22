"""One source413 CPU-only normal-release proxy; never a force calibration.

The original final32 rows fix median cooked-polygon9 penetration h and skin
force F. Release h*(1-1.5/F) once, without clipping/search. Append one2s thumb
action; preserve the complete original plans, scene, damping and all criteria.
"""
from __future__ import annotations
import argparse
import copy
import gzip
import hashlib
import importlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import types
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

S=Path('/home/haichao/code/persona_pilot_staging/validation_runs')
OLD=S/'arctic_persona20_20261114/source413_cross_controls03'
PACKAGE_SHA='eb18fa8167d0c9ad2021bd8f97f516286aca33baf318d7a24e58f8dd0494903d'
TRACE_SHA='a15d2b29f18a2076ecb8e072e002048fcd94be3b080ed477fad66b5a68eb4592'
VERIFICATION_SHA='d60c7f88f2344f46b22dbe3e8ee4ad279f457a16cd309be125ce66dd0e4c1b1d'
COOKED=S/'arctic_package_expansion_20261113_cpu04/clip413/native_laptop_prepare01/cooked_geometry_readback03/episode/cooked_geometry.json'
COOKED_SHA='bf7dbd555235ab356cf9c9e3f3fb3155456a4c01bebbb79eaf9c36f3e39d8022'
PREFIX=S/'arctic413_thumb_inset_path_cpu_20261114_run04/proof.json'
PREFIX_SHA='47fd0b41e21ae14f2ebc10b6d6c2a6f3b3d21fcabd1881585b36fd6df5809fb1'
PRODUCER=Path('/home/haichao/code/PersonaRobotBench-arctic-laptop-cross-part-model-producer-20261114')
COMMIT='208d70f8efc18366d4c17597027f3c98f14dad71'
THUMB=('right_thumb_CMC_FE','right_thumb_CMC_AA','right_thumb_MCP_FE','right_thumb_MCP_AA','right_thumb_IP')
TARGET_N=1.5
DURATION_S=2.


def require(ok,message):
    if not ok:raise ValueError(message)


def artifact(path):
    path=Path(path).resolve();raw=path.read_bytes();return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def verify(ref):require(artifact(ref['path'])==ref,'Input changed: '+ref['path'])


def read(path,refs,expected=None):
    path=Path(path).resolve();raw=path.read_bytes();ref=dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
    require(expected is None or ref['sha256']==expected,'Pinned input changed: '+str(path));refs.append(ref);return json.loads(raw)


def write(path,value):
    with Path(path).open('x')as stream:json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')


def release_distance(penetrations,forces):
    require(len(penetrations)==len(forces)==32,'Exactly original final32 rows, no trimming')
    h=np.asarray(penetrations,float);f=np.asarray(forces,float)
    require(np.isfinite(h).all()and np.isfinite(f).all()and np.min(h)>0 and np.min(f)>0,'Every fixed-tail row needs positive penetration/contact')
    hm,fm=float(np.median(h)),float(np.median(f));require(fm>TARGET_N,'Measured median force does not exceed fixed engineering setpoint')
    release=hm*(1-TARGET_N/fm)
    require(0<release<=.001,'Release must be positive and <=1mm; never clamp or change setpoint')
    return hm,fm,release


def append_thumb_action(plan,targets):
    require(set(targets)==set(THUMB) and np.isfinite(list(targets.values())).all(),'Exactly five finite thumb targets required')
    require(set(plan)=={'schema_version','steps'},'Original raw plan required')
    result=copy.deepcopy(plan);result['steps'].append(dict(joint_targets_rad=dict(targets),duration_s=DURATION_S))
    require(result['steps'][:-1]==plan['steps'],'Original prefix changed');return result


def pose(body):
    q=body['quaternion_wxyz'];m=np.eye(4);m[:3,:3]=Rotation.from_quat([*q[1:],q[0]]).as_matrix();m[:3,3]=body['position_m'];return m


def world(vertices,matrix):return np.asarray(vertices)@matrix[:3,:3].T+matrix[:3,3]


def raw_poses(model,q,axes):
    require(set(q)==set(model.limits)and np.isfinite(list(q.values())).all(),'Complete finite measured/stress q required')
    poses={model.base_body:model.world_from_base.copy()}
    for body,other,joint,forward in model.order:
        motion=np.eye(4)
        if joint['kind']=='revolute':motion[:3,:3]=Rotation.from_rotvec(axes[joint['axis']]*q[joint['name']]).as_matrix()
        change=joint['frame0']@motion@joint['frame1_inverse'];poses[other]=poses[body]@(change if forward else np.linalg.inv(change))
    return poses


def full_bottom_mode(center,base_equations,normal,patch):
    lower=base_equations[np.argmin(base_equations[:,2])];side=base_equations[base_equations[:,2]>-.9]
    require(lower[2]<-.99 and len(side)>0,'Actual BASE underside plane unavailable')
    require(float(np.max(side[:,:3]@center+side[:,3]))<=1e-8,'Cooked pad centroid outside finite BASE bottom')
    require(float(normal@lower[:3])<=-.99,'Cooked skin does not oppose actual bottom')
    normals=np.asarray(patch.get('normals'),float);require(normals.ndim==2 and normals.shape[1]==3 and len(normals)>0 and np.isfinite(normals).all(),'Missing real patch normals')
    lengths=np.linalg.norm(normals,axis=1);require(np.min(lengths)>0,'Undefined contact normal')
    require(np.min(normals@lower[:3]/lengths)>=.999,'Contact is not the bottom-face mode; bevel reference rejected')
    require(patch.get('valid')is True and patch.get('force_vector_reference')=='force_on_object_in_world_axes','Real valid world-force patch required')
    points=np.asarray(patch.get('points'),float)
    require(points.shape==normals.shape and np.isfinite(points).all(),'Missing finite real contact points')
    require(float(np.max(points@side[:,:3].T+side[:,3]))<=1e-6,'Actual contact lies outside finite bottom-face footprint')
    return lower,float(-center@lower[:3]-lower[3]),float(-np.max(side[:,:3]@center+side[:,3]))


def frozen_imports(package,out):
    require(subprocess.check_output(['git','rev-parse','HEAD'],cwd=PRODUCER,text=True).strip()==COMMIT and not subprocess.check_output(['git','status','--porcelain'],cwd=PRODUCER),'Exact clean208d producer required')
    raw=Path(package['producer_manifest']['path']).read_bytes();require(hashlib.sha256(raw).hexdigest()==package['producer_manifest']['sha256'],'Producer manifest changed');manifest=json.loads(raw)
    require(manifest['producer_commit']==COMMIT and Path(manifest['producer_root'])==PRODUCER,'Foreign producer manifest')
    record=manifest['files']['scripts/arctic_frozen_control_launcher.py'];verify(record);raw=Path(record['path']).read_bytes();require(hashlib.sha256(raw).hexdigest()==record['sha256'],'Bootstrap changed')
    helper=types.ModuleType('_checked_unload_bootstrap');helper.__file__=record['path'];exec(compile(raw,record['path'],'exec'),helper.__dict__)
    helper.read_manifest(package['producer_manifest']['path'],package['producer_manifest']['sha256'])
    root=Path(__file__).resolve().parents[1];sys.path[:]=[str(PRODUCER/'scripts'),str(PRODUCER),*[p for p in sys.path if p and not Path(p).resolve().is_relative_to(root)]]
    recorder=helper.OriginRecorder(manifest,out/'cpu_executed_sources.json');helper.reject_preloaded(recorder);sys.meta_path.insert(0,helper.OriginFinder(recorder));os.environ['PRB_ARCTIC_REGISTRY_B05']='1'
    modules=[importlib.import_module(n)for n in ('arctic_g1_grasp_run','arctic_g1_kinematics','prepare_arctic_g1_candidate','audit_arctic_g1_initial_collisions','prepare_arctic_frozen_controls')]
    return (*modules,helper,manifest,recorder)


def cooked_geometry(value,thumb):
    local={};feature=None
    for item in value['colliders']:
        require(len(item['convexes'])==1,'No combined cooked bodies')
        c=item['convexes'][0];vertices=world(c['vertices_mesh_m'],np.asarray(item['mesh_to_body_row_matrix']).T);local[item['body']]=vertices
        if item['body']==thumb:
            p=c['polygons'][9];points=vertices[c['indices'][p['index_base']:p['index_base']+p['num_vertices']]];center=points.mean(0);normal=np.sum(np.cross(points-center,np.roll(points,-1,axis=0)-center),axis=0);normal/=np.linalg.norm(normal)
            if normal@(center-vertices.mean(0))<0:normal=-normal
            require(np.max(abs((points-center)@normal))<1e-8 and np.max((vertices-center)@normal)<1e-8,'Original cooked polygon9 not supporting planar facet')
            feature=dict(body=thumb,cooked_polygon_index=9,point_body_m=center.tolist(),normal_body=normal.tolist())
    require(feature is not None,'Exact cooked thumb feature missing');return local,feature


def verify_cooked_inputs(value,candidate,spec,refs):
    """Reuse measured hulls only when their original native mesh/body definition matches."""
    from pxr import Usd,UsdGeom
    for key in ('candidate','scene','diagnostic_source'):verify(value[key]);refs.append(value[key])
    oldspec=read(value['candidate']['path'],refs)
    require(oldspec['number']==spec['number']==413 and oldspec['original_checker']==spec['original_checker'],'Cooked readback belongs to another source/checker')
    for ref in oldspec['asset_dependencies']:verify(ref);refs.append(ref)
    old=Usd.Stage.Open(value['scene']['path']);new=Usd.Stage.Open(str(candidate/spec['scene']));oc,nc=UsdGeom.XformCache(),UsdGeom.XformCache();checks=[]
    for row in value['colliders']:
        require(row['valid'] is True and row['result'].endswith('RESULT_VALID'),'Invalid native cooked readback')
        a,b=old.GetPrimAtPath(row['path']),new.GetPrimAtPath(row['path']);require(a and b,'Cooked native collider missing')
        def attrs(p):return {x.GetName():(str(x.GetTypeName()),repr(x.Get()))for x in p.GetAttributes()}
        require(a.GetTypeName()==b.GetTypeName() and a.GetAppliedSchemas()==b.GetAppliedSchemas() and attrs(a)==attrs(b),'Cooked native geometry attributes changed')
        rel=[]
        for stage,cache,prim in ((old,oc,a),(new,nc,b)):
            mesh=np.asarray(cache.GetLocalToWorldTransform(prim),float).T;body=np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(row['body'])),float).T;rel.append(np.linalg.inv(body)@mesh)
        require(np.allclose(rel[0],rel[1],atol=1e-10,rtol=0) and np.allclose(rel[0],np.asarray(row['mesh_to_body_row_matrix']).T,atol=1e-10,rtol=0),'Cooked body-local geometry transform changed')
        checks.append(dict(collider=row['path'],body=row['body'],native_attributes_equal=True,body_local_geometry_equal=True))
    return checks


def state_after(spec,plan):
    q=dict(spec['initial_joint_positions_rad'])
    for action in plan['steps']:q.update(action['joint_targets_rad'])
    return q


def properties(stage):
    return {str(p.GetPath()):dict(type=str(p.GetTypeName()),schemas=list(p.GetAppliedSchemas()),attrs={a.GetName():(str(a.GetTypeName()),repr(a.Get()))for a in p.GetAttributes()},rels={r.GetName():list(map(str,r.GetTargets()))for r in p.GetRelationships()})for p in stage.Traverse()}


def prepare(out):
    require(not out.exists(),'Fresh output required');refs=[];package=read(OLD/'package.json',refs,PACKAGE_SHA);out.mkdir(parents=True);shutil.copyfile(__file__,out/'generator.py')
    try:
        worker,ik,base,audit,controls,helper,manifest,recorder=frozen_imports(package,out);controls.verify_package(OLD/'package.json',PACKAGE_SHA)
        candidate=Path(package['candidate']);model,spec=ik.load_candidate(candidate);require(spec['number']==413 and spec['source']['source_sample']['sample_id']=='s07/laptop_grab_01','Exact source413 required')
        refs.extend([artifact(candidate/'g1_candidate.json'),artifact(candidate/spec['scene']),artifact(__file__),*spec['asset_dependencies']]);jobs={r:read(Path(package['jobs'][r])/'job.json',refs)for r in ('positive','wrong_action','no_action')}
        plans={r:read(jobs[r]['motor_plan_file']['path'],refs,jobs[r]['motor_plan_file']['sha256'])for r in ('positive','wrong_action')}
        require([x['duration_s']for x in plans['positive']['steps']]==[4.,4.,3.] and len(plans['wrong_action']['steps'])==1,'Exact unchanged03 prefixes required')
        ep=OLD/'native_controls_run01/positive_episode';verification=read(ep/'verification.json',refs,VERIFICATION_SHA);raw=ep/'trace.jsonl.gz';trace_bytes=raw.read_bytes();refs.append(dict(path=str(raw.resolve()),bytes=len(trace_bytes),sha256=hashlib.sha256(trace_bytes).hexdigest()));require(refs[-1]['sha256']==TRACE_SHA==verification['trace_sha256'],'Own03 trace identity changed')
        require(verification['strict_task_outcome']=='FAIL'and verification['physical_quality']['status']=='FAIL','Original03 F/F must remain')
        events=read(ep/'motor_execution_events.json',refs)['events'];require([e['action']for e in events]==plans['positive']['steps'],'Original actual action sequence differs')
        with gzip.GzipFile(fileobj=io.BytesIO(trace_bytes))as stream:rows=[json.loads(line)for line in stream]
        require(len(rows)==840 and all(r['contact_measurements_valid'] and not any(r['object_sleep_states'].values())for r in rows),'Complete840 awake valid raw rows required')
        tail=rows[-32:];require(all(r['phase']=='final_hold'for r in tail)and all(b['observed_physics_step_callbacks']-a['observed_physics_step_callbacks']==4 and b['t']>a['t']for a,b in zip(rows,rows[1:])),'Fixed full raw sequence/tail changed')
        thumb=spec['hand_links']['right']['right_thumb_elastomer'];index=spec['hand_links']['right']['right_index_elastomer'];dp=spec['hand_links']['right']['right_thumb_DP'];bottom,top=spec['object_bodies'];cooked=read(COOKED,refs,COOKED_SHA);cooked_checks=verify_cooked_inputs(cooked,candidate,spec,refs);local,feature=cooked_geometry(cooked,thumb);point=np.array(feature['point_body_m']);normal=np.array(feature['normal_body']);measurement=[]
        for r in tail:
            binding=r['cross_part_binding'];require(binding['opposing_body']==thumb and binding['opposing_object_body']==bottom and binding['selected_body']==index and binding['selected_object_body']==top,'Original fixed pair changed')
            matrix=pose(r['bodies'][thumb]);center=world(point[None,:],matrix)[0];eq=ConvexHull(world(local[bottom],pose(r['bodies'][bottom]))).equations;patch=r['explicit_hand_body_other_part_contact_patches'][bottom][thumb]
            require(patch['body_pair']==[bottom,thumb],'Foreign force patch');lower,h,margin=full_bottom_mode(center,eq,matrix[:3,:3]@normal,patch)
            measurement.append(dict(t=r['t'],h_m=h,skin_force_N=patch['normal_force_N'],base_bottom_outward_normal=lower[:3].tolist(),side_margin_m=margin,DP_force_N=r['explicit_hand_body_other_part_contact_patches'][bottom][dp]['normal_force_N'],index_force_N=r['selected_contact_patch']['normal_force_N'],original_skin_slip_m_s=patch['slip_speed_m_s']))
        h,force,release=release_distance([x['h_m']for x in measurement],[x['skin_force_N']for x in measurement]);direction=np.median([x['base_bottom_outward_normal']for x in measurement],axis=0);direction/=np.linalg.norm(direction)
        q=state_after(spec,plans['positive']);initial_pose=model.poses(q)[thumb];startpoint=world(point[None,:],initial_pose)[0];startnormal=initial_pose[:3,:3]@normal;target=startpoint+release*direction
        bounds=np.array([model.limits[n]for n in THUMB]);seed=np.array([q[n]for n in THUMB])
        def metrics(x):
            p=model.poses({**q,**dict(zip(THUMB,x))})[thumb];return world(point[None,:],p)[0],p[:3,:3]@normal
        def residual(x):
            p,n=metrics(x);return np.r_[(p-target)/.0002,(n-startnormal)/.025,(x-seed)*.001]
        fit=least_squares(residual,seed,bounds=(bounds[:,0],bounds[:,1]),max_nfev=400,xtol=1e-12,ftol=1e-12,gtol=1e-12);solved,n=metrics(fit.x);poserr=float(np.linalg.norm(solved-target));angle=float(np.arccos(np.clip(n@startnormal,-1.,1.)))
        fit_record=dict(h_median_m=h,skin_force_median_N=force,engineering_setpoint_N=TARGET_N,release_m=release,direction_world=direction.tolist(),feature=feature,old_command_point_world_m=startpoint.tolist(),target_point_world_m=target.tolist(),achieved_point_world_m=solved.tolist(),position_error_m=poserr,normal_change_rad=angle,targets_rad=dict(zip(THUMB,map(float,fit.x))),joint_delta_rad=dict(zip(THUMB,map(float,fit.x-seed))),solver_nfev=fit.nfev,normal_preservation_author_tolerance_rad=.025,position_author_tolerance_m=.0002,force_calibration=False)
        write(out/'fixed_tail_measurements.json',measurement);write(out/'geometric_proxy_fit.json',fit_record)
        require(fit.success and poserr<=.0002 and angle<=.025,'One fixed IK failed; do not change target or search')
        newplans={role:append_thumb_action(plan,fit_record['targets_rad'])for role,plan in plans.items()}
        for role,p in newplans.items():worker.validate_plan(p,spec);write(out/(role+'_motor_plan.json'),p)
        # Reuse only the exact unchanged old geometrical prefix; new continuation
        # is screened below against every one of the32 actual final object poses.
        prefix=read(PREFIX,refs,PREFIX_SHA)
        for r in prefix['inputs']+prefix['artifacts']:verify(r);refs.append(r)
        for role,name in [('positive','positive_motor_plan.json'),('wrong_action','wrong_action_motor_plan.json')]:
            old=read(PREFIX.parent/name,refs);require(old['steps']==plans[role]['steps'],'Prior path does not cover exact original command prefix')
        oldspec_ref=next(r for r in prefix['inputs']if r['path'].endswith('candidate/g1_candidate.json'));oldspec=read(oldspec_ref['path'],refs);oldscene=Path(oldspec_ref['path']).parent/oldspec['scene']
        from pxr import Usd
        before,after=properties(Usd.Stage.Open(str(oldscene))),properties(Usd.Stage.Open(str(candidate/spec['scene'])));require(set(before)==set(after),'Prefix geometry prim inventory differs');delta=[]
        for p in before:
            a,b=before[p],after[p];require(all(a[k]==b[k]for k in ('type','schemas','rels'))and set(a['attrs'])==set(b['attrs']),'Prefix native geometry/relationships differ')
            delta.extend((p,k)for k in a['attrs']if a['attrs'][k]!=b['attrs'][k])
        require(sorted(delta)==sorted((spec['joints'][n]['path'],'drive:angular:physics:damping')for n in THUMB),'Prior geometry differs beyond retained fiveD')
        screen=screen_paths(model,spec,candidate,plans,newplans,rows,tail,local,feature,audit,ik,out)
        require(not screen['forbidden_table_or_nonhand'] and screen['wrong_action_overlap_count']==0,'Continuation intersects table/nonhand or wrong-action object; no alternate geometry')
        conditions=[]
        for role in ('positive','no_action','wrong_action'):
            motor=None if role=='no_action'else out/(role+'_motor_plan.json');fresh=worker.prepare(candidate,out/role,mode=role,motor_plan=motor,selected='right_index_elastomer',opposing='right_thumb_elastomer',part='top',cross_part_laptop_v2=True)
            for k in ('number','mode','sensors','reset_state','initial_settle_s','final_hold_s','clock','motor_interpolation','model_calls_allowed','cross_part_laptop_v2','control_scope','source_persona_outcome','designed_persona_outcome','original_numeric_task_thresholds_changed'):require(fresh[k]==jobs[role][k],'Original physical condition changed: '+k)
            if role=='no_action':require(fresh['motor_plan']==jobs[role]['motor_plan']==None,'Noaction changed')
            else:require(fresh['motor_plan']['steps'][:-1]==jobs[role]['motor_plan']['steps'],'Original actual prefix changed')
            conditions.append(dict(job=str(out/role)))
        write(out/'source_control_conditions.json',conditions)
        for r in refs:verify(r)
        helper.verify_receipt(manifest,out/'cpu_executed_sources.json',fresh)
        proof=dict(schema='arctic413.fixed_tail_geometric_unload_proxy/1',status='CPU_PREPARED_NOT_EXECUTED_NEW_OWN_PFF_REQUIRED',source=413,producer_commit=COMMIT,original_candidate=artifact(candidate/'g1_candidate.json'),original_scene=artifact(candidate/spec['scene']),original_task='FAIL',original_physical=verification['physical_quality'],candidate_scene_modified=False,source_arrays_thresholds_damping_unchanged=True,rule='median(h)*(1-1.5/median(Fn)); all original final32 complete-bottom skin rows; no clipping/search; one2s thumb-only append',fit=artifact(out/'geometric_proxy_fit.json'),measurements=artifact(out/'fixed_tail_measurements.json'),original_prefix_cpu_proof=artifact(PREFIX),prefix_scene_difference_only_original_five_damping=[list(x)for x in delta],path_screen=screen,source_conditions=artifact(out/'source_control_conditions.json'),jobs=[artifact(Path(c['job'])/'job.json')for c in conditions],generator=artifact(out/'generator.py'),executed_sources=artifact(out/'cpu_executed_sources.json'),inputs=refs,new_models=0,new_simulations=0,qualification=False,limitations=['Local linear penetration/force proxy is an unvalidated engineering hypothesis, not calibration to1.5N or a prediction of PASS.','The first1.5N approach crossing is a different bevel/DP-sharing mode and is not used.','Both the original DP load sharing and body/arm/controller coupling remain. Actual contact mode, load and slip may change.','All32 retained body poses are geometric stress references, not predictions of new dynamics. Actual-q stress uses unchanged measured errors without clamping.','Input/cooked hull sampling is not continuous collision, robot self-collision, or dynamic validation.','No force or finite-difference velocity substitutes for original SDK measurements. Original failed runs remain unchanged.'])
        proof['cooked_native_geometry_binding']=cooked_checks
        write(out/'proof.json',proof);print(json.dumps(dict(status=proof['status'],proof=artifact(out/'proof.json'),fit=fit_record,path_summary={k:v for k,v in screen.items()if k!='artifacts'}),indent=2))
    except Exception as exc:
        if not (out/'proof.json').exists():write(out/'proof.json',dict(status='CPU_BLOCKED_NO_ALTERNATIVE_TARGET',error_type=type(exc).__name__,error=str(exc),inputs=refs,new_simulations=0,new_models=0))
        raise


def screen_paths(model,spec,candidate,plans,newplans,rows,tail,local,feature,audit,ik,out):
    _,inventory,_,unsupported,_=audit.inventory(candidate);require(not unsupported,'Unscreened enabled colliders')
    q0=spec['initial_joint_positions_rad'];initial=model.poses(q0);robots=[];tables=[]
    for c in inventory:
        if c['role']=='robot':
            if c['owner']in local:
                v=world(local[c['owner']],initial[c['owner']]);eq=ConvexHull(v).equations;c={**c,'low':v.min(0),'high':v.max(0),'inner':eq,'outer':eq}
            robots.append(c)
        elif c['role']=='table':tables.append(c)
    def moved(c,m):
        corners=np.array([[x,y,z]for x in(c['low'][0],c['high'][0])for y in(c['low'][1],c['high'][1])for z in(c['low'][2],c['high'][2])]);v=world(corners,m);eq=c['outer'];normal=eq[:,:3]@m[:3,:3].T;return dict(c,low=v.min(0),high=v.max(0),outer=np.c_[normal,eq[:,3]-normal@m[:3,3]])
    obstacles=[]
    for r in tail:
        obs=list(tables)
        for b in spec['object_bodies']:
            v=world(local[b],pose(r['bodies'][b]));obs.append(dict(owner=b,role='object',low=v.min(0),high=v.max(0),outer=ConvexHull(v).equations))
        obstacles.append((r,obs))
    def collisions(poses,obs):
        found=[]
        for c in robots:
            a=moved(c,poses[c['owner']]@np.linalg.inv(initial[c['owner']]))
            for b in obs:
                if np.any(a['high']<b['low'])or np.any(b['high']<a['low']):continue
                radius=audit.convex_intersection_radius(a['outer'],b['outer'])
                if radius>1e-7:found.append(dict(robot_body=c['owner'],scene_body=b['owner'],radius_m=float(radius)))
        return found
    paths={};forbidden=[];wrong_count=0;max_pair={};stress_excursions={}
    for role in ('positive','wrong_action'):
        start=state_after(spec,plans[role]);end={**start,**newplans[role]['steps'][-1]['joint_targets_rad']};records=[]
        for frac in np.linspace(0.,1.,41):
            q={n:start[n]+float(frac)*(end[n]-start[n])for n in start};model.validate_q(q);command_poses=model.poses(q)
            for r,obs in obstacles:
                modes={'commanded':command_poses}
                if role=='positive':
                    errors=dict(zip(r['joint_names'],np.array(r['joint_positions'])-r['joint_targets_rad']));stress={n:q[n]+errors[n]for n in q};modes['retained_actual_q_error_stress']=raw_poses(model,stress,ik.AXES)
                    for n,value in stress.items():
                        lo,hi=model.limits[n];e=max(lo-value,value-hi,0.)
                        if e:stress_excursions[n]=max(stress_excursions.get(n,0.),e)
                for mode,poses in modes.items():
                    overlaps=collisions(poses,obs);record=dict(fraction=float(frac),actual_object_pose_t=r['t'],mode=mode,overlaps=overlaps);records.append(record)
                    for o in overlaps:
                        key=mode+'|'+o['robot_body']+'|'+o['scene_body'];max_pair[key]=max(max_pair.get(key,0.),o['radius_m'])
                        if o['scene_body']=='/World/Table'or not o['robot_body'].startswith('/World/Robot/RightHand/'):forbidden.append(dict(role=role,**record))
                    if role=='wrong_action':wrong_count+=len(overlaps)
            if round(float(frac)*40)%10==0:print(role,'append',round(float(frac),2),'screened',flush=True)
        write(out/(role+'_append_path.json'),records);paths[role]=artifact(out/(role+'_append_path.json'))
    return dict(robot_colliders=len(robots),original_prefix_reused_exact=True,continuation_samples_each=41,actual_object_pose_envelope_rows=32,positive_modes=['commanded','retained_actual_q_error_stress'],wrong_modes=['commanded'],forbidden_table_or_nonhand=forbidden,wrong_action_overlap_count=wrong_count,maximum_reported_overlaps_m=max_pair,measured_stress_joint_excursions_rad_not_clamped=stress_excursions,artifacts=paths,small_final_hand_overlap_not_used_as_an_extra_zero_overlap_gate=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args();prepare(a.out.resolve())
