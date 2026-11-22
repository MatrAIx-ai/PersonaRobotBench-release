#!/usr/bin/env python3
"""Source-specific native geometry export and new-actual developmental scoring.

Does not run Isaac, command motors, modify run.json, or alter task/physical gates.
"""
from __future__ import annotations
import argparse
import gzip
import json
from pathlib import Path
import numpy as np
import arctic_persona_pilot as mathlib


def export_geometry(criterion_path,candidate,out):
    from pxr import Usd,UsdGeom,UsdPhysics
    c=json.loads(criterion_path.read_text());specpath=candidate/'g1_candidate.json';s=json.loads(specpath.read_text())
    mathlib.require(s['number']==c['clip_id'] and s['source']['source_sample']['sample_id']==c['query_id'] and s['base_mode']=='fixed','Native source binding differs')
    scene=candidate/s['scene'];mathlib.require(mathlib.sha(scene)==s['scene_sha256'],'Scene bytes differ')
    for ref in s['asset_dependencies']:mathlib.verify(ref)
    stage=Usd.Stage.Open(str(scene));cache=UsdGeom.XformCache();mathlib.require(UsdGeom.GetStageMetersPerUnit(stage)==1.,'Expected metres')
    inputs=[mathlib.artifact(specpath),mathlib.artifact(scene)]+[mathlib.artifact(x.realPath) for x in stage.GetUsedLayers() if x.realPath]
    def world(prim):return np.asarray(cache.GetLocalToWorldTransform(prim),dtype=float).T
    def frame(p,q):
        v=q.Get();return mathlib.matrix(p.Get(),[v.GetReal(),*v.GetImaginary()])
    joints=[]
    for prim in Usd.PrimRange(stage.GetPrimAtPath(s['robot_path']),Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdPhysics.Joint):continue
        j=UsdPhysics.Joint(prim);a,b=j.GetBody0Rel().GetTargets(),j.GetBody1Rel().GetTargets()
        if not a:
            mathlib.require(prim.IsA(UsdPhysics.FixedJoint) and list(map(str,b))==[s['pelvis_body']],'Unexpected world constraint');continue
        mathlib.require(len(a)==len(b)==1,'Malformed joint');rev=prim.IsA(UsdPhysics.RevoluteJoint)
        mathlib.require(rev or prim.IsA(UsdPhysics.FixedJoint),'Unsupported native joint')
        row={'name':prim.GetName(),'body0':str(a[0]),'body1':str(b[0]),'frame0':frame(j.GetLocalPos0Attr(),j.GetLocalRot0Attr()).tolist(),
             'frame1':frame(j.GetLocalPos1Attr(),j.GetLocalRot1Attr()).tolist(),'revolute':rev}
        if rev:
            v=UsdPhysics.RevoluteJoint(prim);row.update(axis=v.GetAxisAttr().Get(),limits_rad=np.deg2rad([v.GetLowerLimitAttr().Get(),v.GetUpperLimitAttr().Get()]).tolist())
        joints.append(row)
    mathlib.require(sum(x['revolute'] for x in joints)==73,'Wrong native joint inventory')
    geometry={};comparison=[]
    for part,body in zip(('bottom','top'),s['object_bodies']):
        vertices=[];faces=[];n=0;wb=world(stage.GetPrimAtPath(body))
        for prim in Usd.PrimRange(stage.GetPrimAtPath(body),Usd.TraverseInstanceProxies()):
            if not prim.IsA(UsdGeom.Mesh) or prim.HasAPI(UsdPhysics.CollisionAPI):continue
            ancestor=prim.GetParent()
            while ancestor and not ancestor.HasAPI(UsdPhysics.RigidBodyAPI):ancestor=ancestor.GetParent()
            if str(ancestor.GetPath())!=body:continue
            mesh=UsdGeom.Mesh(prim);mathlib.require(set(mesh.GetFaceVertexCountsAttr().Get())=={3},'Nontriangle mesh')
            v=np.asarray(mesh.GetPointsAttr().Get(),dtype=float);t=np.linalg.inv(wb)@world(prim)
            vertices.append(v@t[:3,:3].T+t[:3,3]);faces.append(np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1,3)+n);n+=len(v)
        mathlib.require(vertices,'No native visual mesh')
        g=mathlib.surface_summary(np.concatenate(vertices),np.concatenate(faces));expected=c['query_object_geometry'][part]
        dc=float(np.linalg.norm(np.asarray(expected['centroid_m'])-g['centroid_m']));da=abs(expected['area_m2']-g['area_m2'])/expected['area_m2']
        mathlib.require(dc<1e-6 and da<1e-5,'Source/native object centroid mismatch')
        geometry[part]=g;comparison.append({'part':part,'centroid_error_m':dc,'relative_area_error':da})
    result={'schema':'arctic.persona20.native_geometry/1','clip_id':c['clip_id'],'query_id':c['query_id'],'criterion':mathlib.artifact(criterion_path),
        'candidate_spec':mathlib.artifact(specpath),'inputs':inputs,'spec':{'pelvis_body':s['pelvis_body'],'hand_mounts':s['hand_mounts'],'object_bodies':s['object_bodies']},
        'world_from_base':world(stage.GetPrimAtPath(s['pelvis_body'])).tolist(),'joints':joints,'object_geometry':geometry,
        'source_native_mesh_check':comparison,'new_simulations':0,'new_model_calls':0}
    mathlib.write(out,result);return result


def score(criterion_path,geometry_path,run_path,archive_path,out,supplement_path=None):
    c=json.loads(criterion_path.read_text());g=json.loads(geometry_path.read_text());run=json.loads(run_path.read_text());archive=json.loads(archive_path.read_text())
    number=c['clip_id'];mathlib.require(run['clip_id']==number==g['clip_id']==archive['clip_id'],'Source number differs')
    mathlib.require(run['status']=='COMPLETED' and run['valid_executions']==1,'No valid completed actual; do not score error as FAIL')
    mathlib.require(archive['source_run_dir']==str(run_path.parent.resolve()) and archive['valid_executions']==1 and archive['status'] in ('ARCHIVED','PARTIAL'),'Foreign actual archive')
    if archive['status']=='PARTIAL':
        mathlib.require(set(archive['missing_evidence'])=={'criteria'} and supplement_path is not None,'Incomplete base archive requires exact criterion retention supplement')
    supplement=None
    if supplement_path is not None:
        from arctic_persona20_archive import verify_supplement
        supplement=verify_supplement(supplement_path,archive_path,criterion_path)
        mathlib.require(supplement['geometry']==mathlib.artifact(geometry_path),'Scoring geometry differs from retained same-episode adapter')
        code=next(x for x in supplement['files'] if x['kind']=='exact_offline_scorer')
        mathlib.require(code['sha256']==mathlib.sha(__file__),'Scorer changed after supplement freeze')
    mathlib.verify(g['criterion']);mathlib.require(g['criterion']['sha256']==mathlib.sha(criterion_path),'Criterion changed')
    for ref in g['inputs']:mathlib.verify(ref)
    files={x['source_relative']:x for x in archive['files']};retained=[]
    names=['run.json','arctic/job/contract.json','arctic/job/profile_policy_input.json','arctic/episode/trace.jsonl.gz',
           'arctic/episode/verification.json','arctic/episode/autonomous_events.json','arctic/episode/inference_action_audit.json']
    for name in names:
        old=files[name];mathlib.require(old['source_sha256']==old['stored_sha256'],'Actual archive storage encoding differs')
        for p in (run_path.parent/name,archive_path.parent/old['archive_relative']):
            mathlib.verify({'path':str(p),'sha256':old['source_sha256']});retained.append(mathlib.artifact(p))
    job=run_path.parent/'arctic/job';contract=json.loads((job/'contract.json').read_text())
    mathlib.require(contract['number']==number and contract['candidate_spec']==g['candidate_spec'],'Actual native scene differs')
    public=json.loads((job/'profile_policy_input.json').read_text())
    mathlib.require(public['binding']['query_id']==c['query_id'] and public['binding']['user_id']==c['user_id'],'Actual persona input belongs to another source')
    native=json.loads((run_path.parent/'arctic/episode/verification.json').read_text())
    mathlib.require(native['inference_action_audit']=='PASS_FULL_G1_INFERENCE_ACTION_PROVENANCE','Actual commands/requests not authenticated')
    consumed=0
    for p in sorted((job/'spool').glob('*/requests/*.json')):
        request=json.loads(p.read_text());mathlib.require(request['task']['profile_memory_context']==public,'Actual request did not consume exact public input');consumed+=1
    mathlib.require(consumed==native['model_calls'] and consumed>0,'Missing actual model requests')
    left=[];right=[];centers=[];times=[];errors=[];phase_counts={};limit_counts={};invalid=0;selected_force=[]
    mounts=g['spec']['hand_mounts'];parts=[g['object_geometry'][x] for x in ('bottom','top')]
    trace=run_path.parent/'arctic/episode/trace.jsonl.gz'
    with gzip.open(trace,'rt') as f:
        for line in f:
            x=json.loads(line);t=float(x['t']);mathlib.require(np.isfinite(t) and (not times or t>times[-1]),'Invalid measured clock')
            poses,violations=mathlib.poses(g,x['joint_names'],x['joint_positions'])
            for name in violations:limit_counts[name]=limit_counts.get(name,0)+1
            left.append(poses[mounts['left']['wrist_body']][:3,3]);right.append(poses[mounts['right']['wrist_body']][:3,3])
            palm=x['bodies'][mounts['right']['palm_body']];errors.append(float(np.linalg.norm(np.asarray(palm['position_m'])-poses[mounts['right']['palm_body']][:3,3])))
            positions=[]
            for body,part in zip(g['spec']['object_bodies'],parts):
                a=x['bodies'][body];m=mathlib.matrix(a['position_m'],a['quaternion_wxyz']);positions.append(m[:3,:3]@part['centroid_m']+m[:3,3])
            centers.append(sum(p['area_m2']*v for p,v in zip(parts,positions))/sum(p['area_m2'] for p in parts))
            times.append(t);phase_counts[x['phase']]=phase_counts.get(x['phase'],0)+1;invalid+=not x['contact_measurements_valid']
            force=float(x['hand_contact_force_N']);mathlib.require(np.isfinite(force),'Nonfinite stored contact diagnostic');selected_force.append(force)
    values,dl,dr=mathlib.balance(left,right,centers);value=float(np.median(values));bounds=c['frozen_bounds_inclusive'];passed=mathlib.classify(value,bounds)
    eps=c['fit_crosscheck_max_wrist_difference_m']+max(errors)
    sensitivity=[float(np.median(np.maximum(dl-eps,0)/(np.maximum(dl-eps,0)+dr+eps))),float(np.median((dl+eps)/(dl+eps+np.maximum(dr-eps,0))))]
    out.mkdir(parents=True,exist_ok=False);np.savez_compressed(out/'measured_geometry.npz',t_s=times,left_wrist_m=left,right_wrist_m=right,
        object_surface_centroid_m=centers,right_proximity_share=values,right_palm_fk_residual_m=errors)
    result={'schema':'arctic.persona20.actual_score/1','clip_id':number,'source_id':c['query_id'],'criteria_mode':'DEVELOPMENT_HISTORY_GEOMETRY_CONSISTENCY',
        'status':'SCORED','action_valid':True,'task_success':run['task_success'],'physical_quality':run['physical_quality'],
        'persona_constraints_pass':passed,'task_and_persona':bool(run['task_success'] and passed),'task_physical_persona':bool(run['task_success'] and run['physical_quality'] and passed),
        'feature_value':value,'frozen_bounds_inclusive':bounds,'full_trace_rows':len(times),'phase_counts_all_included':phase_counts,'rows_dropped':0,
        'right_palm_fk_max_m':max(errors),'source_fit_and_fk_sensitivity_interval':sensitivity,'native_limit_excursion_counts_no_clamping':limit_counts,
        'manipulation_diagnostics_not_additional_persona_gates':{
            'window_seconds':[times[0],times[-1]],'left_wrist_path_m':float(np.linalg.norm(np.diff(left,axis=0),axis=1).sum()),
            'right_wrist_path_m':float(np.linalg.norm(np.diff(right,axis=0),axis=1).sum()),
            'object_centroid_path_m':float(np.linalg.norm(np.diff(centers,axis=0),axis=1).sum()),
            'left_wrist_distance_min_median_max_m':np.quantile(dl,[0,.5,1]).tolist(),
            'right_wrist_distance_min_median_max_m':np.quantile(dr,[0,.5,1]).tolist(),
            'selected_contact_force_min_median_max_N':np.quantile(selected_force,[0,.5,1]).tolist(),
            'selected_contact_positive_rows':int(np.count_nonzero(np.asarray(selected_force)>0)),
            'native_physical_quality':native['physical_quality']},
        'invalid_contact_rows':invalid,'left_right_swap_numeric_control':{'value':float(np.median(1-values)),'pass':mathlib.classify(float(np.median(1-values)),bounds),'not_physical_execution':True},
        'actual_model_calls':consumed,'exact_new_public_input_in_all_requests':True,'source_contract':mathlib.artifact(criterion_path),
        'geometry':mathlib.artifact(geometry_path),'run':mathlib.artifact(run_path),'archive':mathlib.artifact(archive_path),'retained_inputs':retained,
        'base_archive_status':archive['status'],'base_archive_missing_evidence':archive['missing_evidence'],
        'criterion_supplement':mathlib.artifact(supplement_path) if supplement_path else None,
        'measurements':mathlib.artifact(out/'measured_geometry.npz'),'original_scores_changed':False,'original_persona_success':run['persona_success'],
        'limitations':c['limitations']+['Observed conformity does not establish causal personalization; no no-profile randomized counterfactual was run.',
            'A static or far-away bilateral pose can share this ratio. Persona PASS alone does not prove manipulation; task, physical and movement/contact diagnostics remain separate.'],
        'scorer_model_calls':0,'scorer_simulations':0}
    for item in retained:mathlib.verify(item)
    mathlib.write(out/'summary.json',result);print(json.dumps({k:result[k] for k in ('clip_id','status','task_success','physical_quality','persona_constraints_pass','feature_value','actual_model_calls')}));return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='mode',required=True)
    a=sub.add_parser('geometry');a.add_argument('--criterion',type=Path,required=True);a.add_argument('--candidate',type=Path,required=True);a.add_argument('--out',type=Path,required=True)
    a=sub.add_parser('score');a.add_argument('--criterion',type=Path,required=True);a.add_argument('--geometry',type=Path,required=True);a.add_argument('--run',type=Path,required=True);a.add_argument('--archive',type=Path,required=True);a.add_argument('--out',type=Path,required=True);a.add_argument('--supplement',type=Path)
    x=p.parse_args()
    if x.mode=='geometry':export_geometry(x.criterion.resolve(),x.candidate.resolve(),x.out.resolve())
    else:score(x.criterion.resolve(),x.geometry.resolve(),x.run.resolve(),x.archive.resolve(),x.out.resolve(),x.supplement.resolve() if x.supplement else None)
