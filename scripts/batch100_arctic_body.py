#!/usr/bin/env python3
"""CPU-only released ARCTIC body cache, explicitly without robot/replay claims.

Each row binds its own released gender/template and original MANO/object/body
hashes. No identity alias, pose alignment, gender substitution or missing-body
completion is permitted. The existing accepted single-sample decoder is intact.
"""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import re
import time
os.environ['CUDA_VISIBLE_DEVICES']=''
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ.setdefault(key,'2')
import numpy as np
from batch100_direct_motion import ROOT,read,ref,sha,write


def validate_row_identity(row,metadata,requested_gender):
    sid=row['sample_id'];uid=row['user_id']
    if not re.fullmatch(r's\d{2}/[a-z]+_(?:grab|use)_\d+',sid) or sid.split('/')[0]!=uid:
        raise ValueError('Require exact released two-digit subject identity, no inferred alias')
    released=metadata[uid].get('gender')
    if released!=requested_gender or row.get('explicit_persona',{}).get('demographics',{}).get('gender')!=released:
        raise ValueError('Use only the model matching explicitly released participant gender')
    if Path(row['files']['personalized_body_template']).stem!=uid:
        raise ValueError('Personalized template belongs to another subject')
    if (Path(row['files']['smplx_body_motion']).stem!=sid.split('/')[1]+'.smplx'
            or Path(row['files']['smplx_body_motion']).parent.name!=uid):
        raise ValueError('Body sequence filename differs from selected action')


def bound_inputs(row,gender):
    roles=('smplx_body_motion','motion','articulated_object_motion','personalized_body_template','subject_metadata')
    sources={}
    for r in row['provenance']['source_files']:
        p=(ROOT/r.get('local_path',r.get('path'))).resolve();sources[str(p)]=r['sha256']
    paths={}
    for role in roles:
        p=(ROOT/row['files'][role]).resolve(strict=True)
        if sources.get(str(p))!=sha(p):raise ValueError('Selected raw source/template metadata hash differs: '+role)
        paths[role]=p
    metadata=read(paths['subject_metadata']);validate_row_identity(row,metadata,gender)
    return paths


def validate_raw_arrays(raw,hands,obj):
    from arctic_humanoid_source import PARAMETERS
    n=len(obj)
    if n<2 or obj.shape!=(n,7) or not np.isfinite(obj).all():raise ValueError('Invalid released object frame array')
    for name,width in PARAMETERS.items():
        x=np.asarray(raw[name])
        if x.shape!=(n,width) or not np.isfinite(x).all():raise ValueError('Incomplete/nonfinite released body sequence: '+name)
    for side in ('left','right'):
        for name,width in (('trans',3),('rot',3),('pose',45)):
            x=np.asarray(hands[side][name])
            if x.shape!=(n,width) or not np.isfinite(x).all():raise ValueError('Original body and MANO clocks differ')
    return n


def decode(row,manifest_path,model_acquisition,model_path,gender,out,cache,args):
    import torch
    import smplx
    from arctic_humanoid_source import PARAMETERS,SLOTS,template_vertices,sparse_world
    started=time.monotonic();paths=bound_inputs(row,gender)
    raw=np.load(paths['smplx_body_motion'],allow_pickle=True).item()
    hands=np.load(paths['motion'],allow_pickle=True).item();obj=np.load(paths['articulated_object_motion'],allow_pickle=False)
    n=validate_raw_arrays(raw,hands,obj)
    if out.exists():
        report=read(out/'source_decode.json')
        if report.get('status')!='PASS_RELEASED_SMPLX_WORLD_DECODE_SOURCE_ONLY':raise ValueError('Existing attempt not a passing source-only decode')
        if any(report[k]!=row[k] for k in ('sample_id','user_id','action')) or report['frames']!=n:raise ValueError('Existing decode source identity/frame count differs')
        if (report['explicit_persona']!=row['explicit_persona'] or report['model']['gender']!=gender
                or report['source_artifacts'][:5]!=[ref(p) for p in paths.values()]
                or report['source_artifacts'][5]!=ref(model_path)):
            raise ValueError('Existing decode binds different persona, raw source, template or model')
        for item in report['source_artifacts']+[report['motion']]:
            if sha(item['path'])!=item['sha256']:raise ValueError('Existing decode provenance hash changed')
        return report,False
    key=(row['user_id'],sha(paths['personalized_body_template']),sha(model_path))
    if key not in cache:
        cache[key]=smplx.SMPLX(str(model_path),gender=gender,ext='npz',batch_size=1,
            num_betas=10,num_expression_coeffs=10,flat_hand_mean=True,use_pca=False,num_pca_comps=45,
            v_template=torch.as_tensor(template_vertices(paths['personalized_body_template']),dtype=torch.float32),use_face_contour=False).cpu().eval()
    outputs=[];torch.set_num_threads(args.cpu_threads)
    with torch.inference_mode():
        for begin in range(0,n,args.batch_size):
            end=min(begin+args.batch_size,n);count=end-begin
            values={name:torch.as_tensor(np.asarray(raw[name])[begin:end],dtype=torch.float32,device='cpu') for name in PARAMETERS}
            values.update(betas=torch.zeros((count,10)),expression=torch.zeros((count,10)))
            outputs.append(cache[key](**values,return_verts=False).joints.cpu().numpy().copy())
    joints=np.concatenate(outputs);world,eligible=sparse_world(joints)
    out.mkdir(parents=True,exist_ok=False);motion=out/'released_body_world.npz'
    np.savez_compressed(motion,source_keypoints_world_m=world,target_eligibility=eligible,
        smplx_joints_world_m=joints,smplx_pelvis_world_m=joints[:,0],released_transl_m=np.asarray(raw['transl']),
        source_frame_indices=np.arange(n),mapped_mhr_slots=np.array(list(SLOTS)),mapped_smplx_joints=np.array([x[0] for x in SLOTS.values()]))
    snapshot=out/'decoder_snapshot.py';snapshot.write_bytes(Path(__file__).read_bytes())
    row_path=out/'source_manifest_record.json';row_path.write_text(json.dumps(row,indent=2)+'\n')
    report={'schema_version':1,'status':'PASS_RELEASED_SMPLX_WORLD_DECODE_SOURCE_ONLY','dataset':'arctic',
        'sample_id':row['sample_id'],'user_id':row['user_id'],'action':row['action'],'semantic_action':row['action'],
        'explicit_persona':row['explicit_persona'],'frames':n,'fps':30.,'capture_timestamps_available':False,
        'timing_kind':'External V2D ARCTIC nominal30fps; original contiguous array-row indices, not measured capture timestamps',
        'source_frame_index_kind':'zero-based original released sequence array row',
        'source_to_replay_rotation':np.eye(3).tolist(),'source_to_replay_translation_m':[0.,0.,0.],
        'coordinate_basis':'Official ARCTIC forward_gt_world convention; source SMPL-X translations unchanged in metres. No camera rotation, centering, scaling or wrist alignment.',
        'source_manifest':ref(manifest_path),'source_row':ref(row_path),
        'source_artifacts':[ref(p) for p in paths.values()]+[ref(model_path),ref(model_acquisition),ref(snapshot),ref(ROOT/'scripts/arctic_humanoid_source.py')],
        'motion':ref(motion),'decoded_joint_shape':list(joints.shape),
        'model':{'gender':gender,'gender_source_json_path':'$.'+row['user_id']+'.gender','personalized_template':ref(paths['personalized_body_template']),
                 'zero_betas':True,'zero_expression':True,'flat_hand_mean':True,'use_pca':False},
        'eligibility_definition':'Only12 mapped released-model joint slots true; not visibility/confidence. Other slots are zero and ineligible.',
        'accepted_robot_replay_bound':False,'robot_retargeting_executed':False,'physical_interaction_evaluated':False,
        'primary_metric':{'name':'personalized_goal_state_task_success','status':'NOT_EVALUATED'},
        'source_assets_modified':False,'gpu_used':False,'wall_seconds':time.monotonic()-started,
        'limitations':['Released fitted SMPL-X annotation, not measured joint ground truth.',
          'Source-only cache: must bind actual accepted hand/object robot motion before humanoid IK/replay; no synthetic accepted_replay record is created.',
          'Body/MANO fit differences remain. No source room or new participant information is inferred.',
          'Licensed model, template and source motion remain local; no publication is performed by this command.']}
    write(out/'source_decode.json',report);return report,True


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',type=Path,default=ROOT/'manifests/arctic.json')
    p.add_argument('--gender',choices=['female','male'],default='female')
    p.add_argument('--model-acquisition',type=Path,default=ROOT/'data/raw/licensed_models/smplx_v1_1/models/smplx/acquisition.json')
    p.add_argument('--stage',choices=['plan','decode'],default='plan');p.add_argument('--max-new',type=int,default=1)
    p.add_argument('--attempt',default='body_decode_run01');p.add_argument('--batch-size',type=int,default=32);p.add_argument('--cpu-threads',type=int,default=2)
    a=p.parse_args()
    if not re.fullmatch('[A-Za-z0-9_]+',a.attempt) or not 0<=a.max_new<=100 or not 1<=a.batch_size<=64 or not 1<=a.cpu_threads<=8:p.error('Invalid bounded run settings')
    manifest=a.manifest.resolve();rows=read(manifest)['samples']
    if len(rows)!=100 or len({r['sample_id'] for r in rows})!=100:raise ValueError('Require complete100 selected manifest')
    acquired=read(a.model_acquisition)
    if acquired.get('status')!=f'PASS_OFFICIAL_{a.gender.upper()}_MODEL_DOWNLOADED':raise ValueError('Require explicit official acquisition for chosen gender')
    model=Path(acquired['model_path']).resolve()
    if model.name!=f'SMPLX_{a.gender.upper()}.npz' or sha(model)!=acquired['sha256']:raise ValueError('Model identity/hash differs')
    report={'dataset':'arctic','stage':a.stage,'model_gender':a.gender,'manifest':ref(manifest),'model':ref(model),
        'captured_utc':datetime.now(timezone.utc).isoformat(),'samples':[],'new_decodes':0,'new_decode_attempts':0,'gpu_executed':False,'robot_retargeting_executed':False}
    dest=ROOT/f'outputs/expansion100_scene_motion/arctic_{a.gender}_{a.attempt}_{a.stage}.json';cache={}
    for row in rows:
        entry={'sample_id':row['sample_id'],'user_id':row['user_id'],'status':'NOT_ELIGIBLE_SELECTED_MODEL'}
        if row.get('explicit_persona',{}).get('demographics',{}).get('gender')==a.gender and 'smplx_body_motion' in row['files']:
            try:
                bound_inputs(row,a.gender);entry['status']='READY_SOURCE_BODY_DECODE'
                out=ROOT/'data/processed/humanoid_source/arctic_scale100'/row['sample_id'].replace('/','__')/a.attempt
                if out.exists() or a.stage=='decode' and report['new_decode_attempts']<a.max_new:
                    if not out.exists():report['new_decode_attempts']+=1
                    decoded,new=decode(row,manifest,a.model_acquisition,model,a.gender,out,cache,a)
                    report['new_decodes']+=int(new);entry.update(status=decoded['status'],frames=decoded['frames'],evidence=ref(out/'source_decode.json'))
            except Exception as exc:entry.update(status='FAIL_RETAINED',error_type=type(exc).__name__,error=str(exc))
        report['samples'].append(entry);write(dest,report)
    report['counts']=dict(Counter(x['status'] for x in report['samples']));report['status']='PARTIAL_WITH_RETAINED_FAILURES' if report['counts'].get('FAIL_RETAINED') else 'PASS_BOUNDED_SOURCE_CACHE_STAGE'
    write(dest,report);print(json.dumps({'report':str(dest),'status':report['status'],'counts':report['counts'],'new_decodes':report['new_decodes']}))
    return int(bool(report['counts'].get('FAIL_RETAINED')))


if __name__=='__main__':raise SystemExit(main())
