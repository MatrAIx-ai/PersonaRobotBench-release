#!/usr/bin/env python3
"""Bounded signing source-frame workflow; defaults to a read-only plan.

Stages are deliberately separate: bind exact frame -> local SAM2 candidates ->
explicit visual review -> CPU visible-surface export. No complete room, hidden
pixels or synthetic completion is produced. All RGB/masks/meshes stay private.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shlex
import time

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
REVISION='665f8e2ad61cf5f53d65644ff27c8ee525124610'


def artifact(p):
    p=Path(p).resolve();return {'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}


def verified(ref):
    p=Path(ref['path']).resolve()
    if artifact(p)['sha256']!=ref['sha256']:raise ValueError('Source artifact changed: '+str(p))
    return p


def locations(dataset,sample,attempt,output=None):
    if dataset not in ('autsl','wlasl'):raise ValueError('Only source-bound signing routes supported')
    for x in (sample,attempt):
        if not x or Path(x).name!=x or x in ('.','..'):raise ValueError('Unsafe sample or attempt component')
    base=ROOT/'data/v2d/signing100'/dataset/sample/attempt
    processed=ROOT/'data/processed/signing100'/dataset/sample/attempt
    return {'base':base,'humanoid_config':processed/'humanoid_config.json',
        'clip_result':base/'source/moge_clip_run01/result.json',
        'output':Path(output).resolve() if output else ROOT/'data/processed/source_scene100'/dataset/sample/attempt/'frame0_attempt01'}


def plan(dataset,sample,attempt,output=None):
    p=locations(dataset,sample,attempt,output)
    argv=['scripts/batch100_source_scene.py','--dataset',dataset,'--sample',sample,'--attempt',attempt,
          '--output',str(p['output'])]
    commands={stage:shlex.join([str(ROOT/env/'bin/python'),*argv,'--stage',stage]) for stage,env in
        [('bind','.venv-direct3d'),('segment','.venv-rgb-object'),('review','.venv-direct3d'),('export','.venv-isaac6-v2d')]}
    commands['review']+=' --candidate INDEX --review-note EXACT_REVIEW_OBSERVATION'
    return {'status':'PLAN_ONLY','dataset':dataset,'sample_id':sample,'attempt':attempt,
        'paths':{k:str(v) for k,v in p.items()},'commands':commands,
        'gpu_stage':'segment only; invoke explicitly in coordinated GPU queue',
        'source_frame':0,'maximum_images_per_segmentation_invocation':1,
        'output_scope':'private original frame/mask/predicted visible surface; no public posting or Git assets',
        'limitations':['No template room or other-sample mask is reused.','Hidden geometry remains unknown.']}


def bind(p):
    from bind_source_scene_frame import bind_frame
    cfg=json.loads(p['humanoid_config'].read_text());root=p['output']
    if root.exists():raise FileExistsError('Use a fresh source-frame output')
    accepted=verified(cfg['accepted_replay']);coordinates=verified(cfg['camera_coordinates'])
    body_path=verified(cfg['body_result']);body=json.loads(body_path.read_text())
    if body['status']!='PASS_RGB_BODY_HANDS_ONLY':raise ValueError('Body inference incomplete')
    row=body['frames'][0]
    if row['local_frame_zero_based']!=0:raise ValueError('Need exact local frame zero')
    body_frame=body_path.parent/row['frame_file'];verified({'path':str(body_frame),'sha256':row['sha256']})
    bound=bind_frame(accepted,p['clip_result'],coordinates,0,root/'binding')
    evidence=json.loads(bound.read_text())
    if body['source_video_sha256']!=evidence['source_video_sha256'] or any(body[k]!=evidence[k] for k in ('sample_id','user_id')):
        raise ValueError('Person prompt body source differs from source geometry')
    if row['source_timestamp_ns']!=evidence['source_timestamp_ns'] or row['source_frame_zero_based']!=evidence['original_source_frame_zero_based']:
        raise ValueError('Person bbox frame clock differs')
    from PIL import Image
    rgb_path=verified(evidence['decoded_rgb']);image=np.asarray(Image.open(rgb_path));h,w=image.shape[:2]
    box=np.asarray(row['person_bbox_xyxy'],float)
    if box.shape!=(4,) or not np.isfinite(box).all() or not (0<=box[0]<box[2]<=w and 0<=box[1]<box[3]<=h):
        raise ValueError('Person bbox lies outside exact source image')
    prompt={'status':'PREPARED_REQUIRES_SEGMENTATION_AND_VISUAL_REVIEW',
        'dataset':evidence['dataset'],'sample_id':evidence['sample_id'],'user_id':evidence['user_id'],
        'local_frame_zero_based':0,'source_frame_binding':artifact(bound),'source_rgb':evidence['decoded_rgb'],
        'source_video_sha256':evidence['source_video_sha256'],'body_result':artifact(body_path),'body_frame':artifact(body_frame),
        'box_xyxy':box.tolist(),'person_detection_score':row['person_detection_score'],
        'prompt_source':'Same exact frame FasterRCNN person bbox recorded by accepted SAM3D Body inference; model-estimated, not ground truth.',
        'shape_hw':[h,w],'model':'facebook/sam2.1-hiera-large','revision':REVISION,
        'authored_postprocessing':{'dilation_radius_pixels':3,'purpose':'Conservative silhouette edge exclusion after explicit visual review.'},
        'old_masks_reused':False,'hidden_geometry_filled':False,'script':artifact(__file__)}
    path=root/'segmentation_plan.json';path.write_text(json.dumps(prompt,indent=2)+'\n')
    return {'status':prompt['status'],'segmentation_plan':artifact(path)}


def segment(p):
    # Import GPU dependencies only in this explicit stage, never in plan/bind.
    import os
    os.environ.setdefault('LIDRA_SKIP_INIT','1')
    import cv2
    import torch
    from huggingface_hub import hf_hub_download
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    root=p['output'];plan_path=root/'segmentation_plan.json';plan=json.loads(plan_path.read_text())
    for name in ('source_frame_binding','source_rgb','body_result','body_frame'):verified(plan[name])
    if plan['local_frame_zero_based']!=0 or plan['revision']!=REVISION:raise ValueError('Unexpected source/model plan')
    output=root/'segmentation_candidates'
    if output.exists():raise FileExistsError('Preserving existing segmentation attempt')
    rgb=cv2.cvtColor(cv2.imread(str(verified(plan['source_rgb']))),cv2.COLOR_BGR2RGB)
    if list(rgb.shape[:2])!=plan['shape_hw']:raise ValueError('RGB shape mismatch')
    cp=Path(hf_hub_download(plan['model'],'sam2.1_hiera_large.pt',revision=REVISION,local_files_only=True))
    start=time.monotonic();predictor=SAM2ImagePredictor(build_sam2('configs/sam2.1/sam2.1_hiera_l.yaml',str(cp),device='cuda'))
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        predictor.set_image(rgb)
        masks,scores,_=predictor.predict(box=np.asarray(plan['box_xyxy'],np.float32),multimask_output=True)
    output.mkdir();rows=[]
    for i,mask in enumerate(masks>0):
        path=output/f'person_{i}.png';cv2.imwrite(str(path),mask.astype(np.uint8)*255)
        overlay=rgb.copy();overlay[mask]=(.45*overlay[mask]+.55*np.array([255,0,0])).astype(np.uint8)
        op=output/f'person_{i}_overlay.png';cv2.imwrite(str(op),cv2.cvtColor(overlay,cv2.COLOR_RGB2BGR))
        rows.append({'index':i,'mask':artifact(path),'overlay':artifact(op),'pixels':int(mask.sum()),'predicted_score':float(scores[i])})
    report={'status':'PREDICTED_REQUIRES_VISUAL_REVIEW','plan':artifact(plan_path),
        'source_rgb':plan['source_rgb'],'source_frame_binding':plan['source_frame_binding'],'local_frame_zero_based':0,
        'sample_id':plan['sample_id'],'user_id':plan['user_id'],'box_xyxy':plan['box_xyxy'],
        'prompt_source':plan['prompt_source'],'model':plan['model'],'revision':REVISION,'checkpoint':artifact(cp),
        'candidates':rows,'elapsed_seconds':time.monotonic()-start,'automatic_candidate_accepted':False,
        'script':artifact(__file__),'limitations':['Model-predicted preprocessing, not released segmentation ground truth.',
          'No hidden pixels are filled. Candidate selection requires actual visual review before geometry export.']}
    dest=output/'result.json';dest.write_text(json.dumps(report,indent=2)+'\n')
    return {'status':report['status'],'result':artifact(dest),'candidates':len(rows),'elapsed_seconds':report['elapsed_seconds']}


def review(p,candidate,note):
    import cv2
    from PIL import Image
    if type(candidate)is not int or not note or len(note.strip())<20:raise ValueError('Specify reviewed candidate and a concrete visual review note')
    root=p['output'];plan=json.loads((root/'segmentation_plan.json').read_text())
    predictions_path=root/'segmentation_candidates/result.json';pred=json.loads(predictions_path.read_text())
    if verified(pred['plan'])!=(root/'segmentation_plan.json').resolve():raise ValueError('Prediction plan differs')
    matches=[x for x in pred['candidates'] if x['index']==candidate]
    if len(matches)!=1:raise ValueError('Missing selected candidate')
    selected=matches[0];mask=np.asarray(Image.open(verified(selected['mask'])))
    if list(mask.shape)!=plan['shape_hw'] or not np.isin(mask,[0,255]).all():raise ValueError('Invalid candidate mask')
    radius=plan['authored_postprocessing']['dilation_radius_pixels']
    mask=cv2.dilate(mask,np.ones((2*radius+1,2*radius+1),np.uint8))
    output=root/'reviewed_mask';output.mkdir(exist_ok=False)
    mp=output/'foreground_mask.png';Image.fromarray(mask).save(mp)
    rgb=np.asarray(Image.open(verified(plan['source_rgb'])));overlay=rgb.copy();foreground=mask>0
    overlay[foreground]=(.45*overlay[foreground]+.55*np.array([255,0,0])).astype(np.uint8)
    op=output/'reviewed_overlay.png';Image.fromarray(overlay).save(op)
    evidence={'status':'REVIEWED_FOREGROUND_PREPROCESSING','reviewed':True,'reviewed_at_utc':datetime.now(timezone.utc).isoformat(),
        'sample_id':plan['sample_id'],'user_id':plan['user_id'],'source_rgb_sha256':plan['source_rgb']['sha256'],
        'local_frame_zero_based':0,'review_note':note,'selected_candidate':candidate,'predictions':artifact(predictions_path),
        'candidate_mask':selected['mask'],'mask':artifact(mp),'overlay':artifact(op),'foreground_pixels':int(foreground.sum()),
        'foreground_fraction':float(foreground.mean()),'authored_dilation_radius_pixels':radius,
        'hidden_geometry_filled':False,'segmentation_ground_truth':False}
    ep=output/'review_evidence.json';ep.write_text(json.dumps(evidence,indent=2)+'\n')
    binding=json.loads(verified(plan['source_frame_binding']).read_text())
    config={'accepted_replay':binding['accepted_replay'],'source_geometry':plan['source_frame_binding'],
        'camera_coordinates':binding['camera_coordinates'],'rgb':binding['decoded_rgb'],
        'depth':binding['outputs']['depth.png'],'intrinsics':binding['outputs']['intrinsics.json'],
        'validity_mask':binding['outputs']['validity_mask.png'],'foreground_mask':{**artifact(mp),'reviewed':True,
            'white_is_foreground':True,'source_rgb_sha256':plan['source_rgb']['sha256'],'review_note':note,
            'review_evidence':artifact(ep)},'local_frame_zero_based':0,'sampling_step':2,
        'relative_depth_edge':.05,'maximum_edge_length_m':.10}
    cp=root/'geometry_config.json';cp.write_text(json.dumps(config,indent=2)+'\n')
    return {'status':'REVIEWED_PREPROCESSING_ONLY','config':artifact(cp),'review':artifact(ep)}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',choices=['autsl','wlasl'],required=True);parser.add_argument('--sample',required=True)
    parser.add_argument('--attempt',required=True);parser.add_argument('--output',type=Path)
    parser.add_argument('--stage',choices=['plan','bind','segment','review','export'],default='plan')
    parser.add_argument('--candidate',type=int);parser.add_argument('--review-note')
    a=parser.parse_args();p=locations(a.dataset,a.sample,a.attempt,a.output)
    if a.stage=='plan':result=plan(a.dataset,a.sample,a.attempt,a.output)
    elif a.stage=='bind':result=bind(p)
    elif a.stage=='segment':result=segment(p)
    elif a.stage=='review':result=review(p,a.candidate,a.review_note)
    else:
        from source_scene_geometry import build_source_scene
        result=build_source_scene(p['output']/'geometry_config.json',p['output']/'geometry')
    print(json.dumps(result,indent=2,default=str))
