#!/usr/bin/env python3
"""Propagate the reviewed visible plate mask over the selected EPIC clip.

All outputs remain predictions. Empty masks are recorded as missing observations;
no hidden interpolation or fabricated object visibility is added.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

from rgb_first_body import ROOT, sha256


def run(args):
    import cv2
    import numpy as np
    import torch
    from huggingface_hub import hf_hub_download
    from sam2.build_sam import build_sam2_video_predictor
    source, geometry, out = args.source.resolve(), args.geometry.resolve(), args.output.resolve()
    if out.exists():
        raise FileExistsError('Existing mask attempt preserved')
    descriptor = json.loads((source/'selected_cameras_1.json').read_text())
    view = descriptor['views'][0]
    if sha256(view['video_file']) != view['video_sha256']:
        raise ValueError('Source video changed')
    review = json.loads((geometry/'mask_visual_review.json').read_text())
    if review['status'] != 'PASS_VISIBLE_MASK_ONLY' or review['mask_sha256'] != sha256(geometry/'plate_mask.png'):
        raise ValueError('Visible reference mask lacks a matching manual review')
    reference = int(review['source_frame_zero_based'])
    initial = cv2.imread(str(geometry/'plate_mask.png'),0)>0
    out.mkdir(parents=True); frames=out/'sam2_frames'; frames.mkdir(); masks=out/'masks'; masks.mkdir()
    cap=cv2.VideoCapture(view['video_file']); count=0
    while True:
        ok,bgr=cap.read()
        if not ok: break
        cv2.imwrite(str(frames/f'{count:06d}.jpg'),bgr,[cv2.IMWRITE_JPEG_QUALITY,98]); count+=1
    cap.release()
    if count != view['source_frame_range_half_open'][1]:
        raise ValueError('Raw decode count differs from prepared full clip')
    revision='665f8e2ad61cf5f53d65644ff27c8ee525124610'
    weights=hf_hub_download('facebook/sam2.1-hiera-large','sam2.1_hiera_large.pt',revision=revision,local_files_only=True)
    tick=time.monotonic(); predictor=build_sam2_video_predictor('configs/sam2.1/sam2.1_hiera_l.yaml',weights,device='cuda')
    rows={}
    with torch.inference_mode(), torch.autocast('cuda',dtype=torch.bfloat16):
        state=predictor.init_state(video_path=str(frames),offload_video_to_cpu=True,offload_state_to_cpu=True)
        predictor.add_new_mask(state,frame_idx=reference,obj_id=1,mask=initial)
        for i,_,logits in predictor.propagate_in_video(state,start_frame_idx=reference):
            mask=(logits[0,0]>0).cpu().numpy().astype(np.uint8)*255
            path=masks/f'{i:06d}.png'; cv2.imwrite(str(path),mask)
            rows[i]={'local_frame_zero_based':i,'mask_pixels':int(np.count_nonzero(mask)),
                     'mask_file':str(path),'sha256':sha256(path),'observed_mask_available':bool(np.any(mask))}
    if sorted(rows)!=list(range(count)):
        raise ValueError('Missing output frame masks')
    fps=float(__import__('fractions').Fraction(view['source_probe']['r_frame_rate']))
    writer=cv2.VideoWriter(str(out/'plate_masks_overlay.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps,(initial.shape[1],initial.shape[0]))
    for i in range(count):
        bgr=cv2.imread(str(source/'frames'/f'{i:06d}.png'))
        visible=cv2.imread(str(masks/f'{i:06d}.png'),0)>0
        bgr[visible]=(bgr[visible]*.5+np.array([0,0,255])*.5).astype(np.uint8)
        cv2.putText(bgr,f'Predicted plate mask / frame {i}',(8,20),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1)
        writer.write(bgr)
    writer.release()
    result={'status':'PREDICTED_ALL_FRAME_MASKS_REQUIRES_VISUAL_INSPECTION',
            'created_utc':datetime.now(timezone.utc).isoformat(),
            'sample_id':descriptor['sample_id'],'user_id':descriptor['user_id'],'action':descriptor['action'],
            'source_descriptor_sha256':sha256(source/'selected_cameras_1.json'),
            'source_video_sha256':view['video_sha256'],'source_timestamps_sha256':view['selected_timestamps_sha256'],
            'reference_mask_sha256':review['mask_sha256'],'frame_count':count,'source_fps':fps,
            'frames':[rows[i] for i in range(count)],'missing_observation_frames':[i for i in rows if not rows[i]['observed_mask_available']],
            'model_revision':revision,'checkpoint_sha256':sha256(weights),'adapter_sha256':sha256(__file__),
            'elapsed_seconds':time.monotonic()-tick,'overlay_sha256':sha256(out/'plate_masks_overlay.mp4'),
            'limitations':['SAM2 predicted visible masks, not released ground truth.','Nonempty mask alone does not prove object visibility or correct identity.','No unobserved object pose is inferred by this stage.']}
    (out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='frames'},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=ROOT/'data/v2d/epic_first/P01_11_0')
    parser.add_argument('--geometry',type=Path,default=ROOT/'data/v2d/epic_first/P01_11_0/object_run01')
    parser.add_argument('--output',type=Path,default=ROOT/'data/v2d/epic_first/P01_11_0/masks_run01')
    run(parser.parse_args())
