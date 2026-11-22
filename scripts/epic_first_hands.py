#!/usr/bin/env python3
"""Run actual WiLoR ego-hand inference; preserve missing detections as missing.

This uses V2D's MANO record conversion and the pinned local runtime. Hand side
is a model prediction for each detection, not a user's dominant handedness.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

from rgb_first_body import ROOT, sha256

os.environ.setdefault('HF_HUB_OFFLINE','1')


def run(args):
    import cv2
    import numpy as np
    import torch
    from wilor_runtime import load_pipeline, verify_assets, MODEL_REVISION
    from v2d.wilor.lib._wilor import _record_from_pred
    source,out=args.source.resolve(),args.output.resolve()
    if out.exists(): raise FileExistsError('Existing hand attempt preserved')
    descriptor_file=source/'selected_cameras_1.json'; source_meta=json.loads(descriptor_file.read_text())
    view=source_meta['views'][0]
    if sha256(view['video_file']) != view['video_sha256']: raise ValueError('Source video changed')
    if sha256(view['selected_timestamps_file']) != view['selected_timestamps_sha256']: raise ValueError('Source clock changed')
    times=np.load(view['selected_timestamps_file'],allow_pickle=False)
    out.mkdir(parents=True); raw=out/'raw_predictions'; raw.mkdir(); records_dir=out/'wilor_raw'; records_dir.mkdir()
    result={'created_utc':datetime.now(timezone.utc).isoformat(),'status':'RUNNING',
            'sample_id':source_meta['sample_id'],'user_id':source_meta['user_id'],'action':source_meta['action'],
            'source_descriptor_sha256':sha256(descriptor_file),'source_video_sha256':view['video_sha256'],
            'source_timestamps_sha256':view['selected_timestamps_sha256'],'adapter_sha256':sha256(__file__),
            'runtime_wrapper_sha256':sha256(ROOT/'scripts/wilor_runtime.py'),'model_revision':MODEL_REVISION,
            'weights':verify_assets(args.weights),'prediction_coordinates':'WiLoR virtual pinhole camera; not calibrated world coordinates',
            'missing_detection_policy':'No interpolation, copying or full-body fallback; empty frames remain empty',
            'hand_side_policy':'Per-detection model prediction, not explicit user handedness metadata',
            'detector_confidence_threshold':0.3,'v2d_record_score_semantics':'V2D sets score=1.0 as a placeholder; not calibrated confidence',
            'frames':[]}
    report=out/'result.json'; report.write_text(json.dumps(result,indent=2)+'\n')
    tick=time.monotonic(); torch.cuda.reset_peak_memory_stats()
    try:
        pipe=load_pipeline(args.weights,device='cuda',dtype=torch.float16,verbose=False)
        result['model_load_seconds']=time.monotonic()-tick
        cap=cv2.VideoCapture(view['video_file']); index=0
        while True:
            ok,bgr=cap.read()
            if not ok: break
            t=time.monotonic(); rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
            preds=pipe.predict(rgb,hand_conf=.3)
            records=[]; predictions=[]
            for detection,pred in enumerate(preds):
                values={k:np.asarray(v) for k,v in pred['wilor_preds'].items()}
                if any(not np.isfinite(v).all() for v in values.values()): raise ValueError('Nonfinite hand prediction')
                values.update(hand_bbox=np.asarray(pred['hand_bbox']),is_right=np.asarray(pred['is_right']),
                              source_frame_index=times['source_frame_index'][index],source_pts=times['source_pts'][index],
                              source_timestamp_ns=times['source_timestamp_ns'][index])
                file=raw/f'{index:06d}_{detection}.npz'; np.savez_compressed(file,**values)
                rec=_record_from_pred(pred,(rgb.shape[1],rgb.shape[0])); records.append(rec)
                predictions.append({'file':str(file),'sha256':sha256(file),'model_predicted_is_right':bool(rec['is_right']),
                                    'bbox':rec['bbox'],'array_shapes':{k:list(v.shape) for k,v in values.items()}})
            record_file=records_dir/f'{index:06d}.json'; record_file.write_text(json.dumps(records,indent=2)+'\n')
            row={'local_frame_zero_based':index,'source_pts':int(times['source_pts'][index]),
                 'source_timestamp_ns':int(times['source_timestamp_ns'][index]),'detection_count':len(records),
                 'observation_status':'MODEL_DETECTIONS_AVAILABLE' if records else 'NO_HAND_DETECTED',
                 'predictions':predictions,'record_file':str(record_file),'record_sha256':sha256(record_file),
                 'inference_seconds':time.monotonic()-t}
            result['frames'].append(row); print(json.dumps({'frame':index,'hands':len(records)}),flush=True); index+=1
        cap.release()
        if index != len(times['source_frame_index']): raise ValueError('Incomplete source-frame coverage')
        missing=[r['local_frame_zero_based'] for r in result['frames'] if not r['detection_count']]
        result.update(status='INFERENCE_COMPLETED_REQUIRES_VISUAL_INSPECTION',frame_count=index,
                      frames_without_hand_detections=missing,all_source_frames_processed=True,
                      total_hand_detections=sum(r['detection_count'] for r in result['frames']))
    except Exception as exc:
        result.update(status='FAIL',error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        result.update(elapsed_seconds=time.monotonic()-tick,peak_gpu_bytes=torch.cuda.max_memory_allocated(),
                      torch_version=torch.__version__,gpu=torch.cuda.get_device_name())
        report.write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps({k:v for k,v in result.items() if k not in ['frames','weights']},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=ROOT/'data/v2d/epic_first/P01_11_0')
    parser.add_argument('--output',type=Path,default=ROOT/'data/v2d/epic_first/P01_11_0/hands_run01')
    parser.add_argument('--weights',type=Path,default=ROOT/'data/v2d/epic_kitchens/wilor_runtime/weights')
    run(parser.parse_args())
