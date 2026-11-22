#!/usr/bin/env python3
"""Actual V2D FoundationPose tracking of the generated EPIC plate mesh.

Outputs are camera-relative predictions. The moving ego camera is not assumed
stationary in the world. Empty masks remain absent observations, not fake poses.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

from rgb_first_body import ROOT, sha256
os.environ.setdefault('CUDA_HOME','/usr/local/cuda-12.8')
os.environ.setdefault('TORCH_CUDA_ARCH_LIST','12.0')
os.environ.setdefault('PYOPENGL_PLATFORM','egl')


def run(args):
    import cv2
    import numpy as np
    import torch
    import trimesh
    from v2d.common.datatypes import CameraIntrinsics, DepthImage, Mask, Transform3d, Image
    from v2d.mesh.lib.mesh import Mesh
    from v2d.foundation_pose.lib.foundation_pose_tracker import FoundationPoseTracker
    from Utils import nvdiffrast_render
    source,geometry,masks,out=map(lambda p:p.resolve(),(args.source,args.geometry,args.masks,args.output))
    if out.exists(): raise FileExistsError('Existing object tracking attempt preserved')
    descriptor=json.loads((source/'selected_cameras_1.json').read_text()); view=descriptor['views'][0]
    if sha256(view['video_file'])!=view['video_sha256']: raise ValueError('Source video changed')
    mesh_result=json.loads((geometry/'mesh_result.json').read_text())
    if mesh_result['status']!='MESH_GENERATED_NOT_TRACKED' or sha256(geometry/'plate.glb')!=mesh_result['mesh_sha256']:
        raise ValueError('Generated mesh changed or failed')
    mask_result=json.loads((masks/'result.json').read_text())
    for row in mask_result['frames']:
        if sha256(row['mask_file'])!=row['sha256']: raise ValueError('A predicted mask changed')
    times=np.load(view['selected_timestamps_file'],allow_pickle=False); total=len(times['source_frame_index'])
    count=min(args.frames,total) if args.frames else total
    out.mkdir(parents=True); model=trimesh.load(geometry/'plate.glb',force='mesh',process=False)
    model.vertices*=np.asarray(Transform3d.load(str(geometry/'plate_transform.json')).scale)
    model.export(out/'plate_predicted_scale.glb')
    result={'created_utc':datetime.now(timezone.utc).isoformat(),'status':'RUNNING',
            'sample_id':descriptor['sample_id'],'user_id':descriptor['user_id'],'action':descriptor['action'],
            'source_descriptor_sha256':sha256(source/'selected_cameras_1.json'),
            'source_video_sha256':view['video_sha256'],'source_timestamps_sha256':view['selected_timestamps_sha256'],
            'mesh_report_sha256':sha256(geometry/'mesh_result.json'),'mask_report_sha256':sha256(masks/'result.json'),
            'adapter_sha256':sha256(__file__),'source_frame_count':total,'requested_frames':count,
            'mesh_file':'plate_predicted_scale.glb','mesh_sha256':sha256(out/'plate_predicted_scale.glb'),
            'mesh_scale_source':'SAM3D scene scale from monocular MoGe prediction; not calibrated metric measurement',
            'coordinate_convention':'OpenCV instantaneous camera: x right, y down, z forward',
            'camera_trajectory_estimated':False,'physical_contact_evaluated':False,'frames':[],
            'limitations':['Moving ego-camera frame is not a fixed world frame.',
                           'Plate yaw is weakly observable because generated geometry/texture is nearly rotationally symmetric.',
                           'Clipped/occluded surfaces are model estimates; no hand contact correction is applied.']}
    tick=time.monotonic(); report=out/'result.json'; report.write_text(json.dumps(result,indent=2)+'\n')
    poses=np.full((count,4,4),np.nan,dtype=np.float64); valid=np.zeros(count,dtype=bool)
    try:
        tracker=FoundationPoseTracker(Mesh.from_trimesh(model),str(ROOT/'data/v2d/weights/foundationpose'),backend='nvlabs_pytorch')
        result['backend']=tracker.runtime_info; previous=None
        for i in range(count):
            rgb=Image(cv2.cvtColor(cv2.imread(str(source/'frames'/f'{i:06d}.png')),cv2.COLOR_BGR2RGB))
            depth=DepthImage.load(str(source/'moge_run01/depth'/f'{i:06d}.png'))
            intrinsics=CameraIntrinsics.load(str(source/'moge_run01/intrinsics'/f'{i:06d}.json'))
            mask=Mask.load(str(masks/'masks'/f'{i:06d}.png')); observed=mask.mask>0
            row={'local_frame_zero_based':i,'source_pts':int(times['source_pts'][i]),
                 'source_timestamp_ns':int(times['source_timestamp_ns'][i]),'observed_mask_pixels':int(observed.sum())}
            if not observed.any():
                row['status']='NO_MASK_OBSERVATION'; previous=None; result['frames'].append(row); continue
            if previous is None:
                pose=tracker.register(rgb,depth,mask,intrinsics,iteration=10); recovered=True
            else:
                pose,recovered=tracker.track_one_with_recovery(rgb,depth,mask,intrinsics,iteration=5,
                                                               iou_thresh=.35,recovery_iteration=10)
            matrix=pose.to_matrix()
            if not np.isfinite(matrix).all(): raise ValueError(f'Nonfinite pose at source frame {i}')
            poses[i]=matrix; valid[i]=True; previous=pose
            pose.save(str(out/f'{i:06d}.json'))
            with torch.no_grad():
                _,rendered,_=nvdiffrast_render(intrinsics.to_matrix(),intrinsics.height,intrinsics.width,
                    torch.as_tensor(matrix[None],device='cuda',dtype=torch.float) @ torch.linalg.inv(tracker._est.get_tf_to_centered_mesh()),
                    glctx=tracker._glctx,mesh_tensors=tracker._est.mesh_tensors,get_normal=False)
            projected=rendered[0].cpu().numpy()>.001
            intersection=int((projected&observed).sum()); union=int((projected|observed).sum())
            row.update(status='MODEL_POSE_AVAILABLE',mask_iou=intersection/max(union,1),
                       visible_mask_recall=intersection/max(int(observed.sum()),1),rendered_pixels=int(projected.sum()),
                       re_registered=bool(recovered))
            overlay=cv2.cvtColor(rgb.data,cv2.COLOR_RGB2BGR)
            contour,_=cv2.findContours(projected.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(overlay,contour,-1,(0,255,255),1)
            cv2.putText(overlay,f'Predicted object pose f{i}; IoU {row["mask_iou"]:.2f}',(8,20),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1)
            cv2.imwrite(str(out/f'overlay_{i:06d}.png'),overlay)
            result['frames'].append(row); print(json.dumps(row),flush=True)
        np.savez_compressed(out/'object_motion.npz',object_to_camera=poses,pose_available=valid,
                            source_frame_index=times['source_frame_index'][:count],source_pts=times['source_pts'][:count],
                            source_timestamp_ns=times['source_timestamp_ns'][:count],
                            time_base_numerator=times['time_base_numerator'],time_base_denominator=times['time_base_denominator'])
        result.update(status='TRACKING_COMPLETED_REQUIRES_VISUAL_INSPECTION',frames_processed=count,
                      poses_available=int(valid.sum()),motion_file='object_motion.npz',
                      motion_sha256=sha256(out/'object_motion.npz'),full_source_processed=count==total)
    except Exception as exc:
        result.update(status='FAIL',error=f'{type(exc).__name__}: {exc}'); raise
    finally:
        result['elapsed_seconds']=time.monotonic()-tick
        report.write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps({k:v for k,v in result.items() if k!='frames'},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=ROOT/'data/v2d/epic_first/P01_11_0')
    p.add_argument('--geometry',type=Path,default=ROOT/'data/v2d/epic_first/P01_11_0/object_run01')
    p.add_argument('--masks',type=Path,default=ROOT/'data/v2d/epic_first/P01_11_0/masks_run01')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--frames',type=int,default=3,help='First registration smoke default3;0means full existing source clip')
    run(p.parse_args())
