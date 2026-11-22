#!/usr/bin/env python3
"""Decode licensed released ARCTIC SMPL-X fits in their original world on CPU.

This creates no inferred attributes, confidence or capture timestamps. Sparse
MHR70 slots are an interface mapping of actual SMPL-X joints; unused slots have
false eligibility. Original accepted hand/object tracks are neither changed nor
used to re-align the independently fitted SMPL-X wrists.
"""
from __future__ import annotations
import argparse
import importlib.metadata
import inspect
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ.setdefault(name,'4')
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import numpy as np
import torch
import smplx
sys.path.insert(0, str(Path(__file__).resolve().parent))
from scene_motion_tracks import load_motion_tracks, sha256

# Exact first-22 SMPL-X joint names from the official smplx joint_names module.
SLOTS = {5:(16,'left_shoulder'),6:(17,'right_shoulder'),7:(18,'left_elbow'),8:(19,'right_elbow'),
         9:(1,'left_hip'),10:(2,'right_hip'),11:(4,'left_knee'),12:(5,'right_knee'),
         13:(7,'left_ankle'),14:(8,'right_ankle'),62:(20,'left_wrist'),41:(21,'right_wrist')}
PARAMETERS = {'transl':3,'global_orient':3,'body_pose':63,'jaw_pose':3,'leye_pose':3,'reye_pose':3,
              'left_hand_pose':45,'right_hand_pose':45}


def save(path, value):
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def verify(item):
    p = Path(item['path']).resolve(strict=True)
    if sha256(p) != item['sha256']:
        raise ValueError(f'Source hash mismatch: {p}')
    return p


def template_vertices(path):
    """Read OBJ positions in original index order, without trimesh processing."""
    vertices = []
    with Path(path).open() as stream:
        for line in stream:
            fields = line.split()
            if fields and fields[0] == 'v':
                if len(fields) != 4:
                    raise ValueError('Expected plain XYZ subject-template vertices')
                vertices.append([float(x) for x in fields[1:]])
    v = np.asarray(vertices,np.float32)
    if v.shape != (10475,3) or not np.isfinite(v).all():
        raise ValueError('Expected finite 10475-vertex SMPL-X personalized template')
    return v


def sparse_world(joints):
    joints = np.asarray(joints)
    if joints.ndim != 3 or joints.shape[1] < 22 or joints.shape[2] != 3 or not np.isfinite(joints).all():
        raise ValueError('Require finite decoded SMPL-X joint positions')
    world = np.zeros((len(joints),70,3), np.float32)
    eligible = np.zeros((len(joints),70),bool)
    for target,(source,name) in SLOTS.items():
        world[:,target] = joints[:,source]; eligible[:,target] = True
    for a,b in ((5,7),(7,62),(6,8),(8,41),(9,11),(11,13),(10,12),(12,14),(9,10),(5,6)):
        if np.any(np.linalg.norm(world[:,a]-world[:,b],axis=1) <= 1e-5):
            raise ValueError('Degenerate decoded body segment')
    return world, eligible


def run(args):
    args.output = args.output.resolve(); args.output.mkdir(parents=True,exist_ok=False)
    start = time.monotonic()
    report = {'status':'RUNNING','device':'CPU','GPU_used':False,
              'personalized_goal_state_task_success':'NOT_EVALUATED'}
    save(args.output/'source_decode.json',report)
    try:
        audit = json.loads(args.source_audit.read_text())
        if audit.get('dataset') != 'arctic' or audit.get('sample_id') != 's02/box_use_01':
            raise ValueError('This pilot binds the reviewed s02/box_use_01 sequence')
        names = ('smplx_parameters','mano_parameters','object_parameters','subject_template',
                 'subject_metadata','accepted_replay','accepted_processed_motion')
        paths = {name:verify(audit['source_artifacts'][name]) for name in names}
        tracks = load_motion_tracks(paths['accepted_replay'])
        for field in ('sample_id','user_id','semantic_action'):
            if tracks.metadata[field] != audit[field]:
                raise ValueError('Raw and accepted identities/actions disagree')
        if tracks.frame_count != audit['frame_count'] or tracks.fps != audit['fps']:
            raise ValueError('Source lengths/timing disagree')
        info = json.loads(paths['subject_metadata'].read_text())[tracks.metadata['user_id']]
        gender = info['gender']
        if gender != 'female' or tracks.metadata['explicit_persona']['demographics']['gender'] != gender:
            raise ValueError('Require explicitly released female model metadata for this subject')
        acquired = json.loads(args.model_acquisition.read_text())
        if acquired.get('status') != 'PASS_OFFICIAL_FEMALE_MODEL_DOWNLOADED':
            raise ValueError('Expected official authorized female model acquisition evidence')
        model_path = verify({'path':acquired['model_path'],'sha256':acquired['sha256']})
        # These original official .npy files contain a dict, which requires pickle.
        # Their hashes are verified against the prior authorized acquisition audit.
        raw = np.load(paths['smplx_parameters'],allow_pickle=True).item()
        for name,width in PARAMETERS.items():
            value = np.asarray(raw[name])
            if value.shape != (tracks.frame_count,width) or not np.isfinite(value).all():
                raise ValueError(f'Invalid released SMPL-X parameter: {name}')
        template = template_vertices(paths['subject_template'])
        import pyarrow.parquet as pq
        row = pq.read_table(paths['accepted_processed_motion']).to_pylist()[0]
        mano = np.load(paths['mano_parameters'],allow_pickle=True).item()
        obj = np.load(paths['object_parameters'],allow_pickle=True)
        world_errors = {}
        for side in ('left','right'):
            for released,field in [('trans','trans'),('rot','global_orient'),('pose','finger_pose'),('shape','betas')]:
                # Accepted preprocessing stores released MANO parameters exactly.
                accepted = np.asarray(row[f'mano_{side}_{field}'])
                source = np.asarray(mano[side][released])
                world_errors[f'{side}_{released}'] = float(np.max(np.abs(accepted-source)))
        # Object pose is also the same released world, with only its documented mm conversion.
        world_errors['object_translation_m'] = float(np.max(np.abs(
            np.asarray(row['object_root_position']) - np.asarray(obj)[:,4:]/1000)))
        world_errors['object_root_axis_angle'] = float(np.max(np.abs(
            np.asarray(row['object_root_axis_angle']) - np.asarray(obj)[:,1:4])))
        world_errors['object_articulation'] = float(np.max(np.abs(
            np.asarray(row['object_articulation']) - np.asarray(obj)[:,0])))
        if any(error > 1e-8 for error in world_errors.values()):
            raise ValueError('Accepted hand/object world no longer matches reviewed raw coordinate frame')
        torch.set_num_threads(args.cpu_threads)
        model = smplx.SMPLX(str(model_path),gender=gender,ext='npz',batch_size=1,
            num_betas=10,num_expression_coeffs=10,flat_hand_mean=True,use_pca=False,num_pca_comps=45,
            v_template=torch.as_tensor(template,dtype=torch.float32),use_face_contour=False).cpu().eval()
        # No GPU dispatch; decoded output joints include the model regressed pelvis.
        outputs = []
        with torch.inference_mode():
            for begin in range(0,tracks.frame_count,args.batch_size):
                end = min(begin+args.batch_size,tracks.frame_count); count=end-begin
                values = {name:torch.as_tensor(np.asarray(raw[name])[begin:end],dtype=torch.float32,device='cpu')
                          for name in PARAMETERS}
                values.update(betas=torch.zeros((count,10)),expression=torch.zeros((count,10)))
                result = model(**values,return_verts=False)
                outputs.append(result.joints.detach().cpu().numpy().copy())
        joints = np.concatenate(outputs)
        world,eligible = sparse_world(joints)
        out = args.output/'released_body_world.npz'
        np.savez_compressed(out,source_keypoints_world_m=world,target_eligibility=eligible,
            smplx_joints_world_m=joints,smplx_pelvis_world_m=joints[:,0],
            released_transl_m=np.asarray(raw['transl']),source_frame_indices=tracks.source_frame_indices,
            mapped_mhr_slots=np.array(list(SLOTS),dtype=np.int64),
            mapped_smplx_joints=np.array([x[0] for x in SLOTS.values()],dtype=np.int64))
        decoder_snapshot = args.output/'decoder_snapshot.py'
        shutil.copyfile(__file__,decoder_snapshot)
        artifacts = [{'path':str(p),'sha256':sha256(p)} for p in paths.values()]
        for p in (model_path,args.model_acquisition.resolve(),args.source_audit.resolve(),
                  decoder_snapshot,Path(inspect.getfile(smplx.SMPLX)).resolve()):
            artifacts.append({'path':str(p),'sha256':sha256(p)})
        # Extra per-frame fit mismatch measurements are diagnostic, not re-registration.
        wrist_difference = {}
        for side,index in (('left',20),('right',21)):
            distances = np.linalg.norm(joints[:,index]-np.asarray(mano[side]['trans']),axis=1)
            wrist_difference[side] = {'comparison':'decoded SMPL-X wrist minus released MANO translation parameter; not necessarily identical anatomical point',
                'median_m':float(np.median(distances)),'maximum_m':float(distances.max()),'alignment_applied':False}
        report.update(status='PASS_RELEASED_SMPLX_WORLD_DECODE',dataset='arctic',
            sample_id=tracks.metadata['sample_id'],user_id=tracks.metadata['user_id'],semantic_action=tracks.metadata['semantic_action'],
            explicit_persona=tracks.metadata['explicit_persona'],frames=tracks.frame_count,fps=tracks.fps,
            timing_kind=tracks.metadata['timing_kind'],capture_timestamps_available=False,
            source_frame_index_kind=tracks.metadata['source_frame_index_kind'],
            accepted_replay={'path':str(paths['accepted_replay']),'sha256':sha256(paths['accepted_replay'])},
            motion={'path':str(out),'sha256':sha256(out)},source_artifacts=artifacts,
            source_to_replay_rotation=np.eye(3).tolist(),source_to_replay_translation_m=[0.,0.,0.],
            coordinate_basis='Official ARCTIC forward_gt_world; exact accepted raw MANO/object world binding; no camera rotation, scaling, centering or wrist alignment',
            current_raw_to_accepted_checks=world_errors,
            model={'gender':gender,'gender_source':'released misc.json $.s02.gender',
                'personalized_template':str(paths['subject_template']),'zero_betas':True,'zero_expression':True,
                'flat_hand_mean':True,'use_pca':False,'num_pca_comps':45,'num_betas':10,
                'source_parameter_units':'original metres; body transl is not divided by1000 and is not the pelvis joint'},
            decoded_joint_shape=list(joints.shape),mapped_joint_slots={str(k):{'smplx_index':v[0],'name':v[1]} for k,v in SLOTS.items()},
            eligibility_definition='True only in12 mapped released-model joint slots; not visual visibility or confidence. All other slots are zero and ineligible.',
            source_joint_confidence=None,source_joint_confidence_reason='Not released for this raw fitted sample.',
            pelvis_minus_transl_m={'median_norm':float(np.median(np.linalg.norm(joints[:,0]-np.asarray(raw['transl']),axis=1)))},
            wrist_fit_difference_diagnostic=wrist_difference,
            software={'smplx':importlib.metadata.version('smplx'),'torch':torch.__version__,'numpy':np.__version__},
            source_assets_modified=False,robot_retargeting_executed=False,physics_success='NOT_EVALUATED',
            model_and_source_redistribution='No public redistribution of licensed model, template or raw parameters; local authorized research use only.',
            official_sources=['https://github.com/zc-alexfan/arctic/blob/master/common/body_models.py',
                'https://github.com/zc-alexfan/arctic/blob/master/src/arctic/processing.py',
                'https://github.com/vchoutas/smplx/blob/main/smplx/joint_names.py',
                'https://smpl-x.is.tue.mpg.de/modellicense.html'],
            limitations=['Released SMPL-X fitted joints are not direct motion-capture ground-truth joint observations.',
                'Body and MANO fits may disagree; no artificial wrist alignment is introduced.',
                'No source room geometry or new participant attributes are inferred.'])
        for item in artifacts:
            verify(item)
    except Exception as exc:
        report.update(status='FAIL',error=f'{type(exc).__name__}: {exc}',traceback=traceback.format_exc())
        raise
    finally:
        report['wall_seconds']=time.monotonic()-start
        save(args.output/'source_decode.json',report)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-audit',type=Path,required=True)
    p.add_argument('--model-acquisition',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--batch-size',type=int,default=32)
    p.add_argument('--cpu-threads',type=int,default=4)
    args=p.parse_args()
    if not 1<=args.batch_size<=64 or not 1<=args.cpu_threads<=8:
        p.error('Bound CPU batch size1..64 and threads1..8')
    report=run(args)
    print(json.dumps({'status':report['status'],'frames':report['frames'],'motion':report['motion'],
                      'report':str(args.output/'source_decode.json'),'wall_seconds':report['wall_seconds']}))


if __name__=='__main__':
    main()
