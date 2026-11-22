#!/usr/bin/env python3
"""Bind an existing released SMPL-X cache to an actual accepted ARCTIC replay.

CPU only: no decoding, video reconstruction, alignment, morphology scaling,
source mutation or missing-persona inference. Optionally run the existing H1_2
retarget after establishing the exact common source world and frame clock.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import time
import traceback

os.environ['CUDA_VISIBLE_DEVICES']=''
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ.setdefault(name,'2')
import numpy as np
from batch100_arctic_grounding import ROOT,read,ref,checked,fresh,verify_source
from humanoid_source_retarget import load_humanoid_tracks,retarget
from scene_motion_tracks import load_motion_tracks

MAPPED={5:16,6:17,7:18,8:19,9:1,10:2,11:4,12:5,13:7,14:8,62:20,41:21}


def check_cache_identity(cache,row,tracks):
    if cache.get('status')!='PASS_RELEASED_SMPLX_WORLD_DECODE_SOURCE_ONLY' or cache.get('dataset')!='arctic':
        raise ValueError('Require an existing verified source-only released body cache')
    for key in ('sample_id','user_id'):
        if cache.get(key)!=row[key] or tracks.metadata[key]!=row[key]:raise ValueError('Body/replay source identity differs')
    if cache.get('semantic_action')!=row['action'] or tracks.metadata['semantic_action']!=row['action']:
        raise ValueError('Body/replay semantic action differs')
    if cache.get('explicit_persona')!=row.get('explicit_persona',{}) or tracks.metadata['explicit_persona']!=row.get('explicit_persona',{}):
        raise ValueError('Explicit released persona differs')
    if (cache.get('frames')!=tracks.frame_count or cache.get('fps')!=tracks.fps or tracks.fps!=30.
            or cache.get('capture_timestamps_available') is not False or tracks.source_timestamps_seconds is not None):
        raise ValueError('Full original frame clock must remain nominal30Hz, without invented timestamps')
    if (not np.array_equal(cache.get('source_to_replay_rotation'),np.eye(3))
            or not np.array_equal(cache.get('source_to_replay_translation_m'),np.zeros(3))):
        raise ValueError('Cannot re-align released source body to independent hand fits')


def check_cached_arrays(z,indices,raw):
    n=len(indices);world=z['source_keypoints_world_m'];eligible=z['target_eligibility'];joints=z['smplx_joints_world_m']
    if (world.shape!=(n,70,3) or eligible.shape!=(n,70) or eligible.dtype.kind!='b'
            or joints.ndim!=3 or joints.shape[0]!=n or joints.shape[1]<22 or joints.shape[2]!=3
            or not np.isfinite(world).all() or not np.isfinite(joints).all()
            or not np.array_equal(z['source_frame_indices'],indices)
            or not np.array_equal(indices,np.arange(n))):raise ValueError('Cached source frame/array coverage differs')
    slots=list(MAPPED);unused=[i for i in range(70) if i not in slots]
    if (not eligible[:,slots].all() or eligible[:,unused].any() or np.any(world[:,unused]!=0)
            or any(not np.array_equal(world[:,a],joints[:,b]) for a,b in MAPPED.items())):
        raise ValueError('Sparse joint mapping or released-target eligibility differs')
    if (not np.array_equal(z['smplx_pelvis_world_m'],joints[:,0])
            or not np.array_equal(z['released_transl_m'],raw['transl'])):
        raise ValueError('True decoded pelvis and released translation must remain distinct and unchanged')


def bind(replay,cache_path,output,fit_h1=False):
    started=time.monotonic();replay=Path(replay).resolve();cache_path=Path(cache_path).resolve();output=Path(output).resolve()
    if output.exists():raise FileExistsError('Use a fresh binding attempt')
    tracks=load_motion_tracks(replay)
    if tracks.metadata['dataset']!='arctic':raise ValueError('Only actual accepted ARCTIC motion is supported')
    manifest=checked({'path':tracks.metadata['source_manifest'],'sha256':tracks.metadata['source_manifest_sha256']})
    matching=[s for s in read(manifest)['samples'] if s['sample_id']==tracks.metadata['sample_id']]
    if len(matching)!=1:raise ValueError('Missing/duplicate accepted source row')
    row=matching[0];cache=read(cache_path);check_cache_identity(cache,row,tracks)
    cache_refs=cache['source_artifacts']+[cache['motion'],cache['source_row'],cache['source_manifest']]
    for artifact in cache_refs:checked(artifact)
    cache_row=read(cache['source_row']['path'])
    if cache_row!=row:raise ValueError('Body cache source record differs from accepted frozen manifest')
    gender=row.get('explicit_persona',{}).get('demographics',{}).get('gender')
    if gender not in ('male','female') or cache['model']['gender']!=gender:
        raise ValueError('No model gender inferred/substituted for unannotated participants')
    from batch100_arctic_body import bound_inputs,validate_raw_arrays
    paths=bound_inputs(row,gender)
    if cache['source_artifacts'][:5]!=[ref(p) for p in paths.values()]:
        raise ValueError('Body parameters/template/MANO/object source chain differs')
    raw=np.load(paths['smplx_body_motion'],allow_pickle=True).item()
    hands=np.load(paths['motion'],allow_pickle=True).item();obj=np.load(paths['articulated_object_motion'],allow_pickle=False)
    if validate_raw_arrays(raw,hands,obj)!=tracks.frame_count:raise ValueError('Raw body/hand/object frame counts differ')
    with np.load(checked(cache['motion']),allow_pickle=False) as arrays:check_cached_arrays(arrays,tracks.source_frame_indices,raw)
    # Inspect the exact accepted processed source, not a reconstructed world guess.
    motion_refs=[x for x in tracks.metadata['source_artifacts'] if x['sha256']==tracks.metadata['source_motion_sha256']]
    if len(motion_refs)!=1:raise ValueError('Ambiguous accepted processed motion')
    motion=checked(motion_refs[0])
    from robotic_grounding.retarget.data_logger import ManoSharpaData
    from arctic_pilot10 import verify_loaded_source
    source=verify_source(row);processed=ManoSharpaData.from_parquet(str(motion.parent))
    if processed.sequence_id!=source['native_sequence_id']:raise ValueError('Accepted processed source identity differs')
    same_world=verify_loaded_source(processed,source)
    output.mkdir(parents=True)
    snapshot=output/'binder_snapshot.py';snapshot.write_bytes(Path(__file__).read_bytes())
    bound={**cache,'status':'PASS_RELEASED_SMPLX_WORLD_DECODE','accepted_replay':ref(replay),
           'source_cache':ref(cache_path),'source_artifacts':cache['source_artifacts']+[ref(cache_path),ref(motion),ref(manifest),ref(snapshot)],
           'accepted_robot_replay_bound':True,'new_source_decoding_performed':False,
           'robot_retargeting_executed':False,'source_world_binding':same_world,
           'timing_kind':tracks.metadata['timing_kind'],'source_assets_modified':False,
           'limitations':cache['limitations']+['This new evidence binds the frozen source-only body cache to an actual completed accepted hand/object replay. It does not change or re-decode source arrays.','SMPL-X/MANO independent fit differences remain; source-to-replay rotation is identity and translation zero.']}
    bound_path=output/'source_decode.json';fresh(bound_path,bound)
    result={'dataset':'arctic','sample_id':row['sample_id'],'user_id':row['user_id'],'semantic_action':row['action'],
            'explicit_persona':row['explicit_persona'],'status':'PASS_EXISTING_BODY_CACHE_BOUND',
            'source_binding':ref(bound_path),'source_frames':tracks.frame_count,'nominal_fps':tracks.fps,
            'gpu_used':False,'new_model_inference':False,'primary_metric':'NOT_EVALUATED'}
    if fit_h1:
        template=ROOT/'outputs/humanoid_source_pilot/arctic_h1_2_config.json';config=read(template)
        if config['robot_kind']!='h1_2' or config['wrist_position_gate_m']!=.02 or config['wrist_rotation_gate_rad']!=.2:
            raise ValueError('Retain the verified original H1_2 profile and unchanged gates')
        config.update(accepted_replay=ref(replay),source_world=ref(bound_path),parent_template=ref(template))
        config_path=output/'humanoid_config.json';fresh(config_path,config)
        try:
            fitted=retarget(config_path,output/'humanoid');evidence=output/'humanoid/retarget_evidence.json'
            load_humanoid_tracks(evidence)
            result.update(status=fitted['status'],humanoid_evidence=ref(evidence),target_fit_gate=fitted['target_fit_gate'],
                          all_frame_fk_readback='PASS',diagnostics={k:v for k,v in fitted['diagnostics'].items() if k!='fits'},
                          render_command=[str(ROOT/'.venv-isaac6-v2d/bin/python'),str(ROOT/'scripts/render_humanoid_motion_only.py'),
                                          '--humanoid-evidence',str(evidence),'--output',str(ROOT/'data/isaac/arctic_humanoid_scale100'/row['sample_id'].replace('/','__')/output.name)])
        except Exception as exc:
            result.update(status='FAIL_HUMANOID_ATTEMPT',error=str(exc),traceback=traceback.format_exc())
    for artifact in cache_refs:checked(artifact)
    result.update(elapsed_seconds=time.monotonic()-started,original_cache_unchanged=True)
    fresh(output/'binding_evidence.json',result);print(json.dumps(result,indent=2));return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--accepted-replay',type=Path,required=True)
    p.add_argument('--source-cache',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--fit-h1',action='store_true');a=p.parse_args()
    r=bind(a.accepted_replay,a.source_cache,a.output,a.fit_h1);return int(r['status'].startswith('FAIL'))


if __name__=='__main__':raise SystemExit(main())
