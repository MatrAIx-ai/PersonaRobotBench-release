#!/usr/bin/env python3
"""Range-read one indexed ActionSense native body/finger interval, without IK.

The existing 23-body export supplies an independently checked source-row and
clock binding. Without a genuine prepared camera descriptor, no camera sync is
claimed. Finger segment roots are never relabeled as measured fingertips.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import time
import numpy as np

from actionsense_hand_sensor import (ROOT, STREAMS, RangeReader, sha256, lower_bound,
                                     nearest_alignment, segment_names, json_attr, hand_variation)


def artifact(path):
    p = Path(path).resolve()
    return {'path': str(p), 'sha256': sha256(p)}


def checked(ref):
    p = Path(ref['path']).resolve()
    if not p.is_file() or sha256(p) != ref['sha256']: raise ValueError(f'Artifact changed: {p}')
    return p


def select_sample(manifest_path, sample_id):
    manifest_path = Path(manifest_path).resolve()
    rows = json.loads(manifest_path.read_text())['samples']
    matches = [r for r in rows if r['sample_id'] == sample_id]
    if len(matches) != 1: raise ValueError('Need one unique manifest sample')
    row = matches[0]
    parsed = re.fullmatch(r'(S\d+)_split(\d+)_label\d+', sample_id)
    if not parsed or row['user_id'] != parsed[1]: raise ValueError('Sample/participant binding differs')
    body_path = (ROOT/row['files']['motion']).resolve()
    metadata = row['provenance']['xsens']
    if sha256(body_path) != metadata['sha256']: raise ValueError('Existing released-body export changed')
    source = metadata['source_url']
    if not source.startswith('https://data.csail.mit.edu/ActionNet/wearable_data/') or f'_experiment_{row["user_id"]}/' not in source:
        raise ValueError('Sensor recording URL does not match participant/source provider')
    first, last = metadata['source_frame_range_half_open']
    start, stop = metadata['source_epoch_range_half_open']
    if not (0 <= first < last and 2 <= last-first <= 1200 and 0 < stop-start <= 15):
        raise ValueError('Bounded <=15s, <=1200-row indexed interval required')
    with np.load(body_path, allow_pickle=False) as z:
        times, joints = z['timestamps'].copy(), z['joints'].copy()
    if (times.shape != (last-first,) or joints.shape != (last-first, 23, 3)
            or not np.isfinite(times).all() or not np.isfinite(joints).all() or np.any(np.diff(times) <= 0)):
        raise ValueError('Malformed existing23-segment export')
    return row, metadata, body_path, times, joints, 'split'+parsed[2]


def verify_released_body(times, positions_cm, existing_relative_s, existing_joints_m, interval_start):
    if (positions_cm.ndim != 3 or positions_cm.shape[1] not in (23,63) or positions_cm.shape[2] != 3
            or times.shape != existing_relative_s.shape or np.any(np.diff(times) <= 0)):
        raise ValueError('Native body stream shape/clock mismatch')
    dt = np.max(np.abs((times-interval_start)-existing_relative_s))
    dp = np.max(np.abs(positions_cm[:,:23]/100.-existing_joints_m))
    if not np.isfinite([dt,dp]).all() or dt > 1e-8 or dp > 1e-7:
        raise ValueError(f'Native source does not reproduce existing body export: {dt}s, {dp}m')
    return {'passed': True, 'max_time_error_s': float(dt), 'max_body_position_error_m': float(dp),
            'scope': 'same indexed native rows, positions/100 and timestamps-interval_start; no camera alignment'}


def optional_camera_targets(descriptor, row, interval):
    if descriptor is None: return None, None
    descriptor = Path(descriptor).resolve(); d = json.loads(descriptor.read_text())
    if any(d[k] != row[k] for k in ('sample_id','user_id','action')):
        raise ValueError('Camera descriptor identity/action mismatch')
    if d.get('timestamp_clock', 'unix_epoch') != 'unix_epoch': raise ValueError('Need actual epoch camera clock')
    if len(d['views']) != 1: raise ValueError('Select a descriptor containing exactly one actual camera')
    view = d['views'][0]
    path = (ROOT/view['selected_timestamps_file']).resolve()
    if sha256(path) != view['selected_timestamps_sha256']: raise ValueError('Camera timestamps changed')
    video = (ROOT/view['video_file']).resolve()
    if sha256(video) != view['video_sha256']: raise ValueError('Camera video changed')
    with np.load(path, allow_pickle=False) as z:
        secs,nsecs,indices = z['source_epoch_seconds'].copy(),z['source_nanoseconds'].copy(),z['source_frame_index'].copy()
    if (secs.ndim != 1 or len(secs)<2 or nsecs.shape != secs.shape or indices.shape != secs.shape
            or secs.dtype.kind not in 'iu' or nsecs.dtype.kind not in 'iu'
            or np.any(nsecs < 0) or np.any(nsecs >= 10**9) or np.any(np.diff(indices) <= 0)):
        raise ValueError('Malformed released camera seconds/nanoseconds/index arrays')
    epoch_ns = secs.astype(np.int64)*10**9+nsecs
    targets = epoch_ns.astype(float)/1e9
    if np.any(np.diff(epoch_ns) <= 0) or targets[0] < interval[0]-1e-6 or targets[-1] >= interval[1]+1e-6:
        raise ValueError('Camera timestamps lie outside indexed native interval')
    return {'camera_epoch_ns': epoch_ns, 'camera_source_frame_indices': indices}, {
        'descriptor': artifact(descriptor), 'timestamps': artifact(path), 'video': artifact(video),
        'camera_id': view['camera_id'], 'frames': len(targets), 'actual_released_epoch_clock': True,
        'spatial_camera_to_xsens_registration_established': False}


def extract_interval(manifest, sample_id, output, camera_descriptor=None, max_bytes=64*1024**2):
    import h5py
    started=time.perf_counter(); output=Path(output).resolve()
    if output.exists(): raise FileExistsError('Use a fresh interval output directory')
    row,meta,body_path,existing_t,existing_p,session=select_sample(manifest,sample_id)
    interval=meta['source_epoch_range_half_open']; first,last=meta['source_frame_range_half_open']
    camera_arrays,camera_evidence=optional_camera_targets(camera_descriptor,row,interval)
    arrays={}; report={'schema_version':1,'dataset':'ActionSense','sample_id':sample_id,'user_id':row['user_id'],
        'session':session,'action':row['action'],'source_manifest':artifact(manifest),'existing_body_export':artifact(body_path),
        'source_url':meta['source_url'],'source_epoch_interval_half_open_s':interval,
        'explicit_persona':row.get('explicit_persona',{}),'persona_evidence':row.get('persona_evidence',{}),
        'temporary_condition':row.get('condition',{}),'streams':{},'camera_alignment':camera_evidence,
        'created_utc':datetime.now(timezone.utc).isoformat(),'model_inference':False,'pose_resampling':False,
        'script':artifact(__file__),'range_reader_implementation':artifact(ROOT/'scripts/actionsense_hand_sensor.py')}
    with RangeReader(meta['source_url'],max_bytes=max_bytes) as remote:
        with h5py.File(remote,'r') as h:
            pg=h['xsens-segments/position_cm']
            native_t=pg['time_s'][first:last].reshape(-1);native_p=pg['data'][first:last]
            if lower_bound(pg['time_s'],interval[0]) != first or lower_bound(pg['time_s'],interval[1]) != last:
                raise ValueError('Released indexed source rows no longer match epoch interval')
            report['existing_body_reproduction']=verify_released_body(native_t,native_p,existing_t,existing_p,interval[0])
            arrays.update(target_native_epoch_s=native_t,target_native_position_row_indices=np.arange(first,last),
                          target_existing_body_relative_times_s=existing_t)
            targets=native_t
            if camera_arrays:
                arrays.update(camera_arrays); targets=camera_arrays['camera_epoch_ns'].astype(float)/1e9
            # Native streams retain true individual clocks, including a 25ms bracket.
            start=min(native_t[0],targets[0])-.025;stop=max(native_t[-1],targets[-1])+.025
            report['requested_native_interval_with_bracket_s']=[float(start),float(stop)]
            report['target_clock']='released_camera_epoch' if camera_arrays else 'released_native_position_epoch'
            for key,path in STREAMS.items():
                if path not in h:
                    report['streams'][key]={'status':'NOT_RELEASED_IN_THIS_RECORDING'};continue
                g=h[path];lo,hi=lower_bound(g['time_s'],start),lower_bound(g['time_s'],stop)
                if not 2 <= hi-lo <= 1204: raise ValueError(f'Bounded interval length exceeded in {path}')
                data=g['data'][lo:hi];times=g['time_s'][lo:hi].reshape(-1)
                nearest,error=nearest_alignment(times,targets)
                arrays[key]=data;arrays[key+'_epoch_s']=times;arrays[key+'_native_row_indices']=np.arange(lo,hi)
                arrays[key+'_target_nearest_index']=nearest;arrays[key+'_target_time_error_s']=error
                for extra in ('xsens_sample_number','xsens_time_since_start_s'):
                    if extra in g: arrays[key+'_'+extra]=g[extra][lo:hi]
                attrs={k:json_attr(v) for k,v in g.attrs.items()}
                report['streams'][key]={'status':'RETAINED_NATIVE','hdf5_group':path,'attributes':attrs,
                    'source_rows_half_open':[lo,hi],'source_shape':list(g['data'].shape),'retained_shape':list(data.shape),
                    'finite':bool(np.isfinite(data).all()),'span_rate_hz':float((len(times)-1)/(times[-1]-times[0])),
                    'max_nearest_target_time_error_s':float(np.max(np.abs(error)))}
            report['http']={'remote_size_bytes':remote.size,'received_bytes':remote.transferred,
                'range_requests':remote.requests,'validators':remote.validators,'max_bytes':max_bytes,
                'full_recording_downloaded':False}
    pos=arrays['segment_positions_cm']; orientations=arrays.get('segment_orientations_wxyz')
    names=segment_names(report['streams']['segment_positions_cm']['attributes'],3)[:pos.shape[1]]
    if len(names)!=pos.shape[1] or pos.shape[1] not in (23,63): raise ValueError('Unexpected original segment labels')
    arrays['segment_names']=np.asarray(names)
    report['body_segments']=23;report['finger_segments']=max(0,len(names)-23)
    if orientations is not None:
        qnames=segment_names(report['streams']['segment_orientations_wxyz']['attributes'],4)[:orientations.shape[1]]
        if qnames!=names or orientations.shape[-1]!=4: raise ValueError('Position/orientation labels differ')
        same=np.array_equal(arrays['segment_positions_cm_epoch_s'],arrays['segment_orientations_wxyz_epoch_s'])
        report['position_orientation_native_timestamps_equal']=same
        report['quaternion_norm_max_deviation']=float(np.max(np.abs(np.linalg.norm(orientations,axis=-1)-1)))
        if same and len(names)==63: report['hand_numerical_diagnostics']=hand_variation(pos,orientations,names)
    report['status']='ACQUIRED_NATIVE_INTERVAL_RELIABILITY_UNVERIFIED'
    report['physical_task_success']='NOT_EVALUATED'
    report['limitations']=[
        'Released sensor estimates are not ground truth; early glove hardware may have constant channels or jumps.',
        '23 body segment origins and at most40 hand segment origins are retained; distal roots are not measured fingertip endpoints.',
        'Position units remain released centimeters; orientation order remains released scalar-first wxyz.',
        'Sensor clocks remain separate original HDF5 epochs. Nearest indices are diagnostics, not resampled robot poses.',
        'No camera-to-Xsens rigid registration, object motion, knife assumption, humanoid or physical grasp is produced.',
        'Without camera_alignment, target rows are native position samples, not camera frames or a22fps grid.',
        'Dataset split labels and external-camera split labels must not be assumed to correspond; verify epoch coverage.',
        'Numeric finiteness/variation does not certify hand tracking accuracy or reliable personal style.']
    output.mkdir(parents=True);npz=output/'native_hand_body.npz'
    with npz.open('xb') as f: np.savez_compressed(f,**arrays)
    report['output']={**artifact(npz),'bytes':npz.stat().st_size,
        'keys':{k:{'shape':list(v.shape),'dtype':str(v.dtype)} for k,v in arrays.items()}}
    report['elapsed_seconds']=time.perf_counter()-started
    (output/'extraction.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,default=ROOT/'manifests/actionsense.json')
    p.add_argument('--sample',required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--camera-descriptor',type=Path)
    p.add_argument('--max-transfer-mib',type=int,default=64)
    a=p.parse_args()
    if not 1<=a.max_transfer_mib<=64:p.error('Hard transfer cap must be1..64MiB')
    result=extract_interval(a.manifest,a.sample,a.output,a.camera_descriptor,a.max_transfer_mib*1024**2)
    print(json.dumps({k:result[k] for k in ('status','sample_id','body_segments','finger_segments',
        'existing_body_reproduction','target_clock','elapsed_seconds')},indent=2))


if __name__=='__main__':main()
