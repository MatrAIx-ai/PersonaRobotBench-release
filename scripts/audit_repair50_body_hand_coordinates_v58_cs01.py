"""Read-only coordinate coherence for licensed source body and existing hand replay.

No alignment is fitted to task outcomes, no source arrays are written, and no
robot trajectory is created. Report mismatches before proposing morphology.
"""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import pyarrow.parquet as pq

parser=argparse.ArgumentParser()
parser.add_argument('--output',type=Path,required=True)
args=parser.parse_args()
args.output.mkdir(exist_ok=False)
root=Path(__file__).resolve().parents[1]
base=root/'outputs/repair50_20261019'
body_root=Path('/dev/shm/robobench_repair50_resume_20261020/smplx_source47_v3')
mano_root=base/'arctic47_mano_decode_v1'

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def stats(values):
    return dict(median=float(np.median(values)),p95=float(np.percentile(values,95)),max=float(np.max(values)))

body_report=json.loads((body_root/'report.json').read_text())
body_by_id={row['id']:row for row in body_report['samples']}
mano_report=json.loads((mano_root/'report.json').read_text())
mano_by_id={row['id']:row for row in mano_report['samples']}
assert set(body_by_id)==set(mano_by_id)==set(range(454,501))
(args.output/'auditor_snapshot.py').write_bytes(Path(__file__).read_bytes())
rows=[]
for shard in sorted((base/'native_ik47_v1').glob('shard_*')):
    if not shard.is_dir():continue
    for item in json.loads((shard/'report.json').read_text())['samples']:
        n=item['id'];audit_path=Path(item['audit']);audit=json.loads(audit_path.read_text())
        assert audit['id']==n and audit['status']=='PASS_SOURCE_PRESERVATION_AND_MORPHOLOGY_FK'
        assert len(audit['processed_files'])==1
        processed=Path(audit['processed_files'][0]['path'])
        assert sha(processed)==audit['processed_files'][0]['sha256']
        body_path=body_root/str(n)/'source_body_geometry.npz'
        mano_path=mano_root/str(n)/'source_geometry.npz'
        assert sha(body_path)==body_by_id[n]['output_sha256']
        assert sha(mano_path)==mano_by_id[n]['output_sha256']
        with np.load(body_path,allow_pickle=False) as archive:
            joints=archive['smplx_joints_world_m'].copy()
            times=archive['target_times_seconds'].copy()
            frame_indices=archive['source_frame_indices'].copy()
        with np.load(mano_path,allow_pickle=False) as archive:
            wrists={side:archive[side+'_model_joints_world_m'][:,0,:].copy() for side in ('left','right')}
            assert np.array_equal(frame_indices,archive['source_frame_indices'])
            assert np.array_equal(times,archive['nominal_times_seconds'])
        loaded=pq.ParquetFile(processed).read(columns=['fps','mano_left_joints','mano_right_joints']).to_pylist()[0]
        assert np.array_equal(times,np.arange(len(joints),dtype=np.float64)/loaded['fps'])
        assert hashlib.sha256(times.tobytes()).hexdigest()==body_by_id[n]['original_archive_clock_sha256']
        row=dict(id=n,evidence_link=item['evidence_link'],frames=len(joints),
                 source_body_decode_sha256=sha(body_path),source_hand_decode_sha256=sha(mano_path),
                 source_body_parameters_sha256=body_by_id[n]['source_body_sha256'],
                 source_hand_parameters_sha256=mano_by_id[n]['source_sha256'],
                 processed_sha256=sha(processed),coordinate_conversion_fitted=False,
                 source_arrays_or_timestamps_modified=False,hands={})
        for side,index in [('left',20),('right',21)]:
            current=np.asarray(loaded['mano_'+side+'_joints'])[:,0,:]
            assert current.shape==wrists[side].shape
            delta=joints[:,index,:]-wrists[side]
            row['hands'][side]=dict(
                raw_MANO_to_loaded_wrist_error_m=stats(np.linalg.norm(current-wrists[side],axis=1)),
                source_SMPLX_to_raw_MANO_wrist_error_m=stats(np.linalg.norm(delta,axis=1)),
                source_SMPLX_to_loaded_wrist_error_m=stats(np.linalg.norm(joints[:,index,:]-current,axis=1)),
                median_SMPLX_minus_MANO_offset_m=np.median(delta,axis=0).tolist())
        spine=joints[:,12]-joints[:,0]
        spine/=np.linalg.norm(spine,axis=1)[:,None]
        row['median_source_spine_up_direction']=np.median(spine,axis=0).tolist()
        row['first_source_pelvis_m']=joints[0,0].tolist()
        row['body_joint_world_bounds_m']=[joints[:,:22].reshape(-1,3).min(0).tolist(),joints[:,:22].reshape(-1,3).max(0).tolist()]
        assert sha(processed)==row['processed_sha256'] and sha(body_path)==row['source_body_decode_sha256'] and sha(mano_path)==row['source_hand_decode_sha256']
        rows.append(row)
        print('BODY_HAND_COORDINATES',n,row['hands']['left']['source_SMPLX_to_loaded_wrist_error_m'],flush=True)
assert {row['id'] for row in rows}==set(range(454,501))
report=dict(status='COMPLETE_READ_ONLY_COORDINATE_DIAGNOSTIC_NOT_REPLAY_OR_TASK_ACCEPTANCE',
            samples=sorted(rows,key=lambda x:x['id']),
            source_arrays_or_timestamps_modified=False,G1_retarget_created=False,
            task_success='NOT_VALIDATED',source_body_and_hand_model_identity='Separate released source fits; mismatch reported rather than corrected')
(args.output/'report.json').write_text(json.dumps(report,indent=2))
