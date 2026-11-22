"""Recover source categorical hand states without inventing finger joint angles."""
from pathlib import Path
from collections import Counter
import json,hashlib
import numpy as np

root=Path(__file__).resolve().parents[1]
index=json.loads((root/'motion_player/index.json').read_text())['samples']
source=root/'outputs/recheck700_20261015/input/motion_player/bundles/ntu_g1_skeleton_cohort59/samples'
out=root/'outputs/repair50_20261019/ntu3_source_hand_states_v1'
out.mkdir(exist_ok=False)
(out/'audit_snapshot.py').write_bytes(Path(__file__).read_bytes())
labels={0:'unknown',1:'not_tracked',2:'open',3:'closed',4:'lasso'}
rows=[]
for number in [605,606,607]:
    row=next(x for x in index if x['number']==number);folder=source/row['sample_id']
    raw=folder/'source.skeleton';motion=folder/'motion.npz'
    meta=json.loads((folder/'retarget_result.json').read_text())
    raw_hash=hashlib.sha256(raw.read_bytes()).hexdigest()
    assert raw_hash==meta['source_skeleton_sha256']
    lines=iter(raw.read_text().splitlines());frames=int(next(lines));selected=[]
    for k in range(frames):
        found=[]
        for _ in range(int(next(lines))):
            body=next(lines).split();count=int(next(lines))
            for j in range(count):next(lines)
            if body[0]==meta['body_tracking_id']:
                assert len(body)==10 and count==25
                found.append(body)
        assert len(found)==1;selected.append(found[0])
    with np.load(motion,allow_pickle=False) as archive:
        assert np.array_equal(archive['source_frame_indices'],np.arange(frames))
        times=archive['target_times_seconds'].copy();assert len(times)==frames
    entry=dict(id=number,sample_id=row['sample_id'],evidence_link=f'https://personarobotbench.zhanghaichao.xyz/proxy/8765/status700.html#clip-{number}',
        raw_skeleton_sha256=raw_hash,baseline_motion_sha256=hashlib.sha256(motion.read_bytes()).hexdigest(),
        archived_clock_sha256=hashlib.sha256(times.tobytes()).hexdigest(),frames=frames,hands={})
    arrays=dict(target_times_seconds=times,source_frame_indices=np.arange(frames))
    for side,confidence_column,state_column in [('left',2,3),('right',4,5)]:
        confidence=np.array([int(x[confidence_column]) for x in selected])
        state=np.array([int(x[state_column]) for x in selected])
        assert set(confidence)<=set([0,1]) and set(state)<=set(labels)
        usable=(confidence==1)&np.isin(state,[2,3,4])
        arrays[side+'_state']=state;arrays[side+'_confidence']=confidence;arrays[side+'_usable_categorical_observation']=usable
        entry['hands'][side]=dict(state_counts={labels[k]:v for k,v in Counter(state.tolist()).items()},
            high_confidence_observed_category_frames=int(usable.sum()),
            high_confidence_open_frames=np.flatnonzero(usable&(state==2)).tolist(),
            high_confidence_closed_frames=np.flatnonzero(usable&(state==3)).tolist(),
            unknown_or_not_tracked_is_not_closed=True)
    np.savez_compressed(out/f'{number}_private_source_hand_states.npz',**arrays)
    assert hashlib.sha256(raw.read_bytes()).hexdigest()==raw_hash
    rows.append(entry)
report=dict(status='PASS_RAW_CATEGORICAL_HAND_STATE_EXTRACTION',
    field_schema_source='https://github.com/shahroudy/NTURGB-D/blob/master/Matlab/read_skeleton_file.m',
    state_enum_source='https://www.mathworks.com/help/imaq/acquire-image-and-body-data-using-kinect-v2.html',
    categories=labels,scope='Observed Kinect categories with missingness; not observed finger angles, object grasp, or persona success',
    source_arrays_or_timestamps_modified=False,finger_joint_angles_observed=False,task_success_claim=False,samples=rows)
(out/'report.json').write_text(json.dumps(report,indent=2))
print(json.dumps(rows,indent=2))
