"""Inspect native fingertip/thumb evidence before inferring more finger motion."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
from fit_sports_initial_contact import source_for
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
rows=[]
for number in (605,606,607):
    source,file,digest=source_for(number)
    names=list(source['source_joint_names']);ids=[names.index(n+'Right') for n in ('Wrist','Hand','HandTip','Thumb')]
    xyz=source['source_positions_m'][:,ids];states=source['source_tracking_states'][:,ids];times=source['target_times_seconds']
    wrist,hand,tip,thumb=xyz.transpose(1,0,2)
    lengths=np.linalg.norm(hand-wrist,axis=1)
    ratio=np.linalg.norm(tip-hand,axis=1)/np.maximum(lengths,1e-9)
    span=np.linalg.norm(tip-thumb,axis=1)/np.maximum(lengths,1e-9)
    tracked=(states==2).all(1);finite=np.isfinite(xyz).all((1,2));usable=tracked&finite&(lengths>.025)&(lengths<.16)
    destination=a.output/f'{number}_private_landmark_probe.npz'
    np.savez_compressed(destination,target_times_seconds=times,source_tracking_states=states,all_four_tracked=tracked,geometry_usable=usable,tip_to_hand_over_palm_length=ratio,tip_to_thumb_over_palm_length=span)
    def summary(values):return dict(min=float(values.min()),median=float(np.median(values)),max=float(values.max())) if len(values) else None
    rows.append(dict(number=number,source_motion_sha256=digest,native_keys=len(times),four_landmarks_tracked=int(tracked.sum()),usable_geometric_observations=int(usable.sum()),tip_extension_ratio=summary(ratio[usable]),tip_thumb_span_ratio=summary(span[usable]),source_file_unchanged=hashlib.sha256(file.read_bytes()).hexdigest()==digest,private_probe_sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),scope='Native landmark evidence survey only; no robot finger references inferred and no missing observations filled'))
(a.output/'report.json').write_text(json.dumps(dict(status='NATIVE_LANDMARK_EVIDENCE_SURVEY_NOT_TASK_SUCCESS',samples=rows,code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2))
print(json.dumps(rows,indent=2))
