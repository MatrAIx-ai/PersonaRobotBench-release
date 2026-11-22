"""Source-contact calibration of one constant initial object translation.

Uses only early MANO fingertip/object proximity and the existing robot mapping.
No task rewards, final goals, frame edits, or runtime object commands enter fit.
"""
from pathlib import Path
import argparse,json,hashlib,numpy as np
from robotic_grounding.retarget.data_logger import ManoSharpaData

p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
card=json.loads((a.input/'package_report.json').read_text());audit_path=Path(card['source_audit']);audit=json.loads(audit_path.read_text())
assert audit['status']=='PASS_SOURCE_PRESERVATION_AND_MORPHOLOGY_FK'
for f in audit['processed_files']:assert hashlib.sha256(Path(f['path']).read_bytes()).hexdigest()==f['sha256']
sequence_dir=next(parent for parent in Path(audit['processed_files'][0]['path']).parents if parent.name.startswith('sequence_id='))
d=ManoSharpaData.from_parquet(str(sequence_dir.parent),filters=[('sequence_id','==','dataset_'+audit['sample_id'].replace('/','_'))])
names=['thumb','index','middle','ring','pinky'];records=[]
for side in ('left','right'):
    human=np.asarray(getattr(d,'mano_'+side+'_joints'));distance=np.asarray(getattr(d,'mano_'+side+'_tips_distance'))
    robot=np.asarray(getattr(d,'robot_'+side+'_frames'));frames=getattr(d,side+'_robot_frame_names')
    for j,name in enumerate(names):
        r=robot[:,frames.index(side+'_'+name+'_tip_site'),:3];h=human[:,4*(j+1)]
        for k in np.flatnonzero(distance[:,j]<=.01):
            records.append((int(k),side,name,(r[k]-h[k]).tolist()))
report={'id':card['id'],'status':'INSUFFICIENT_EARLY_SOURCE_CONTACTS','scene_offset_m':None,
        'input_motion_sha256':hashlib.sha256(next((a.input/'motion_player/bundles').iterdir()).joinpath('motion.npz').read_bytes()).hexdigest(),
        'source_mapping_audit_sha256':hashlib.sha256(audit_path.read_bytes()).hexdigest(),
        'object_reference_and_robot_motion_arrays_changed':False,'task_rewards_or_final_goals_used':False,
        'method':'Median robot-tip minus human-tip displacement during first 0.75 s of released source object proximity <=1 cm; one initial translation only',
        'maximum_translation_norm_m':.03,'physical_success':'NOT_VALIDATED'}
if records:
    first=min(x[0] for x in records);selected=[x for x in records if x[0]<=first+round(.75*d.fps)]
    displacement=np.array([x[3] for x in selected]);offset=np.median(displacement,axis=0)
    report.update(early_contact_samples=len(selected),first_contact_frame=first,
                  source_contact_sides=sorted({x[1] for x in selected}),
                  median_tip_error_norm_m=float(np.median(np.linalg.norm(displacement,axis=-1))),
                  translation_norm_m=float(np.linalg.norm(offset)),scene_offset_m=offset.tolist())
    if len(selected)>=20:report['status']='SOURCE_CONTACT_CALIBRATION_CANDIDATE' if np.linalg.norm(offset)<=.03 else 'OFFSET_EXCEEDS_BOUNDED_CALIBRATION_RANGE'
with a.output.open('x') as f:json.dump(report,f,indent=2)
print(json.dumps(report))
