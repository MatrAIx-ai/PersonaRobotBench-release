"""Necessary source-kinematic compatibility, never a physical positive control."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
from scipy.spatial.transform import Rotation

p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
root=Path(__file__).resolve().parents[1];base=root/'outputs/repair50_20261019'
contracts=base/'arctic47_task_contracts_v2.json';config=json.loads(contracts.read_text());rows=[]
for sample in config['samples']:
    n=sample['id'];c=config['groups'][sample['group']]
    folder=next((base/'native_replay47_v1').glob(f'shard_*/{n}/input/motion_player/bundles/*'))
    file=folder/'motion.npz';digest=hashlib.sha256(file.read_bytes()).hexdigest()
    with np.load(file,allow_pickle=False) as z:
        names=z['object_link_names'].tolist();b,top=names.index('bottom'),names.index('top');t=z['target_times_seconds']
        q=z['object_quaternions_wxyz'];r=Rotation.from_quat(q[:,b][:,[1,2,3,0]]).inv()*Rotation.from_quat(q[:,top][:,[1,2,3,0]])
        angle=np.unwrap(-r.as_rotvec()[:,2]);deviation=abs(angle-angle[0])
        lift=z['object_positions_m'][:,b,2]-z['object_positions_m'][0,b,2]
        tests={};metrics=dict(maximum_source_articulation_deviation_rad=float(deviation.max()),maximum_source_root_lift_m=float(lift.max()))
        if c['operation'] in ['articulate_keep_control','articulate_and_restore']:
            tests['requested_source_articulation_range_present']=bool(deviation.max()>=c['minimum_articulation_excursion_rad'])
        elif c['operation']=='lift_and_hold_without_articulation':
            tests['requested_source_no_articulation_range_present']=bool(deviation.max()<=c['restore_tolerance_rad'])
            active=lift>=c['minimum_lift_m'];edges=np.diff(np.r_[False,active,False].astype(int))
            holds=[float(t[e-1]-t[s]) for s,e in zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1))]
            metrics['longest_source_root_lift_interval_s']=max(holds,default=0.)
            tests['requested_source_lift_interval_present']=max(holds,default=0.)>=c['minimum_lift_hold_s']
        else:raise ValueError(c['operation'])
        rows.append(dict(id=n,evidence_link=sample['evidence_link'],sample_id=sample['sample_id'],group=sample['group'],
            source_archive_sha256=digest,source_clock_sha256=hashlib.sha256(t.tobytes()).hexdigest(),
            necessary_range_checks=tests,metrics=metrics,
            authored_goal_requires_semantic_review=not all(tests.values()),physical_success='NOT_EVALUATED'))
    assert hashlib.sha256(file.read_bytes()).hexdigest()==digest
a.output.write_text(json.dumps(dict(status='COMPLETED_SOURCE_KINEMATIC_GOAL_RANGE_AUDIT',samples=rows,
    contract_sha256=hashlib.sha256(contracts.read_bytes()).hexdigest(),source_arrays_or_timestamps_modified=False,
    incompatible_source_reference_ids=[r['id'] for r in rows if r['authored_goal_requires_semantic_review']],
    caveat='Only necessary ranges in archived source object poses. No measured force, support, controlled operation, robot execution, or source-persona success is inferred. Thresholds are unchanged; incompatible references require semantic review, not automatic relaxation.'),indent=2))
print('SOURCE_RANGE_REVIEW_IDS',[r['id'] for r in rows if r['authored_goal_requires_semantic_review']])
