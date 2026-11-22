"""Read-only contact-conditioned morphology diagnostic, not physical acceptance.

Compare archived MANO fingertips with saved upstream robot fingertip sites. A
constant scene translation can correct a common offset, but cannot correct
time-varying or opposing-finger mapping residuals. No reference is written.
"""
from pathlib import Path
import argparse, hashlib, json
import numpy as np
import pyarrow.parquet as pq

root=Path(__file__).resolve().parents[1]
base=root/'outputs/repair50_20261019'
parser=argparse.ArgumentParser()
parser.add_argument('--output',type=Path,default=base/'source_contact_mapping47_v1')
args=parser.parse_args()
out=args.output
out.mkdir(exist_ok=False)
(out/'audit_snapshot.py').write_bytes(Path(__file__).read_bytes())
rows=[]
for shard in sorted((base/'native_ik47_v1').glob('shard_*')):
    if not shard.is_dir():continue
    manifest=json.loads((shard/'report.json').read_text())
    for sample in manifest['samples']:
        number=sample['id'];audit=json.loads(Path(sample['audit']).read_text())
        files=audit['processed_files'];assert len(files)==1
        path=Path(files[0]['path']);before=hashlib.sha256(path.read_bytes()).hexdigest()
        assert before==files[0]['sha256']
        columns=['fps']
        for side in ['left','right']:
            columns += [f'mano_{side}_joints',f'mano_{side}_tips_distance',
                        f'robot_{side}_frames',f'{side}_robot_frame_names']
        data=pq.ParquetFile(path).read(columns=columns).to_pylist()[0]
        contacts=[]
        for side in ['left','right']:
            human=np.asarray(data[f'mano_{side}_joints'])
            robot=np.asarray(data[f'robot_{side}_frames'])
            distance=np.asarray(data[f'mano_{side}_tips_distance'])
            frames=data[f'{side}_robot_frame_names']
            for j,finger in enumerate(['thumb','index','middle','ring','pinky']):
                delta=robot[:,frames.index(f'{side}_{finger}_tip_site'),:3]-human[:,4*(j+1)]
                for k in np.flatnonzero(distance[:,j]<=.01):
                    contacts.append((int(k),side,finger,delta[k]))
        row=dict(id=number,evidence_link=sample['evidence_link'],
                 source_mapping_audit=sample['audit'],processed_sha256=before,
                 source_contact_samples=len(contacts),physical_success='NOT_VALIDATED')
        if contacts:
            first=min(x[0] for x in contacts)
            early=np.array([x[3] for x in contacts if x[0]<=first+round(.75*data['fps'])])
            offset=np.median(early,axis=0)
            delta=np.array([x[3] for x in contacts]);error=np.linalg.norm(delta,axis=1)
            residual=np.linalg.norm(delta-offset,axis=1)
            row.update(early_offset_m=offset.tolist(),early_offset_norm_m=float(np.linalg.norm(offset)),
                original_contact_tip_error_median_m=float(np.median(error)),
                original_contact_tip_error_p95_m=float(np.percentile(error,95)),
                constant_offset_residual_median_m=float(np.median(residual)),
                constant_offset_residual_p95_m=float(np.percentile(residual,95)),
                meaning='Source-proximity-conditioned site displacement, not measured collision, slip, or success')
        assert hashlib.sha256(path.read_bytes()).hexdigest()==before
        rows.append(row)
        (out/'progress.json').write_text(json.dumps(dict(completed=len(rows),last=row),indent=2))
        print(number,'contact samples',len(contacts),flush=True)
assert {r['id'] for r in rows}==set(range(454,501))
report=dict(status='READ_ONLY_SOURCE_CONTACT_MAPPING_DIAGNOSTIC',source_arrays_or_timestamps_changed=False,
    contact_proximity_selection_m=.01,offset_fit_early_window_s=.75,
    task_goal_or_simulation_outcomes_used=False,task_success_claim=False,samples=sorted(rows,key=lambda x:x['id']))
(out/'report.json').write_text(json.dumps(report,indent=2))
