"""Read-only source body-parameter availability; not SMPL-X FK or G1 validation."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np

p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
root=Path(__file__).resolve().parents[1];private=root/'data/private/arctic47_authorized_20261019'
plan=json.loads((private/'acquisition_plan.json').read_text());rows=[]
for row in plan['samples']:
    file=private/'human_motion_data/raw_seqs'/(row['sample_id']+'.smplx.npy')
    digest=hashlib.sha256(file.read_bytes()).hexdigest();source=np.load(file,allow_pickle=True).item()
    package=next((root/'outputs/repair50_20261019/native_replay47_v1').glob(f"shard_*/{row['id']}/input/motion_player/bundles/*"))
    with np.load(package/'motion.npz',allow_pickle=False) as z:clock=z['target_times_seconds'].copy()
    shapes={}
    for key,width in [('transl',3),('global_orient',3),('body_pose',63),('left_hand_pose',45),('right_hand_pose',45)]:
        value=np.asarray(source[key]);assert value.shape==(len(clock),width) and np.isfinite(value).all(),(row['id'],key)
        shapes[key]=list(value.shape)
    assert hashlib.sha256(file.read_bytes()).hexdigest()==digest
    rows.append(dict(id=row['id'],sample_id=row['sample_id'],evidence_link=row['evidence_link'],
        raw_body_parameter_sha256=digest,source_shapes=shapes,source_frames=len(clock),
        archived_nominal_clock_sha256=hashlib.sha256(clock.tobytes()).hexdigest(),
        source_timing='Original ordered source frames and archived nominal clock; no measured capture timestamps supplied',
        human_mesh_or_FK_validated=False,G1_body_retarget_or_replay_validated=False))
assert {r['id'] for r in rows}==set(range(454,501))
a.output.write_text(json.dumps(dict(status='PASS_47_RAW_BODY_PARAMETER_SCHEMAS_AND_FRAME_BINDINGS',
    source_arrays_or_timestamps_modified=False,samples=rows,
    next_step='Source full-body pose arrays are available. Investigate an explicit source-driven G1 morphology adapter without inventing robot reference data; exact human SMPL-X FK/mesh validation still needs the licensed model.',
    interpretation='Availability only. No missing source robot trajectory is synthesized or replaced, and no full-body or persona success is claimed.'),indent=2))
print('Verified',len(rows),'source full-body parameter sequences; no G1 or human FK pass claimed')
