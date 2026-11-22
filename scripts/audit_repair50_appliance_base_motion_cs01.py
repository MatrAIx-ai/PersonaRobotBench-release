"""Read-only source appliance mobility evidence; never infer a fixed-source fixture."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
from scipy.spatial.transform import Rotation

p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
root=Path(__file__).resolve().parents[1];base=root/'outputs/repair50_20261019'
contracts=json.loads((base/'arctic47_task_contracts_v2.json').read_text())
rows=[]
for task in contracts['samples']:
    if task['group']!='capsulemachine_use':continue
    n=task['id'];folder=next((base/'native_replay47_v1').glob(f'shard_*/{n}/input/motion_player/bundles/*'))
    file=folder/'motion.npz';before=hashlib.sha256(file.read_bytes()).hexdigest()
    with np.load(file,allow_pickle=False) as z:
        i=list(z['object_link_names']).index('bottom');positions=z['object_positions_m'][:,i]
        q=z['object_quaternions_wxyz'][:,i];times=z['target_times_seconds']
        displacement=np.linalg.norm(positions-positions[0],axis=1)
        angles=(Rotation.from_quat(q[0,[1,2,3,0]]).inv()*Rotation.from_quat(q[:,[1,2,3,0]])).magnitude()
        rows.append(dict(id=n,evidence_link=task['evidence_link'],source_motion_sha256=before,
            source_clock_sha256=hashlib.sha256(times.tobytes()).hexdigest(),native_frames=len(times),
            maximum_observed_base_translation_m=float(displacement.max()),
            maximum_observed_base_rotation_rad=float(angles.max()),
            source_fixed_mount_visual_verification='NOT_PERFORMED',
            fixed_scene_variant_source_behavior_equivalence='NOT_ESTABLISHED'))
    assert hashlib.sha256(file.read_bytes()).hexdigest()==before
assert len(rows)==12
a.output.write_text(json.dumps(dict(status='READ_ONLY_SOURCE_APPLIANCE_BASE_MOBILITY_AUDIT',
    source_arrays_or_timestamps_modified=False,task_success_claim=False,
    interpretation='A fixed authored appliance can isolate lid contact, but does not reproduce observed free-base source motion; never promote its metric pass to source-scene or source-persona acceptance',
    samples=rows),indent=2))
print('AUDITED',len(rows),'source appliance captures')
