"""Source kinematic feasibility only; source object poses never prove success."""
from pathlib import Path
import argparse, hashlib, json
import numpy as np
from scipy.spatial.transform import Rotation

p = argparse.ArgumentParser()
p.add_argument('--contracts', type=Path, required=True)
p.add_argument('--packages', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
a = p.parse_args(); contract = json.loads(a.contracts.read_text()); rows = []
for task in contract['samples']:
    package = next(a.packages.glob('shard_*/'+str(task['id'])+'/input'))
    folder = next((package/'motion_player/bundles').iterdir())
    with np.load(folder/'motion.npz', allow_pickle=False) as z:
        names = z['object_link_names'].tolist(); bottom = names.index('bottom'); top = names.index('top')
        q = z['object_quaternions_wxyz']
        rb = Rotation.from_quat(q[:, bottom][:, [1, 2, 3, 0]])
        rt = Rotation.from_quat(q[:, top][:, [1, 2, 3, 0]])
        angle = np.unwrap(-(rb.inv()*rt).as_rotvec()[:, 2])
        excursion = float(abs(angle-angle[0]).max())
        rise = float((z['object_positions_m'][:, bottom, 2]-z['object_positions_m'][0, bottom, 2]).max())
    group = contract['groups'][task['group']]; flags = []
    if group['operation'] == 'articulate_keep_control' and excursion < group['minimum_articulation_excursion_rad']:
        flags.append('SOURCE_EXCURSION_BELOW_AUTHORED_OPERATION_GOAL')
    if group['operation'] == 'lift_and_hold_without_articulation':
        if excursion > group['restore_tolerance_rad']:
            flags.append('SOURCE_HINGE_VARIATION_EXCEEDS_AUTHORED_NO_ARTICULATION_TOLERANCE')
        if rise < group['minimum_lift_m']:
            flags.append('SOURCE_ROOT_RISE_BELOW_AUTHORED_LIFT_GOAL')
    rows.append(dict(id=task['id'], sample_id=task['sample_id'], group=task['group'],
        initial_angle_rad=float(angle[0]), maximum_articulation_excursion_rad=excursion,
        maximum_source_root_rise_m=rise, semantic_review_flags=flags,
        physical_success='NOT_EVALUATED_FROM_SOURCE_OBJECT_POSES',
        input_motion_sha256=hashlib.sha256((folder/'motion.npz').read_bytes()).hexdigest()))
report = dict(scope='Source kinematic feasibility diagnostic only, not physical or persona success',
    contract_sha256=hashlib.sha256(a.contracts.read_bytes()).hexdigest(),
    source_motion_or_timestamps_changed=False, samples=rows)
with a.output.open('x') as stream: json.dump(report, stream, indent=2)
print('Source compatibility flags:', [(x['id'], x['semantic_review_flags']) for x in rows if x['semantic_review_flags']])
