"""Necessary source-angle compatibility for authored contracts; not physics.

Reads every unchanged source object frame. A source-only/kinematic replay
cannot supply contact, support or physical positive-control evidence.
"""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--contracts',type=Path,required=True);p.add_argument('--source-audit',type=Path,required=True);a=p.parse_args()
root=Path(__file__).resolve().parents[1];sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
contracts_path=a.contracts
audit_path=a.source_audit
contracts=json.loads(contracts_path.read_text());audit=json.loads(audit_path.read_text());sources={x['id']:x for x in audit['samples']}
licensed=root/'data/private/arctic47_authorized_20261019/human_motion_data/raw_seqs'
loader=root/'work/v2d_runtime_8c778f9/reconstruction/modules/v2d_task_library_loader/lib/arctic_loader.py'
deps={str(f):sha(f) for f in (contracts_path,audit_path,Path(__file__),loader)};rows=[]
for row in contracts['samples']:
    n=row['id'];s=sources[n];assert row['sample_id']==s['sample_id'] and row['user_id']==s['user_id']==row['sample_id'].split('/')[0]
    file=licensed/(row['sample_id']+'.object.npy');expected=next(x['sha256'] for x in s['source_files'] if x['path'].endswith('.object.npy'))
    assert sha(file)==expected;deps[str(file)]=expected
    obj=np.load(file,allow_pickle=False);assert obj.shape==(s['frames'],7) and np.isfinite(obj).all()
    # Pinned native loader: articulation col0 in radians; axis-angle1:4;
    # root translation4:7 in millimetres. This audit uses articulation only.
    angle=obj[:,0];initial=float(angle[0]);excursion=float(np.max(abs(angle-initial)));span=float(np.ptp(angle))
    c=contracts['groups'][row['group']];checks={};limits=[]
    if c['operation'] in ('articulate_keep_control','articulate_and_restore'):
        threshold=c['minimum_articulation_excursion_rad']
        checks['source_initial_relative_excursion_can_reach_authored_goal']=bool(excursion>=threshold)
        checks['source_total_range_can_cover_one_controlled_episode_goal']=bool(span>=threshold)
        if c['operation']=='articulate_and_restore':
            checks['source_terminal_angle_within_restore_tolerance']=bool(abs(float(angle[-1])-initial)<=c['restore_tolerance_rad'])
        limits=['Source angular range is only a necessary compatibility check; no source force/contact observations prove control or physical success.']
    elif c['operation']=='lift_and_hold_without_articulation':
        checks['source_articulation_stays_within_authored_grab_tolerance']=bool(excursion<=c['restore_tolerance_rad'])
        limits=['Source angle tolerance only; unsupported5cm lift/hold, collisions and end support require actual physical telemetry.']
    else:raise ValueError('Unsupported authored operation: '+c['operation'])
    rows.append(dict(id=n,evidence_link=row['evidence_link'],group=row['group'],source_identity_binding=True,
        source_object_sha256=expected,frames=s['frames'],source_frame_order_and_values_unchanged=True,
        source_angle_range_rad=span,source_initial_relative_maximum_excursion_rad=excursion,
        necessary_angle_checks=checks,necessary_angle_checks_pass=all(checks.values()),
        physical_task_status='NOT_EVALUABLE_FROM_SOURCE_PARAMETERS',source_persona_success=False,limitations=limits))
assert {r['id'] for r in rows}==set(range(454,501))
assert all(sha(Path(f))==h for f,h in deps.items())
out=dict(schema='arctic47-authored-contract-source-compatibility-v1',status='COMPLETED_NECESSARY_ANGLE_CHECKS_NOT_TASK_ACCEPTANCE',dependencies=deps,
    clips=47,necessary_angle_checks_passed=sum(x['necessary_angle_checks_pass'] for x in rows),
    necessary_angle_checks_failed_ids=[x['id'] for x in rows if not x['necessary_angle_checks_pass']],
    source_modified=False,thresholds_or_contracts_changed=False,physical_successes_claimed=0,full_task_acceptances=0,
    parameter_convention='Pinned native arctic_loader.py object col0 radians; original complete frame order; no object tracking or contact inferred.',samples=rows)
a.output.mkdir(parents=True,exist_ok=False);(a.output/'report.json').write_text(json.dumps(out,indent=2));(a.output/'auditor_snapshot.py').write_bytes(Path(__file__).read_bytes())
print(json.dumps({k:v for k,v in out.items() if k not in ('dependencies','samples')}),flush=True)
