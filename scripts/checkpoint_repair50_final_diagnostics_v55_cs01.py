"""Post-run binding audit and private checkpoint, never an acceptance or runtime gate."""
from pathlib import Path
import hashlib
import json
import tarfile
import numpy as np
from fit_sports_initial_contact import source_for
from inferred_finger_adapter import load_adapter

root=Path(__file__).resolve().parents[1]
ram=Path('/dev/shm/robobench_repair50_resume_20261020')
source,path,source_sha=source_for(607)
folder=ram/'left607_hardware_range_v52'
report=json.loads((folder/'report.json').read_text())
adapter=json.loads((folder/'finger_adapter.json').read_text())
load_adapter(folder/'finger_adapter.json',source,source_sha,607)
audit_path=root/'outputs/repair50_20261019/ntu3_source_hand_states_v1/report.json'
audit=json.loads(audit_path.read_text())
binding=next(row for row in audit['samples'] if row['id']==607)
assert binding['baseline_motion_sha256']==source_sha
state_path=audit_path.parent/'607_private_source_hand_states.npz'
with np.load(state_path,allow_pickle=False) as states:
    assert np.array_equal(states['target_times_seconds'],source['target_times_seconds'])
    assert not np.any(states['left_usable_categorical_observation'])
def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()
launch=json.loads((ram/'left607_hardware_range_v52_launch.json').read_text())
assert digest(folder/'fitter_snapshot.py')==launch['script_sha256']
gate=dict(status='PASS_POST_RUN_CATEGORICAL_SOURCE_BINDING_ONLY',
          runtime_precondition_binding_was_complete=False,
          source_motion_sha256=source_sha,category_state_sha256=digest(state_path),
          category_audit_sha256=digest(audit_path),
          original_clock_sha256=hashlib.sha256(source['target_times_seconds'].tobytes()).hexdigest(),
          left_usable_category_count=0,raw_skeleton_sha256=binding['raw_skeleton_sha256'],
          actual_executed_snapshot_sha256=launch['script_sha256'],
          frames_with_overlap=report['frames_with_overlap'],
          source_arrays_or_timestamps_modified=False,task_success='NOT_VALIDATED')
gate_path=ram/'v52_post_run_category_binding_v55.json'
gate_path.write_text(json.dumps(gate,indent=2))
names=['left_joint607_18_30_v45','left_joint607_18_30_v45.log',
       'ball606_gravity_aware_v49','ball606_gravity_aware_v49.log','ball606_gravity_aware_v49_launch.json',
       'left607_hardware_range_v52','left607_hardware_range_v52.log','left607_hardware_range_v52_launch.json',
       'v52_post_run_category_binding_v55.json','verified_duplicate_archive_cleanup_v51.json']
files=[]
for name in names:
    item=ram/name
    assert item.exists()
    if item.is_dir():
        assert (item/'report.json').exists()
        files.extend(p for p in item.rglob('*') if p.is_file())
    else:files.append(item)
members={p.relative_to(ram).as_posix():dict(bytes=p.stat().st_size,sha256=digest(p)) for p in files}
destination=root/'outputs/repair50_resume_20261020/final_diagnostics_v55_private.tar.gz'
assert not destination.exists()
with tarfile.open(destination,'w:gz') as archive:
    for p in files:archive.add(p,arcname=p.relative_to(ram).as_posix(),recursive=False)
with tarfile.open(destination,'r:gz') as archive:
    assert len(archive.getmembers())==len(members)
    for member in archive.getmembers():
        data=archive.extractfile(member).read()
        assert len(data)==members[member.name]['bytes']
        assert hashlib.sha256(data).hexdigest()==members[member.name]['sha256']
assert all(digest(p)==members[p.relative_to(ram).as_posix()]['sha256'] for p in files)
receipt=dict(status='PASS_ARCHIVE_ALL_MEMBER_READBACK',private=True,bytes=destination.stat().st_size,
             sha256=digest(destination),members=members,full_task_acceptances=0)
destination.with_name('final_diagnostics_v55_private.receipt.json').write_text(json.dumps(receipt,indent=2))
print(json.dumps({k:v for k,v in receipt.items() if k!='members'}))
