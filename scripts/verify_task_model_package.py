"""Portable hash, scope and public-distribution checks without Isaac/GPU."""
import argparse
import ast
import hashlib
import json
import subprocess
from pathlib import Path

p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
p.add_argument('--git-index',action='store_true');p.add_argument('--task-models-only',action='store_true',help='Check only this task-model package, excluding inherited synthetic release inventories');a=p.parse_args()
root=a.root.resolve();base=root/'motion_player/task_models'
manifest=json.loads((base/'release_manifest.json').read_text())
assert manifest['policy_successes_added']==0 and manifest['ntu_motion_distribution']=='LOCAL_ONLY'
for item in manifest['files']:
    file=(root/item['path']).resolve()
    assert file.is_relative_to(root) and file.is_file()
    content=file.read_bytes();assert len(content)==item['bytes'] and hashlib.sha256(content).hexdigest()==item['sha256'],item['path']
    if file.suffix=='.py':ast.parse(content.decode('utf-8'))
index=json.loads((base/'index.json').read_text());assert len(index['samples'])==62 and len(index['groups'])==12
assert len({row['number'] for row in index['samples']})==62
for row in index['samples']:
    folder=root/row['scene'];spec=json.loads((folder/'scene.json').read_text())
    assert row['number'] in spec['clip_numbers'] and spec['objects'] and not spec['policy_success_validated']
    assert row['initial_usd_sha256']==hashlib.sha256((folder/'initial.usda').read_bytes()).hexdigest()
    assert (base/'clips'/f"{row['number']:03d}"/'initial.usda').is_file()
assert not list(base.rglob('motion.npz')) and not list(base.rglob('*.usdc'))
public=root/'reports/task_models62'
summary=json.loads((public/'summary.json').read_text())
assert summary['replay_clips_pass']==62 and summary['physics_groups_pass']==12 and not summary['pending_numbers']
assert json.loads((public/'ui_verification.json').read_text())['status']=='PASS'
records=json.loads((public/'source_replay_verification.json').read_text())['samples']
assert len(records)==62 and all(r['status']=='PASS_ISAAC_RENDER' for r in records)
for row in records:
    if row['number']>=600:
        assert 'captures' not in row and not (public/'source_replay'/f"{row['number']:03d}").exists()
assert sum(json.loads((base/'clips'/f"{r['number']:03d}"/'criteria_binding.json').read_text())['status']=='OBJECT_BINDING_ONLY' for r in index['samples'])==36
assert sum(json.loads((base/'clips'/f"{r['number']:03d}"/'criteria_binding.json').read_text())['status']=='AUTHORED_OBJECT_CRITERIA' for r in index['samples'])==24
for number in [120,159]:
    binding=json.loads((base/'clips'/str(number)/'criteria_binding.json').read_text())
    assert binding['status']=='OBJECT_SCORER_AVAILABLE' and binding['thresholds_unchanged']
    fixture=json.loads((base/'groups/pour_water/source_locked'/str(number)/'fixture.json').read_text())
    assert not fixture['shared_scene_persona_comparison_eligible'] and not fixture['holding_constraints']
    assert hashlib.sha256((base/'groups/pour_water/source_locked'/str(number)/'fixture.usda').read_bytes()).hexdigest()==fixture['fixture_sha256']
if a.git_index:
    tracked={}
    for entry in subprocess.check_output(['git','ls-files','-s','-z'],cwd=root).split(b'\0'):
        if not entry:continue
        metadata,name=entry.split(b'\t',1);tracked[name.decode('utf-8')]=metadata.split()[1].decode()
    paths={r['path'] for r in manifest['files']}|{'motion_player/task_models/release_manifest.json'}
    for legacy in ([] if a.task_models_only else ['motion_player/interaction/119_friction_compact_avoid/release_manifest.json','motion_player/interaction/ready_release_manifest.json']):
        paths.add(legacy)
        paths.update(r['path'] for r in json.loads((root/legacy).read_text())['files'])
    for relative in paths:
        data=(root/relative).read_bytes();blob=hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
        assert tracked.get(relative)==blob,('Staged bytes differ or file not staged',relative)
    print('STAGED_BLOB_PASS',len(paths))
print('TASK_MODELS_PACKAGE_PASS',len(manifest['files']),'hashes; 62 entries; 12 canonical scenes; 36 binding-only criteria; 24 authored sports criteria; 2 original-motion pouring fixtures; NTU source poses excluded')
