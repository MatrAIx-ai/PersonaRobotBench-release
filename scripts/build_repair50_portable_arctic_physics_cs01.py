"""Package an unchanged native source and a frozen authored physical variant.

Contains restricted source data: private storage only. Packaging is not success.
"""
from pathlib import Path
import argparse,hashlib,json,shutil,ast

p=argparse.ArgumentParser()
p.add_argument('--root',type=Path,required=True)
p.add_argument('--number',type=int,required=True)
p.add_argument('--support',type=Path,required=True)
p.add_argument('--secondary-support',type=Path)
p.add_argument('--output',type=Path,required=True)
a=p.parse_args();assert 454<=a.number<=500 and not a.output.exists()
root=a.root.resolve();out=a.output.resolve();out.mkdir(parents=True)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
base=root/'outputs/repair50_20261019'
package,=(base/'native_replay47_v1').glob(f'shard_*/{a.number}/input')
entry=json.loads((package/'package_report.json').read_text())
audit_file=Path(entry['source_audit']);audit=json.loads(audit_file.read_text())
processed,=audit['processed_files'];processed_file=Path(processed['path'])
assert sha(processed_file)==processed['sha256']
bundle,=(package/'motion_player/bundles').iterdir()
metadata=json.loads((bundle/'sample.json').read_text())
assert sha(audit_file)==metadata['mapping_audit_sha256']
obj=metadata['sample_id'].split('/')[1].split('_')[0]
before={str(f):sha(f) for f in [audit_file,processed_file,*[f for f in package.rglob('*') if f.is_file()]]}
assert all(not f.is_symlink() for f in package.rglob('*'))
shutil.copytree(package,out/'input')
def copy(source,relative):
    target=out/relative;target.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(source,target);assert sha(source)==sha(target)
    return target
mapping={}
for original,relative in [(audit_file,'source_inputs/mapping_audit.json'),(processed_file,'source_inputs/processed.parquet')]:
    target=copy(original,relative)
    mapping[str(original)]=dict(relative_path=relative,sha256=sha(target))
(out/'source_inputs/relocation.json').write_text(json.dumps(dict(schema='arctic_private_source_relocation_v1',files=mapping),indent=2))
for relative in [f'data/private/arctic47_authorized_20261019/object_articulations/{obj}.urdf',
 'outputs/repair50_20261019/arctic47_objects/library_report.json']:
    copy(root/relative,relative)
for side in ('left','right'):
    relative=f'work/v2d_runtime_8c778f9/robotic_grounding/source/robotic_grounding/robotic_grounding/assets/urdfs/sharpawave/{side}_sharpa_wave.urdf'
    copy(root/relative,relative)
for name in ['measure_repair50_arctic_contact_v4_isaac.py','source_pose_sampling.py','measured_contact_slip.py',
             'arctic_object_state_scoring.py','arctic_portable_source_paths.py']:
    copy(root/'scripts'/name,'scripts/'+name)
copy(base/'arctic47_task_contracts_v2.json','contracts.json')
copy(a.support,'scene/support.json')
config=json.loads(a.support.read_text())
assert config['source_geometry_sha256']==sha(bundle/'motion.npz') and config['status']=='CLEAR_ALL_FRAME_SUPPORT_CANDIDATE'
command=['scripts/measure_repair50_arctic_contact_v4_isaac.py','--input','input','--support-table','scene/support.json',
 '--physical-source-fingers','--articulated-source-fingers','--source-finger-velocity-feedforward','--author-object-dynamics','--continuous-contact-measurement']
if a.secondary_support:
    copy(a.secondary_support,'scene/secondary_support.json')
    secondary=json.loads(a.secondary_support.read_text())
    assert secondary['source_geometry_sha256']==config['source_geometry_sha256'] and secondary['status']=='CLEAR_ALL_FRAME_SUPPORT_CANDIDATE'
    command+=['--secondary-support-table','scene/secondary_support.json']
helper=root/'scripts/arctic_source_finger_drives.py'
copy(helper,'source_inputs/original_arctic_source_finger_drives.py')
text=helper.read_text()
replacements=[
 ("    audit=json.loads(Path(package['source_audit']).read_text())", "    from arctic_portable_source_paths import resolve_source_path,source_path_provenance\n    audit_file=resolve_source_path(package['source_audit'])\n    audit=json.loads(audit_file.read_text())"),
 ("hashlib.sha256(Path(package['source_audit']).read_bytes()).hexdigest()", "hashlib.sha256(audit_file.read_bytes()).hexdigest()"),
 ("file=Path(entry['path'])", "file=resolve_source_path(entry['path'])"),
 ("'helper_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()", "'portable_source_paths':source_path_provenance(),\n        'helper_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()")]
for old,new in replacements:
    assert text.count(old)==1,old
    text=text.replace(old,new)
ast.parse(text)
(out/'scripts/arctic_source_finger_drives.py').write_text(text)
copy(root/'scripts/run_portable_arctic_physics.py','run.py')
manifest=dict(schema='arctic_private_physical_replay_package_v1',number=a.number,sample_id=metadata['sample_id'],
    evidence_link=f'https://personarobotbench.zhanghaichao.xyz/proxy/8765/status700.html#clip-{a.number}',
    private_restricted_source_data=True,robot_representation='Native Sharpa two hands and object',
    command=command,source_motion_sha256=sha(bundle/'motion.npz'),original_mapping_audit_sha256=sha(audit_file),
    original_processed_parquet_sha256=sha(processed_file),
    helper_derivation=dict(original_sha256=sha(helper),adapted_sha256=sha(out/'scripts/arctic_source_finger_drives.py'),
        changes='Only resolve two original audit/Parquet paths into verified package files; add path-resolution provenance',
        original_bytes_preserved_in_package=True),
    physical_variant='Free object, author inertials, unchanged source fingers, source-driven wrists, source-audited stationary supports',
    full_task_acceptance=False,source_arrays_or_timestamps_modified=False,
    files=[dict(path=f.relative_to(out).as_posix(),bytes=f.stat().st_size,sha256=sha(f)) for f in sorted(out.rglob('*')) if f.is_file()])
assert all(sha(Path(f))==digest for f,digest in before.items())
(out/'manifest.json').write_text(json.dumps(manifest,indent=2))
print(json.dumps(dict(number=a.number,status='PRIVATE_PACKAGE_BUILT_RELOCATION_PHYSICS_NOT_YET_VERIFIED',files=len(manifest['files']),bytes=sum(x['bytes'] for x in manifest['files']))))
