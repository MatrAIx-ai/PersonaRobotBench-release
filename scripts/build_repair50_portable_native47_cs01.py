"""Build private physical baseline packages; no task or replay PASS inferred."""
from pathlib import Path
import argparse,json,subprocess,sys,hashlib,shutil

p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
p.add_argument('--secondary-support-survey',type=Path)
p.add_argument('--output',type=Path,required=True);a=p.parse_args()
assert not a.output.exists();a.output.mkdir(parents=True)
root=a.root.resolve();base=root/'outputs/repair50_20261019';rows=[]
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for number in range(454,501):
    assert shutil.disk_usage(a.output).free>3*1024**3,'Preserve RAM/disk headroom'
    support=next(p for folder in ['arctic5_small_support_refinement_v1','arctic16_support_refinement_v1','arctic47_support_survey_v1']
        if (p:=base/folder/f'{number}.json').is_file() and json.loads(p.read_text()).get('status')=='CLEAR_ALL_FRAME_SUPPORT_CANDIDATE')
    output=a.output/str(number)
    cmd=[sys.executable,str(root/'scripts/build_repair50_portable_arctic_physics_cs01.py'),
        '--root',str(root),'--number',str(number),'--support',str(support),'--output',str(output)]
    secondary=None
    if a.secondary_support_survey:
        candidate=a.secondary_support_survey/f'{number}.json'
        if candidate.is_file():
            data=json.loads(candidate.read_text())
            if data.get('status')=='CLEAR_ALL_FRAME_SUPPORT_CANDIDATE' and data.get('additional_workbench_audit'):
                secondary=candidate;cmd+=['--secondary-support',str(candidate)]
    result=subprocess.run(cmd,capture_output=True,text=True)
    assert result.returncode==0,result.stderr
    manifest_file=output/'manifest.json';manifest=json.loads(manifest_file.read_text())
    for item in manifest['files']:
        file=(output/item['path']).resolve()
        assert file.is_relative_to(output.resolve()) and sha(file)==item['sha256']
    rows.append(dict(id=number,sample_id=manifest['sample_id'],evidence_link=manifest['evidence_link'],
        manifest_sha256=sha(manifest_file),package_relative_path=str(number),files=len(manifest['files']),
        bytes=sum(x['bytes'] for x in manifest['files']),
        support_sha256=sha(support),secondary_support_sha256=sha(secondary) if secondary else None,
        physical_variant='Free object; source-audited supports; pinned author inertials; original native finger and wrist references',
        representation='Native Sharpa two hands and object',
        replay_verification='PENDING_FULL_PHYSICAL_RELOCATION_REPLAY',physical_task_success='NOT_VALIDATED',
        persona_success='NOT_VALIDATED',astra_acceptance=False))
    (a.output/'index.json').write_text(json.dumps(dict(schema='private_native47_physical_packages_v1',
        status='PACKAGES_BUILT_VERIFICATION_PENDING',samples=rows,private_only=True,
        no_original_motion_or_timestamps_modified=True,full_task_acceptances=0),indent=2))
    print('PRIVATE_PHYSICAL_PACKAGE',number,len(rows),flush=True)
assert len(rows)==47
print(json.dumps(dict(packages=47,bytes=sum(r['bytes'] for r in rows),task_acceptances=0)))
