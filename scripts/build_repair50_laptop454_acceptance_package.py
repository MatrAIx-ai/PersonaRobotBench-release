"""Private 454 candidate: clone sealed source package, freeze new scene driver."""
from pathlib import Path
import argparse,hashlib,json,shutil,ast
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--original',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--physics-hz',type=int,choices=[240,960],default=960);p.add_argument('--source-phase',type=Path);a=p.parse_args();assert not a.output.exists()
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();old=json.loads((a.original/'manifest.json').read_text());assert old['number']==454
for item in old['files']:
 f=a.original/item['path'];assert f.stat().st_size==item['bytes'] and sha(f)==item['sha256']
shutil.copytree(a.original,a.output);(a.output/'manifest.json').unlink()
for name in ['measure_repair50_laptop454_acceptance_isaac.py','arctic_source_hand_pair_filters.py','arctic_source_hand_collider_filters.py','arctic_passive_return_hinge.py','audit_repair50_measured_hand_joint_constraints.py','audit_repair50_laptop454_single_task.py','audit_repair50_laptop454_single_task_v2.py']:
 src=a.root/'scripts'/name;ast.parse(src.read_text());shutil.copy2(src,a.output/'scripts'/name)
for side in ('left','right'):
 rel=f'work/v2d_runtime_8c778f9/robotic_grounding/source/robotic_grounding/robotic_grounding/assets/xmls/sharpawave/{side}_sharpawave.xml';target=a.output/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(a.root/rel,target)
runner=(a.output/'run.py').read_text();runner=runner.replace("choices=['source','held']","choices=['source','held','ablation']").replace("if a.mode=='held':cmd.append('--held-negative')","if a.mode=='held':cmd.append('--held-negative')\nif a.mode=='ablation':cmd.append('--counterfactual-no-hand-object-contact')")
needle="assert report['control']==('HELD_INITIAL_HANDS' if a.mode=='held' else 'ORIGINAL_FRAME_MORPHOLOGY_REFERENCE')";assert runner.count(needle)==1
runner=runner.replace(needle,"assert report['control']=={'held':'HELD_INITIAL_HANDS','source':'ORIGINAL_FRAME_MORPHOLOGY_REFERENCE','ablation':'SOURCE_MOTION_HAND_OBJECT_CONTACT_ABLATION_NEGATIVE_ONLY'}[a.mode]")
ast.parse(runner);(a.output/'run.py').write_text(runner)
command=old['command'].copy();assert command[0]=='scripts/measure_repair50_arctic_contact_v4_isaac.py';command[0]='scripts/measure_repair50_laptop454_acceptance_isaac.py';command+=['--source-hand-collider-filters','--passive-return-hinge','--physics-hz',str(a.physics_hz),'--solver-position-iterations','64','--solver-velocity-iterations','4']
if a.source_phase:shutil.copy2(a.source_phase,a.output/'scene/source_phase.json')
manifest={k:v for k,v in old.items() if k!='files'};manifest.update(command=command,parent_sealed_package_manifest_sha256=sha(a.original/'manifest.json'),physical_variant=f'Explicit authored passive return-hinge laptop, exact source contact exclusions,{a.physics_hz}Hz64/4 numerical profile; source arrays unchanged',source_persona_success=False,full_task_acceptance=False,replay_verification='PENDING_NEW_PACKAGE_PHYSICS_RERUN',files=[dict(path=f.relative_to(a.output).as_posix(),bytes=f.stat().st_size,sha256=sha(f)) for f in sorted(a.output.rglob('*')) if f.is_file()])
(a.output/'manifest.json').write_text(json.dumps(manifest,indent=2));assert sha(a.original/'source_inputs/processed.parquet')==sha(a.output/'source_inputs/processed.parquet');assert sha(a.original/'input/package_report.json')==sha(a.output/'input/package_report.json');print(json.dumps(dict(status='BUILT_PRIVATE_CANDIDATE_NOT_ACCEPTED',files=len(manifest['files']),manifest_sha256=sha(a.output/'manifest.json'))))
