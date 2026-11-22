"""Package verified authored resources; NTU body evidence remains private."""
import hashlib
import json
import shutil
import tarfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
out=ROOT/'outputs/task_models62'
summary=json.loads((out/'summary.json').read_text())
assert summary['cpu_status']=='PASS' and summary['physics_groups_pass']==12 and summary['replay_clips_pass']==62
assert not summary['pending_numbers'] and summary['policy_task_success_count']==0
ui=json.loads((out/'ui_verification.json').read_text());assert ui['status']=='PASS'
physics=json.loads((out/'isaac_validation.json').read_text());assert physics['status']=='PASS'
index=json.loads((ROOT/'motion_player/task_models/index.json').read_text())
for row in physics['groups']:
    path=ROOT/'motion_player/task_models/groups'/row['task_group']/'initial.usda'
    assert row['status']=='PASS' and hashlib.sha256(path.read_bytes()).hexdigest()==row['scene_sha256']
stage=ROOT/'outputs/task_models62_public_release';stage.mkdir(exist_ok=True)
shutil.copytree(ROOT/'motion_player/task_models',stage/'motion_player/task_models',dirs_exist_ok=True)
assert not list((stage/'motion_player/task_models').rglob('motion.npz'))
scripts=['build_missing_task_models.py','audit_task_models.py','validate_task_models_isaac.py','task_model_overlay.py',
         'review_task_model.py','local_motion_replay.py','motion_player.py','isaac_review_queue.py',
         'add_task_particle_materials.py','promote_task_particle_materials.py','bind_task_model_criteria.py',
         'task_material_metrics.py','test_task_material_metrics.py','summarize_task_models.py',
         'verify_task_model_review_ui.py','launch_task_models_cs01.py','recheck700_native_worker.py',
         'build_interaction_scenes.py','fixed_base_articulation.py','package_task_models62.py']
for name in scripts:
    target=stage/'scripts'/name;target.parent.mkdir(parents=True,exist_ok=True)
    target.write_bytes((ROOT/'scripts'/name).read_bytes().replace(b'\r\n',b'\n'))
public=stage/'reports/task_models62';public.mkdir(parents=True,exist_ok=True)
for name in ['summary.json','cpu_audit.json','isaac_validation.json','material_validation.json','ui_verification.json','models_contact_sheet.jpg']:
    shutil.copyfile(out/name,public/name)
for group in index['groups']:
    folder=public/group['task_group'];folder.mkdir(exist_ok=True)
    for name in ['initial.png','settled.png','particle_evidence.npz']:
        source=out/group['task_group']/name
        if source.exists():shutil.copyfile(source,folder/name)
records=[]
for item in index['samples']:
    number=item['number'];folder=out/'source_replay'/f'{number:03d}'
    row=json.loads((folder/'verification.json').read_text())
    assert row['status']=='PASS_ISAAC_RENDER'
    if number>=600:
        row.pop('captures',None)
        row['source_visual_evidence_distribution']='WITHHELD_LOCAL_ONLY_NTU'
    else:
        target=public/'source_replay'/f'{number:03d}';target.mkdir(parents=True,exist_ok=True)
        for capture in row['captures']:shutil.copyfile(folder/capture['path'],target/capture['path'])
        row['source_visual_evidence_distribution']='PUBLIC_EXISTING_ACTIONSENSE_TERMS'
    records.append(row)
(public/'source_replay_verification.json').write_text(json.dumps(dict(status='PASS',clip_count=62,
          scope='All source timestamps and three pose/RGB readbacks per clip; source-body replay does not establish task success',
          ntu_source_visuals='Local only; public report omits NTU body captures and trajectories',samples=records),indent=2)+'\n')
archive=ROOT/'outputs/task_models62_release.tar.gz'
with tarfile.open(archive,'w:gz',compresslevel=5) as tar:
    for file in sorted(stage.rglob('*')):
        if file.is_file():tar.add(file,arcname=file.relative_to(stage).as_posix())
private=ROOT/'outputs/task_models62_private_replay_evidence.tar.gz'
with tarfile.open(private,'w:gz',compresslevel=5) as tar:
    for file in sorted((out/'source_replay').rglob('*')):
        if file.is_file() and (file.suffix=='.png' or file.name=='verification.json'):
            tar.add(file,arcname=file.relative_to(ROOT).as_posix())
print(json.dumps(dict(public_archive=str(archive),bytes=archive.stat().st_size,
                      sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),private_archive=str(private),
                      private_bytes=private.stat().st_size,private_sha256=hashlib.sha256(private.read_bytes()).hexdigest())),flush=True)
