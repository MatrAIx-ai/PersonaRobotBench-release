"""Refresh byte inventories after a backward-compatible review-runtime update."""
import argparse
import hashlib
import json
from pathlib import Path

p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]);p.add_argument('--task-models-only',action='store_true',help='Refresh the task-model resource package independently of inherited synthetic catalogs');a=p.parse_args()
root=a.root.resolve()
for relative in ['motion_player/interaction/119_friction_compact_avoid/release_manifest.json',
                 'motion_player/interaction/ready_release_manifest.json']:
    path=root/relative
    if a.task_models_only or not path.exists():continue
    data=json.loads(path.read_text())
    for item in data['files']:
        file=root/item['path'];assert file.is_file(),str(file)
        content=file.read_bytes();item.update(bytes=len(content),sha256=hashlib.sha256(content).hexdigest())
    path.write_text(json.dumps(data,indent=2)+'\n')
    print('EXISTING_INVENTORY',relative,len(data['files']))
scripts=['build_missing_task_models.py','audit_task_models.py','validate_task_models_isaac.py','task_model_overlay.py',
         'review_task_model.py','local_motion_replay.py','motion_player.py','isaac_review_queue.py',
         'add_task_particle_materials.py','promote_task_particle_materials.py','bind_task_model_criteria.py',
         'task_material_metrics.py','test_task_material_metrics.py','summarize_task_models.py',
         'verify_task_model_review_ui.py','launch_task_models_cs01.py','recheck700_native_worker.py',
         'build_interaction_scenes.py','fixed_base_articulation.py','package_task_models62.py',
         'refresh_task_model_manifests.py','verify_task_model_package.py',
         'build_source_pour_fixture.py','export_source_pour_fixture.py','validate_source_locked_cases_isaac.py',
         'source_pose_sampling.py','test_source_pose_sampling.py','source_object_conditions.py','object_state_conditions.py','pour_water_scoring.py',
         'test_pour_water_scoring.py','test_source_pour_fixture.py','source_pour_geometry.py',
         'test_source_pour_geometry.py','analyze_source_pour_run.py','render_source_pour_trace.py',
         'calibrate_pour_water.py','configure_pour_water_criteria.py','audit_pour_fluid_solids.py',
         'make_source_pour_preview.py','verify_source_pour_package.py']
scripts += ['sports_object_scoring.py', 'configure_sports_object_criteria.py', 'test_sports_object_scoring.py', 'validate_sports_objects_isaac.py', 'launch_sports_validation_cs01.py', 'summarize_sports_validation.py', 'audit_sports_object_geometry.py', 'robot_motion_similarity.py', 'test_robot_motion_similarity.py', 'validate_sports_mobile_isaac.py', 'evaluate_sports_clip.py', 'rescore_sports_mobile.py', 'summarize_sports_mobile.py', 'repair_source_dishwasher.py', 'verify_source_dishwasher_mechanics.py', 'export_dishwasher_scene_only.py', 'summarize_dishwasher_repair.py', 'build_source_policy_articulation.py', 'policy_sim_env.py', 'check_policy_articulation_isaac.py', 'evaluate_policy_trace_fidelity.py', 'audit_source_policy_kinematics.py', 'physx_joint_events.py', 'policy_object_score.py', 'object_state_conditions.py', 'audit_initial_prop_overlaps.py', 'localize_policy_metadata.py']
files=[f for directory in ['motion_player/task_models','reports/task_models62','reports/source_pour_20261017','docs/assets/source_pour'] for f in (root/directory).rglob('*') if f.is_file()]
files += [root/'scripts'/s for s in scripts]
files += [root/'Review-Task-Models-Isaac.ps1',root/'docs/task_models_62.md',root/'docs/source_pour_original_motion.md']
manifest=root/'motion_player/task_models/release_manifest.json'
files += [f for folder in ['reports/sports_object_criteria','reports/sports_mobile_20261017','reports/dishwasher_repair_20261017','motion_player/interaction/154_scene_repair'] for f in (root/folder).rglob('*') if f.is_file()]
files += [root/'docs/sports_object_criteria.md', root/'docs/sports_success_and_similarity.md', root/'docs/dishwasher_repair_20261017.md']
rows=[]
for file in sorted(set(files)):
    if file==manifest:continue
    assert file.is_file(),str(file)
    content=file.read_bytes();rows.append(dict(path=file.relative_to(root).as_posix(),bytes=len(content),sha256=hashlib.sha256(content).hexdigest()))
manifest.write_text(json.dumps(dict(schema_version='task_models62_resource_release_v1',clip_count=62,shared_scenes=12,
          policy_successes_added=0,ntu_motion_distribution='LOCAL_ONLY',
          original_motion_contact_fixture_clips=[120,159],shared_initial_scene_persona_successes_added=0,
          scope='Authored resources and original-motion contact fixtures; historical scripted references remain separate',files=rows),indent=2)+'\n')
print('TASK_MODEL_INVENTORY',len(rows))
