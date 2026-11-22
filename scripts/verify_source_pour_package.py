"""Verify this two-clip resource/evidence package, independent of old catalogs."""
import argparse,ast,hashlib,json,subprocess
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]);p.add_argument('--git-index',action='store_true');a=p.parse_args();root=a.root.resolve();manifest_path=root/'motion_player/task_models/release_manifest.json';manifest=json.loads(manifest_path.read_text());assert manifest['policy_successes_added']==0 and manifest['ntu_motion_distribution']=='LOCAL_ONLY';paths={manifest_path.relative_to(root).as_posix()}
for item in manifest['files']:
 path=root/item['path'];data=path.read_bytes();assert len(data)==item['bytes'] and hashlib.sha256(data).hexdigest()==item['sha256'],item['path'];paths.add(item['path'])
 if path.suffix=='.py':ast.parse(data.decode('utf-8'))
summary=json.loads((root/'reports/source_pour_20261017/summary.json').read_text());assert {c['number'] for c in summary['cases']}=={120,159};assert summary['original_motion_and_timestamps_unchanged'] and not summary['holding_constraints'] and not summary['shared_scene_persona_comparison_eligible'];count=0
for case in summary['cases']:
 n=case['number'];folder=root/f'motion_player/task_models/groups/pour_water/source_locked/{n}';fixture=json.loads((folder/'fixture.json').read_text());assert fixture['motion_sha256']==case['motion_sha256'];assert fixture['fixture_sha256']==case['fixture_sha256']==hashlib.sha256((folder/'fixture.usda').read_bytes()).hexdigest();assert fixture['physics_dt_recommended_s']==1/480 and not fixture['shared_scene_persona_comparison_eligible'];assert len(fixture['source_timestamps_s'])==176 and np.all(np.diff(fixture['source_timestamps_s'])>0)
 config=json.loads((folder.parent.parent/f'object_success_{n}.json').read_text());rules=config['target_rules'];assert rules['receiving_cup']['cup_volume']=={'volume_min_ml':80,'volume_max_ml':250};assert rules['receiving_cup']['cup_speed']=={'max_speed_m_s':.03};assert rules['water_inventory']['spill_volume']=={'spill_max_ml':5};assert rules['pitcher']['pitcher_volume']=={};assert config['time_window_rules']=={'hold_s':.5,'max_gap_s':.1};assert config['task_rules']=={'transfer_min_ml':50,'balance_tolerance_ml':10}
 for trial in case['trials']:
  path=root/f"reports/source_pour_20261017/{n}/{trial['run_id']}/validation.json";report=json.loads(path.read_text());assert report['source_file_unchanged'] and report['motion_sha256_before']==report['motion_sha256_after']==fixture['motion_sha256'];assert report['source_animation_readback']=='PASS' and report['source_command_readback']=='PASS' and report['full_source_clip_completed'];assert report['all_link_frame_checks']==16896 and not report['unrecorded_warmup_steps'];assert report['source_after_physics_max_position_error_m']<1e-5
  result=report['object_condition_diagnostic'];control=trial['role']=='static_negative_control';assert report['no_action_control']==control
  if control:assert result['task_outcome']=='FAIL' and result['final_quantities_ml']=={'pitcher':210.,'receiving_cup':0.,'spill_volume':0.,'total_volume':210.}
  else:assert result['task_outcome']=='PASS' and all(result['checks'].values())
  assert trial['object_condition_outcome']==result['task_outcome'] and trial['final_quantities_ml']==result['final_quantities_ml'];count+=1
  trace=path.parent/'water_trace.npz'
  if trace.exists():
   with np.load(trace,allow_pickle=False) as z:
    assert set(z.files)=={'time','particle_ids','particle_positions','pitcher_position','pitcher_quaternion_wxyz','cup_position','cup_quaternion_wxyz','cup_linear_velocity'};np.testing.assert_array_equal(z['time'],fixture['source_timestamps_s']);assert z['particle_positions'].shape==(176,4200,3)
 normal=[t for t in case['trials'] if t['role'] not in ['static_negative_control','resolution_960']];assert len(normal)==case['qualified_default_runs']==case['qualified_default_passes']
 preview=root/f'docs/assets/source_pour/{n}.json';metadata=json.loads(preview.read_text());assert hashlib.sha256(preview.with_suffix('.gif').read_bytes()).hexdigest()==metadata['gif_sha256'];assert hashlib.sha256(preview.with_suffix('.mp4').read_bytes()).hexdigest()==metadata['mp4_sha256'];assert metadata['native_frame_indices'][0]==0 and metadata['native_frame_indices'][-1]==175
if a.git_index:
 staged={}
 for entry in subprocess.check_output(['git','ls-files','-s','-z'],cwd=root).split(b'\0'):
  if entry:
   meta,name=entry.split(b'\t',1);staged[name.decode()]=meta.split()[1].decode()
 for relative in paths:
  data=(root/relative).read_bytes();blob=hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest();assert staged.get(relative)==blob,('Staged bytes differ',relative)
print('SOURCE_POUR_PACKAGE_PASS',len(manifest['files']),'resource hashes;',count,'verified run/control reports; original arrays/clock intact; unchanged water thresholds; no embedded robot/NTU trajectories')
