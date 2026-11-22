"""Use Isaac Sim's Python: python run.py --mode source|held --output ABS_PATH."""
from pathlib import Path
import argparse,hashlib,json,subprocess,sys

p=argparse.ArgumentParser()
p.add_argument('--mode',choices=['source','held'],required=True)
p.add_argument('--output',type=Path,required=True)
a=p.parse_args();root=Path(__file__).resolve().parent
manifest=json.loads((root/'manifest.json').read_text())
assert manifest['schema']=='arctic_private_physical_replay_package_v1'
assert not a.output.exists() and a.output.is_absolute()
for item in manifest['files']:
    file=(root/item['path']).resolve()
    assert file.is_relative_to(root) and file.is_file()
    assert file.stat().st_size==item['bytes'] and hashlib.sha256(file.read_bytes()).hexdigest()==item['sha256']
cmd=[sys.executable,*manifest['command'],'--output',str(a.output)]
if a.mode=='held':cmd.append('--held-negative')
result=subprocess.run(cmd,cwd=root)
assert result.returncode==0,'Physical worker failed; inspect its report'
report_file=a.output/'report.json'
report=json.loads(report_file.read_text())
assert report['status']=='MEASURED_PHYSICAL_CONTACT_REPLAY','Worker exited without completing physical measurements'
assert report['control']==('HELD_INITIAL_HANDS' if a.mode=='held' else 'ORIGINAL_FRAME_MORPHOLOGY_REFERENCE')
assert report['input_motion_sha256']==manifest['source_motion_sha256']
assert report['source_finger_actuation']['source_processed_parquet_sha256']==manifest['original_processed_parquet_sha256']
assert report['source_finger_actuation']['portable_source_paths']['original_absolute_path_fallback'] is False
assert report['collision_enabled_count']>0 and report['collision_disabled_count']==0
assert all(report[k]==0 for k in ['object_runtime_pose_commands','object_runtime_velocity_commands','external_object_forces','hand_object_constraints'])
trace=a.output/'private_measured_trace.npz'
assert hashlib.sha256(trace.read_bytes()).hexdigest()==report['measured_trace_sha256']
subprocess.run([sys.executable,'scripts/arctic_object_state_scoring.py','--measurement',str(a.output/'report.json'),
    '--contracts','contracts.json','--output',str(a.output/'authored_draft_score_v2.json')],cwd=root,check=True)
print(json.dumps(dict(mode=a.mode,measurement=str(a.output/'report.json'),
    scope='Portable physical replay, not task/persona acceptance')))
