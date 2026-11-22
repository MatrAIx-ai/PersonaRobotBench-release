"""One-off dependency pipeline for a source-preserving grasp experiment."""
from pathlib import Path
import argparse, json, os, subprocess, time

parser=argparse.ArgumentParser()
parser.add_argument('--wrist-run',default='wrist_semantic_three607_v1')
parser.add_argument('--experiment-name',default='semantic_tripod607_pipeline_v1')
args=parser.parse_args()
assert '/' not in args.wrist_run and '/' not in args.experiment_name

root=Path(__file__).resolve().parents[1];base=root/'outputs/repair50_20261019'
ram=Path('/dev/shm/robobench_repair50_20261019');cpu='/home/myid/zl00705/envs/robobench-usd-audit/bin/python'
output=base/args.experiment_name;output.mkdir(exist_ok=False)
(output/'pipeline_snapshot.py').write_bytes(Path(__file__).read_bytes())
receipt=json.loads((ram/(args.wrist_run+'_launch.json')).read_text());deadline=time.monotonic()+1800
fit=base/args.wrist_run/'report.json'
while not fit.exists():
    process=Path('/proc')/str(receipt['pid'])/'cmdline'
    if not process.exists():raise RuntimeError('Wrist inference terminated without a report; do not launch physics')
    assert args.wrist_run.encode() in process.read_bytes()
    if time.monotonic()>deadline:raise TimeoutError('Wrist inference still live; inspect same PID, never silently restart')
    time.sleep(2)
result=json.loads(fit.read_text());assert result['status']=='CLEAR_NATIVE_FRAME_HAND_BODY_GEOMETRY_CANDIDATE'
assert not result['source_arrays_modified'] and result['untouched_nonwrist_joints']==23
wrist=base/args.wrist_run/'wrist_adapter.json';fingers=base/'ball607_three_contact_fit_v1'
preload=output/'physical_SI_preload3mm.json'
subprocess.run([cpu,str(root/'scripts/derive_repair50_ball_preload_cs01.py'),'--folder',str(fingers),'--output',str(preload),
    '--hand','right','--si-gains','--closure-gap-m','.003'],check=True)
adapter=json.loads(preload.read_text());adapter.update(finger_drive_stiffness=20.,finger_drive_damping=.15,
    servo_gain_provenance='Independent inferred finger layer, same 0.3 Nm cap; source body and native timestamps unchanged')
controller=output/'physical_SI_preload3mm_k20.json'
with controller.open('x') as stream:json.dump(adapter,stream,indent=2)
scene=output/'scene/607'
subprocess.run([cpu,str(root/'scripts/rebase_repair50_ball_scene_cs01.py'),'--number','607',
    '--scene',str(fingers/'private_adapted_initial.usdc'),'--fit',str(fingers/'scene/607'),
    '--wrist-adapter',str(wrist),'--finger-adapter',str(controller),'--output',str(scene)],check=True)
assert json.loads((scene/'clearance_report.json').read_text())['status']=='CLEAR_INITIAL_BALL_GEOMETRY_CANDIDATE'
workers=[]
for held,gpu in [(False,3),(True,4)]:
    name=args.experiment_name+'_'+('held' if held else 'source');folder=base/name;folder.mkdir(exist_ok=False)
    prior=json.loads((base/('physics607_servo20_'+('held' if held else 'source')+'_v1')/'launch.json').read_text())
    command=prior['command'].copy();command[command.index('--output')+1]=str(folder)
    command[command.index('--fitted-objects')+1]=str(scene.parent);command[command.index('--wrist-adapter')+1]=str(wrist)
    command[command.index('--finger-adapter')+1]=str(controller)
    env=dict(os.environ,ISAAC_GPU_INDEX=str(gpu),OPENBLAS_NUM_THREADS='1',ACCEPT_EULA='Y',PYTHONPATH='',
        LD_LIBRARY_PATH='/home/myid/zl00705/envs/sonic-isaac/lib',XDG_CACHE_HOME='/dev/shm/robobench_source_locked20_20261016/cache',TMPDIR='/dev/shm/robobench_source_remaining18_20261017/tmp')
    worker=subprocess.Popen(command,cwd=root,env=env,stdout=open(folder/'worker.log','x'),stderr=subprocess.STDOUT,start_new_session=True)
    (folder/'launch.json').write_text(json.dumps(dict(pid=worker.pid,command=command,gpu=gpu,physical_success='NOT_VALIDATED'),indent=2))
    workers.append((name,worker));print('DISPATCHED',name,worker.pid,flush=True)
rows=[]
for name,worker in workers:
    exit_code=worker.wait();report=base/name/'report.json';value=json.loads(report.read_text()) if report.exists() else {}
    rows.append(dict(name=name,process_exit=exit_code,report=str(report),samples=value.get('samples',[])))
(output/'report.json').write_text(json.dumps(dict(status='FINISHED_EXPERIMENT_NOT_FULL_ACCEPTANCE',
    source_archive_or_timestamps_modified=False,complete_task_acceptance=False,astra_validation='NOT_RUN',runs=rows),indent=2))
print('EXPERIMENT_FINISHED',flush=True)
