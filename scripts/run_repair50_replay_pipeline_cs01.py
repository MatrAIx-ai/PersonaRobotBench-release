"""Follow this owner's live IK shard, package and natively verify every result.

Original-frame replay is a separate gate from physical task/persona success.
"""
from pathlib import Path
import argparse,json,os,subprocess,time,traceback,hashlib

r=Path('/home/myid/zl00705/RoboBench_interaction_20261010');base=r/'outputs/repair50_20261019'
p=argparse.ArgumentParser();p.add_argument('--shard',type=int,required=True);p.add_argument('--gpu',type=int,required=True)
p.add_argument('--output',type=Path,required=True);a=p.parse_args()
ik=base/f'native_ik47_v1/shard_{a.shard}';launch=json.loads((ik.parent/f'shard_{a.shard}_launch.json').read_text())
assert Path(f"/proc/{launch['pid']}/cmdline").exists(),'IK shard must be live at dispatch'
assert b'run_repair50_native_ik_shard_cs01.py' in Path(f"/proc/{launch['pid']}/cmdline").read_bytes()
initial=json.loads((ik/'report.json').read_text());expected=initial['expected_ids'];assert len(expected)==len(set(expected))
a.output.mkdir(parents=True,exist_ok=False)
report={'pid':os.getpid(),'shard':a.shard,'gpu':a.gpu,'expected_ids':expected,'status':'RUNNING','samples':[],
        'physical_success':'NOT_VALIDATED','source_persona_success':'NOT_VALIDATED','astra_validation':'NOT_RUN',
        'scope':'ORIGINAL_FRAME_KINEMATIC_MORPHOLOGY_AND_OBJECT_REPLAY_ONLY'}
env=dict(os.environ,ISAAC_GPU_INDEX=str(a.gpu),OPENBLAS_NUM_THREADS='1',ACCEPT_EULA='Y',PYTHONPATH='',
         LD_LIBRARY_PATH='/home/myid/zl00705/envs/sonic-isaac/lib',
         XDG_CACHE_HOME='/dev/shm/robobench_source_locked20_20261016/cache',TMPDIR='/dev/shm/robobench_source_remaining18_20261017/tmp')
def save():
    f=a.output/'report.pending.json';f.write_text(json.dumps(report,indent=2));f.replace(a.output/'report.json')
save();done=set()
while done!=set(expected):
    current=json.loads((ik/'report.json').read_text())
    available=[x for x in current['samples'] if x['id'] not in done and x['status']!='RUNNING']
    if not available:
        cmdline=Path(f"/proc/{launch['pid']}/cmdline")
        live=cmdline.exists() and b'run_repair50_native_ik_shard_cs01.py' in cmdline.read_bytes()
        if not live:
            report.update(status='STOPPED_INCOMPLETE_IK_SHARD',missing_ids=sorted(set(expected)-done));save();break
        time.sleep(10);continue
    for item in available:
        n=item['id'];entry={'id':n,'evidence_link':item['evidence_link'],'status':'RUNNING'};report['samples'].append(entry);save()
        folder=a.output/str(n);folder.mkdir()
        try:
            assert item['status']=='PASS_SOURCE_PRESERVATION_AND_MORPHOLOGY_FK','IK audit failed; no replay substitution'
            audit=ik/str(n)/'audit/report.json';source=ik/str(n)/'processed';package=folder/'input'
            cmd=[str(r/'work/repair50_source_decode_env/bin/python'),str(r/'scripts/package_repair50_arctic_replay_cs01.py'),
                 '--number',str(n),'--processed',str(source),'--audit',str(audit),'--output',str(package)]
            with (folder/'package.log').open('wb') as log:subprocess.run(cmd,cwd=r,stdout=log,stderr=subprocess.STDOUT,env=env,check=True)
            cmd=['/home/myid/zl00705/envs/sonic-isaac/bin/python',str(r/'scripts/recheck700_native_worker.py'),
                 '--input-root',str(package),'--output',str(folder/'native'),'--gpu',str(a.gpu),'--numbers',str(n),'--all-frame-readback']
            entry['native_command']=cmd
            with (folder/'native.log').open('wb') as log:
                process=subprocess.Popen(cmd,cwd=r,stdout=log,stderr=subprocess.STDOUT,env=env)
                entry['native_pid']=process.pid;save();returncode=process.wait()
            evidence=folder/'native'/f'{n:03d}'/'verification.json';j=json.loads(evidence.read_text())
            assert returncode==0 and j['status']=='PASS_ISAAC_RENDER' and j['transform_readback_scope']=='ALL_NATIVE_FRAMES'
            assert j['source_timestamps_updated']==j['frames']==j['transform_readback_frames'] and j['max_matrix_error']<1e-6
            entry.update(status='PASS_ALL_FRAME_NATIVE_KINEMATIC_REPLAY',frames=j['frames'],
                         evidence=str(evidence),evidence_sha256=hashlib.sha256(evidence.read_bytes()).hexdigest(),
                         visual_review='PENDING',physical_success='NOT_VALIDATED')
        except Exception:entry.update(status='FAIL',error=traceback.format_exc())
        done.add(n);save()
else:
    report['status']='PASS_ALL_NATIVE_REPLAY_GATES' if all(x['status']=='PASS_ALL_FRAME_NATIVE_KINEMATIC_REPLAY' for x in report['samples']) else 'PARTIAL_FAILED_REPLAYS'
    save()
print(json.dumps({'shard':a.shard,'status':report['status'],'completed':len(done)}),flush=True)
