"""Sequential actual-model evaluations and evidence generation; no retries."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path('/home/myid/zl00705/PersonaRobotBench_b07_20261106')
PACKET = ROOT/'handoff/b07_20261108'
REPORT = PACKET/'reports/native_observed_repair_batch_20261109_01'
PUBLIC = Path('/dev/shm/b07_astra_native_observed_repair_20261109_01')
WORK = Path('/dev/shm/b07_native_observed_repair_batch_20261109_01')
CPU = '/home/myid/zl00705/RoboBench_interaction_20261010/work/repair50_source_decode_env/bin/python'
ISAAC = '/home/myid/zl00705/envs/sonic-isaac/bin/python'
LOCK = '/home/myid/zl00705/RoboBench_interaction_20261010/outputs/scale100/isaac_queue.lock'
sys.path.insert(0, str(ROOT/'scripts'))
from audit_b07_astra_evidence import episode_audit
from audit_b07_replays import audit_one
from persona_bridge.astra import atomic_json


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


STATE = dict(status='STARTING', owner_pid=os.getpid(), completed_ids=[], current_id=None)


def save():
    atomic_json(REPORT/'batch_status.json', STATE)


def run(phase, argv, env, log):
    STATE.update(phase=phase, child_argv=argv, child_log=str(log))
    with log.open('w') as stream:
        process = subprocess.Popen(argv, env=env, stdout=stream, stderr=subprocess.STDOUT)
        STATE.update(child_pid=process.pid)
        save()
        print(json.dumps(dict(id=STATE['current_id'], phase=phase, pid=process.pid)), flush=True)
        code = process.wait()
    STATE.update(child_returncode=code)
    save()
    if code:
        raise RuntimeError(f'{phase} returned{code};inspect {log};do not blindly restart')


def main():
    if (REPORT/'batch_status.json').exists() or PUBLIC.exists() or WORK.exists():
        raise ValueError('Existing batch:inspect its process and artifacts,do not duplicate')
    specs = {}
    for number in (464,472):
        interface_name = 'interface_sports480_candidate_20261109_01' if number==606 else 'interface_native_observed_candidate_20261109_02'
        path = ROOT/f'outputs/v2d_tasks/clip_{number}/{interface_name}/task_interface.json'
        spec = read(path)
        command = spec['commands']['execute']
        if Path(command[command.index('--output')+1]).exists():
            raise ValueError('Existing episode output:'+str(number))
        scene = Path(command[command.index('--scene')+1])
        if sha(scene) != spec['candidate_variant']['scene_sha256']:
            raise ValueError('Candidate scene changed:'+str(number))
        specs[number] = (path, spec)
    PUBLIC.mkdir()
    WORK.mkdir()
    env = os.environ.copy()
    env['PYTHONPATH'] = str(PACKET/'reports/native456_world01/public')+':'+str(ROOT/'.runtime/b07-astra-rgb-relay-20261109_01/scripts')+':'+str(ROOT)
    sdk = os.environ.copy()
    sdk.update(PYTHONPATH=str(ROOT/'.runtime/b07-current/scripts')+':'+str(ROOT),
        XDG_CACHE_HOME='/dev/shm/robobench_source_locked20_20261016/cache',
        TMPDIR='/dev/shm/robobench_source_remaining18_20261017/tmp', ACCEPT_EULA='Y',
        ISAAC_GPU_INDEX='7', OPENBLAS_NUM_THREADS='1', LD_LIBRARY_PATH='/home/myid/zl00705/envs/sonic-isaac/lib')
    save()
    for number, (interface, spec) in specs.items():
        if shutil.disk_usage(ROOT).free < 1000000000:
            raise RuntimeError('Less than1GB disk free before new model call;inspect reclaimable files,do not lose an active trace')
        STATE.update(status='RUNNING', current_id=number)
        case = REPORT/f'clip_{number}'
        case.mkdir()
        scratch = WORK/f'clip_{number}'
        scratch.mkdir()
        public = PUBLIC/f'clip_{number}'
        root = Path(spec['commands']['execute'][spec['commands']['execute'].index('--output')+1])
        run('ASTRA_MEDIUM', [CPU, str(ROOT/'scripts/serve_b07_local_astra.py'),
            '--interface',str(interface),'--public-root',str(public),'--gpu','7',
            '--codex','/home/myid/zl00705/.local/bin/codex'], env, case/'broker.log')
        e = read(root/'episode.json')
        if e['status'] != 'MEASURED_POLICY_EPISODE' or e['completed_model_turns'] <= 0:
            raise ValueError('Model run not a measured completed episode;inspect retained terminal state')
        binding = episode_audit(root/'episode.json')
        atomic_json(case/'astra_binding.private.json', binding)
        if not binding['local_evidence_bindings_verified']:
            raise ValueError('Actual model/action binding audit failed')
        command = list(spec['commands']['score'])
        command[command.index('--output')+1] = str(case/'score_recomputed.json')
        run('FROZEN_SCORE', command, env, case/'score.log')
        if read(case/'score_recomputed.json') != read(root/'task_checker.private.json'):
            raise ValueError('Frozen score does not recompute exactly')
        module_path = ROOT/'.runtime/b07-current/scripts/audit_v2d_measured_actuators.py'
        module_spec = importlib.util.spec_from_file_location('batch_actuators',module_path)
        module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(module)
        actuators = module.audit(root)
        atomic_json(case/'actuators.json',actuators)
        cli = []
        for i in range(e['completed_model_turns']):
            inference = public/f'inference_{i:03d}'
            events = [json.loads(x) for x in (inference/'events.jsonl').read_text().splitlines() if x.strip()]
            invocation = read(inference/'invocation.json')
            if (sum(x.get('type')=='turn.completed' for x in events)!=1
                    or any(x.get('item',{}).get('type') not in ('agent_message','reasoning')
                           for x in events if x.get('type','').startswith('item.'))
                    or invocation['cli_invocations']!=1 or invocation['returncode']!=0):
                raise ValueError('Raw CLI event protocol/count verification failed')
            for name in ('invocation.json','action.json'):
                if sha(inference/name)!=sha(root/'policy_exchange'/f'{i:03d}'/name):
                    raise ValueError('Published inference artifact differs')
            cli.append(dict(index=i,events_sha256=sha(inference/'events.jsonl'),
                invocation_sha256=sha(inference/'invocation.json'),completed_turns=1,no_tool_event=True))
        atomic_json(case/'raw_cli_event_bindings.json',dict(turns=cli,provider_attestation=False))
        run('SDK_WORLD_RECOOK', [ISAAC,str(PACKET/'reports/native456_world01/public/export_v2d_cooked_collision.py'),
            '--input',str(root),'--output',str(scratch/'cooked'),'--shared-lock',LOCK,'--gpu','7','--scope','world'],sdk,case/'cook.log')
        run('WORLD_ALL_FRAMES', [CPU,
            str(ROOT/'scripts/audit_b07_world_geometry.py'),
            '--input',str(root),'--output',str(case/'world_geometry.json'),'--scope','world',
            '--query-mode','filtered','--cooked-directory',str(scratch/'cooked'),*(['--stationary-kinematic-support','/World/Supports/basketball_goal'] if number==606 else [])],env,case/'world.log')
        command = list(spec['commands']['replay'])
        renderer = next(i for i,x in enumerate(command) if x.endswith('/render_v2d_measured_camera.py'))
        command[renderer] = str(ROOT/'.runtime/b07-render-guarded-20261109_01/scripts/render_v2d_measured_camera.py')
        for i,x in enumerate(command):
            if x.startswith('ISAAC_GPU_INDEX='):command[i]='ISAAC_GPU_INDEX=7'
            if x.startswith('PYTHONPATH='):command[i]='PYTHONPATH='+sdk['PYTHONPATH']
        command.extend(['--gpu','7'])
        run('DUAL_VIEW_REPLAY',command,sdk,case/'replay.log')
        replay = Path(command[command.index('--output')+1])
        import imageio_ffmpeg
        result = audit_one((dict(id=number,trace_linked_render_receipts=[str(replay/'render.json')]),
                            [str(root/'episode.json')],case,imageio_ffmpeg.get_ffmpeg_exe()))
        atomic_json(case/'replay_audit.json',result)
        if not result['technical_replay_binding_verified']:
            raise ValueError('Replay decoding/binding failed')
        archive = PACKET/f'private_astra{number}_native_observed_repair_20261109_01'
        archive.mkdir()
        manifest = []
        for group, source in [('public_cli',public),('cooked',scratch/'cooked')]:
            for file in source.rglob('*'):
                if not file.is_file():continue
                target = archive/group/file.relative_to(source)
                target.parent.mkdir(parents=True,exist_ok=True)
                shutil.copy2(file,target)
                digest = sha(file)
                if sha(target)!=digest:raise ValueError('Private archive differs')
                manifest.append(dict(path=str(target.relative_to(archive)),sha256=digest,bytes=target.stat().st_size))
        atomic_json(archive/'private_manifest.json',dict(files=manifest,originals_deleted=False))
        world = read(case/'world_geometry.json')
        atomic_json(case/'summary.json',dict(id=number,status='TECHNICAL_EVIDENCE_READY_VISUAL_REVIEW_PENDING',
            episode=str(root/'episode.json'),episode_sha256=sha(root/'episode.json'),trace_sha256=e['trace_sha256'],
            Task=e['task_status'],Persona=e['persona_status'],PhysicalQuality=e['physical_quality'],
            completed_turns=e['completed_model_turns'],velocity_status=actuators['velocity_status'],
            world_frames=world['frame_count'],world_pairs_above_tolerance=world['pairs_above_tolerance'],
            video=str(replay/'measured_replay.mp4'),video_sha256=result['video_sha256'],
            delivery_complete=False,visual_review='PENDING',publication='PENDING',assignment='PENDING'))
        STATE['completed_ids'].append(number)
        save()
    STATE.update(status='COMPLETE_TECHNICAL_EVIDENCE',phase='VISUAL_REVIEW_AND_MILESTONE_CLOSURE_PENDING')
    save()


if __name__ == '__main__':
    try:
        main()
    except BaseException as error:
        STATE.update(status='FAILED_NEEDS_INSPECTION',error_type=type(error).__name__,error=str(error))
        save()
        raise
