"""Measure all assigned source/held pairs; never substitute reference replay for success."""
from pathlib import Path
import argparse, hashlib, json, os, shutil, subprocess, sys, tarfile
from arctic_object_state_scoring import score_measurement

p = argparse.ArgumentParser(); p.add_argument('--numbers', type=int, nargs='+', required=True)
p.add_argument('--gpu', type=int, required=True); p.add_argument('--output', type=Path, required=True)
p.add_argument('--archive-root', type=Path, required=True)
p.add_argument('--support-survey',type=Path,help='Alternate audited support directory; defaults to the all-47 AABB survey')
p.add_argument('--passive-appliance-dock',action='store_true',help='Separate authored capsule-machine-use fixture variant, never source-persona acceptance')
p.add_argument('--secondary-support-survey',type=Path,help='Additional source-only audited lower workbench for each ID')
p.add_argument('--measurement-driver',type=Path,help='Explicit frozen experiment driver; default source driver is unchanged')
p.add_argument('--passive-gravity-brake',action='store_true',help='Opt in to the separately documented passive object hinge experiment')
a = p.parse_args()
assert not a.passive_gravity_brake or (a.measurement_driver and a.measurement_driver.name in (
    'measure_repair50_arctic_passive_brake_experiment_isaac.py',
    'measure_repair50_arctic_passive_brake_contact_v4_isaac.py',
    'measure_repair50_arctic_table_mounted_passive_brake_v5_isaac.py') and not a.passive_appliance_dock)
assert set(a.numbers) <= set(range(454, 501)) and len(set(a.numbers)) == len(a.numbers)
root = Path(__file__).resolve().parents[1]; base = root/'outputs/repair50_20261019'
a.output.mkdir(parents=True, exist_ok=False); a.archive_root.mkdir(parents=True, exist_ok=False)
env = dict(os.environ, ISAAC_GPU_INDEX=str(a.gpu), OPENBLAS_NUM_THREADS='1', ACCEPT_EULA='Y', PYTHONPATH='',
    LD_LIBRARY_PATH='/home/myid/zl00705/envs/sonic-isaac/lib',
    XDG_CACHE_HOME='/dev/shm/robobench_source_locked20_20261016/cache',
    TMPDIR='/dev/shm/robobench_source_remaining18_20261017/tmp')
rows = []
for number in a.numbers:
    package = next((base/'native_replay47_v1').glob('shard_*/'+str(number)+'/input'))
    if a.support_survey:
        support=a.support_survey/f'{number}.json'
    else:
        support=next(p for folder in ['arctic5_small_support_refinement_v1','arctic16_support_refinement_v1','arctic47_support_survey_v1']
                     if (p:=base/folder/f'{number}.json').exists() and json.loads(p.read_text()).get('status')=='CLEAR_ALL_FRAME_SUPPORT_CANDIDATE')
    config = json.loads(support.read_text())
    assert config['status'] == 'CLEAR_ALL_FRAME_SUPPORT_CANDIDATE'
    assert config['object_scene_offset_m'] == [0., 0., 0.]
    for held in (False, True):
        name = f'{number}_'+('held' if held else 'source'); folder = a.output/name
        command = ['/home/myid/zl00705/envs/sonic-isaac/bin/python', str(a.measurement_driver or root/'scripts/measure_repair50_arctic_contact_isaac.py'),
            '--input', str(package), '--output', str(folder), '--support-table', str(support),
            '--physical-source-fingers', '--articulated-source-fingers',
            '--source-finger-velocity-feedforward', '--author-object-dynamics']
        if a.passive_appliance_dock:
            bundle=next((package/'motion_player/bundles').iterdir())
            assert json.loads((bundle/'sample.json').read_text())['sample_id'].split('/')[1].startswith('capsulemachine_use_')
            command.extend(['--continuous-contact-measurement','--passive-appliance-dock'])
        if a.secondary_support_survey:
            assert not a.passive_appliance_dock
            secondary=a.secondary_support_survey/f'{number}.json'
            cfg=json.loads(secondary.read_text())
            assert cfg['status']=='CLEAR_ALL_FRAME_SUPPORT_CANDIDATE' and cfg['additional_workbench_audit']
            command.extend(['--secondary-support-table',str(secondary),'--continuous-contact-measurement'])
        if a.passive_gravity_brake:command.append('--passive-gravity-brake')
        if held: command.append('--held-negative')
        with (a.output/(name+'.log')).open('x') as log:
            worker = subprocess.Popen(command, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT)
            (a.output/'active_worker.json').write_text(json.dumps(dict(pid=worker.pid, id=number, control=name, command=command), indent=2))
            code = worker.wait()
        report_path = folder/'report.json'
        measured = json.loads(report_path.read_text()) if report_path.exists() else {}
        score = score_measurement(report_path, base/'arctic47_task_contracts_v2.json')
        if folder.exists(): (folder/'authored_draft_score_v2.json').write_text(json.dumps(score, indent=2))
        # Keep private numeric traces on CS01, with byte-verified durable storage.
        archive = a.archive_root/(name+'.tar.gz'); members = []
        assert shutil.disk_usage(a.archive_root).free > 512*1024**2, 'Preserve filesystem headroom'
        with tarfile.open(archive, 'x:gz') as tar:
            for file in sorted(folder.rglob('*')):
                if file.is_file():
                    relative = file.relative_to(folder).as_posix(); data = file.read_bytes()
                    members.append(dict(path=relative, bytes=len(data), sha256=hashlib.sha256(data).hexdigest()))
                    tar.add(file, arcname=relative, recursive=False)
        with tarfile.open(archive, 'r:gz') as tar:
            for item in members:
                assert hashlib.sha256(tar.extractfile(item['path']).read()).hexdigest() == item['sha256']
        receipt = dict(archive=str(archive), sha256=hashlib.sha256(archive.read_bytes()).hexdigest(), members=members,
                       all_members_readback_verified=True, original_RAM_artifacts_deleted=False)
        (a.archive_root/(name+'_archive_receipt.json')).write_text(json.dumps(receipt, indent=2))
        for file in ('report.json', 'authored_draft_score_v2.json'):
            if (folder/file).exists(): shutil.copy2(folder/file, a.archive_root/(name+'_'+file))
        rows.append(dict(id=number, control='HELD_INITIAL_HANDS' if held else 'ORIGINAL_FRAME_MORPHOLOGY_REFERENCE',
            evidence_link=f'https://personarobotbench.zhanghaichao.xyz/proxy/8765/status700.html#clip-{number}',
            owner='current Codex task 01a0f426-f5da-7f01-95c0-3c322cbe6f02', process_exit_code=code,
            measurement_status=measured.get('status', 'MISSING'), authored_draft_task_outcome=score['task_outcome'],
            failed_draft_checks=score.get('failed_checks'), complete_task_acceptance=False,
            full_body_G1_verification='NOT_RUN_SMPLX_MODEL_PENDING', astra_validation='NOT_RUN',
            measurement_report=str(report_path), private_archive=str(archive)))
        result = dict(status='COMPLETED_ASSIGNED_CONTACT_PAIRS' if len(rows) == 2*len(a.numbers) else 'RUNNING',
            scope='Audited native-source hand/object physics only, not full G1, policy, or persona success',
            source_motion_or_timestamps_changed=False, samples=rows)
        pending = a.archive_root/'report.pending.json'; pending.write_text(json.dumps(result, indent=2)); pending.replace(a.archive_root/'report.json')
        print(number, name, measured.get('status'), score['task_outcome'], flush=True)
