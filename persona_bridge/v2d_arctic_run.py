"""Connect source-bound ARCTIC jobs; require the existing physical control gate.

No source motion, control thresholds, or failed historical trials are changed.
Prepared scenes and controls must belong to this exact clip and embodiment.
"""
from pathlib import Path
from types import SimpleNamespace
import os
import sys

from .v2d_run import ROOT, read, write, summary, execute, _call
from .v2d_backend import settings, broker_arguments


def native_verdict(report, *, g1):
    if g1:
        if (report.get('status') != 'MODEL_EPISODE_COMPLETED'
                or report.get('physical_execution_completed') is not True
                or report.get('inference_action_audit') != 'PASS_FULL_G1_INFERENCE_ACTION_PROVENANCE'):
            raise ValueError('No completed, audited full-G1 model episode')
        task = report.get('strict_task_outcome')
        physical = report.get('physical_quality', {}).get('status')
    else:
        if (report.get('status') not in ('EXECUTED_AUTHORED_TASK_PASS', 'EXECUTED_AUTHORED_TASK_FAIL')
                or report.get('inference_audit_exit') != 0
                or report.get('input_integrity', {}).get('intact') is not True):
            raise ValueError('No completed, audited mounted-hand model episode')
        # Native combined outcome also includes physical gates; keep task and
        # physical separate here rather than reporting combined as task-only.
        task, physical = report.get('worker_checker_outcome'), report.get('worker_quality_outcome')
    if task not in ('PASS', 'FAIL') or physical not in ('PASS', 'FAIL'):
        raise ValueError('ARCTIC checker outcomes are incomplete')
    return task == 'PASS', physical == 'PASS'


def run(args, handoff_path, runtime, out):
    from . import v2d_arctic_cycle_run
    if v2d_arctic_cycle_run.opted_in(getattr(args, 'controls_manifest', None)):
        return v2d_arctic_cycle_run.run(args, handoff_path, runtime, out)
    sys.path.insert(0, str(ROOT / 'scripts'))
    out = Path(out)
    report = dict(subtask='v2d', clip_id=args.clip_id, status='BLOCKED',
                  execution_status='NOT_RUN', evidence={}, **summary())
    try:
        provider = settings(args, require_credentials=not args.prepare_only)
        if getattr(args, 'source_persona_criteria', None):
            raise ValueError('ARCTIC source-persona scorer is not registered; supplied criteria cannot be ignored')
        prepared, controls = getattr(args, 'prepared_scene', None), getattr(args, 'controls_manifest', None)
        if not prepared or not controls:
            raise ValueError('ARCTIC requires --prepared-scene and --controls-manifest for the exact clip; historical PASS is not a control package')
        from v2d_profile_handoff import load_public_handoff
        public, _ = load_public_handoff(handoff_path, args.clip_id, ROOT)
        g1 = args.embodiment == 'g1'
        native = out / 'arctic'
        native.mkdir()
        frozen = None
        if g1:
            import arctic_frozen_route as frozen_route
            frozen = frozen_route.select(prepared, controls, runtime, ROOT)
            job = native / 'job'
            if frozen:
                origin = native / 'prepare_executed_modules.json'
                prepare_command = frozen_route.command(runtime, frozen, 'worker', origin,
                    ['prepare', '--prepared', prepared, '--controls', controls, '--profile', handoff_path, '--out', job], wrapped=False)
                _call(prepare_command, Path(frozen['producer_root']), runtime.environment(job), native / 'prepare.log', 180.)
                contract = read(job / 'contract.json')
                frozen_route.verify_job_origins(frozen, origin, 'worker', job)
            else:
                from arctic_g1_astra_run import prepare, load_job
                contract = prepare(prepared, controls, handoff_path, job)
                load_job(job)
            if contract['number'] != args.clip_id:
                raise ValueError('Full-G1 prepared scene belongs to another clip')
            task = read(job / 'public_task.json')
            driver_args = ['run', '--job', job, '--out', native / 'episode', '--wall-seconds', str(min(args.timeout, 7200))]
            broker_args = ['--host', 'local',
                '--remote-spool', str(job / 'spool'), '--work', str(job / 'inference'),
                '--reasoning-effort', 'medium', '--workers', '1', '--task-filter', task['key'],
                '--prompt-policy', 'v1', '--max-requests', str(contract['budget']['max_decisions']),
                '--drain-file', str(job / 'broker.drain'), *broker_arguments(args)]
            if frozen:
                driver = frozen_route.command(runtime, frozen, 'worker', native / 'worker_executed_modules.json', driver_args, wrapped=True)
                broker = frozen_route.command(runtime, frozen, 'broker', native / 'broker_executed_modules.json', broker_args, wrapped=False)
                write(native / 'frozen_producer.json', frozen)
                report['evidence']['frozen_producer'] = str(native / 'frozen_producer.json')
            else:
                driver = runtime.command([ROOT / 'scripts/arctic_g1_astra_run.py', *driver_args])
                broker = [str(runtime.python), str(ROOT / 'scripts/astra_broker.py'), *broker_args]
            report['embodiment_scope'] = 'Full articulated Unitree G1 with source-specific physical controls'
        else:
            from arctic_astra_run import prepare, commands, contract_digest
            native_args = SimpleNamespace(number=args.clip_id, prepared_scene=Path(prepared),
                controls_manifest=Path(controls), profile_policy_input=Path(handoff_path), out=native,
                runtime_files_manifest=getattr(args, 'runtime_files_manifest', None),
                require_runtime_file_manifest=False, experience=None, prepare_only=args.prepare_only)
            if args.prepare_only:
                job, contract, spec = prepare(native_args, native, runtime)
                write(native / 'prepared_commands.json', commands(runtime, job, native, contract_digest(contract),
                      contract['parameters'], spec))
            report['embodiment_scope'] = 'Mounted articulated hand; authored table-supported task, not full G1'
        write(out / 'arctic_launch.json', dict(provider=provider, source_binding=public['binding'],
            prepared_scene=str(prepared), controls_manifest=str(controls), embodiment=args.embodiment,
            source_persona_scope='NOT_EVALUATED', frozen_producer=frozen))
        report['evidence']['protocol'] = str(out / 'arctic_launch.json')
        if args.prepare_only:
            report.update(status='PREPARED', execution_status='NOT_RUN')
            return report
        report['execution_status'] = 'STARTED'
        if g1:
            execute(runtime, job, native, driver, broker, args.timeout)
            if frozen:
                frozen_route.verify_job_origins(frozen, native / 'worker_executed_modules.json', 'worker', job)
                frozen_route.verify_job_origins(frozen, native / 'broker_executed_modules.json', 'broker')
                audit_command = frozen_route.command(runtime, frozen, 'audit', native / 'audit_executed_modules.json',
                    ['--job', job, '--episode', native / 'episode', '--out', native / 'independent_audit.json'], wrapped=False)
                _call(audit_command, Path(frozen['producer_root']), runtime.environment(job), native / 'audit.log', 300.)
                frozen_route.verify_job_origins(frozen, native / 'audit_executed_modules.json', 'audit', job)
            else:
                from audit_arctic_g1_astra import audit
                integrity = audit(job, native / 'episode')
                write(native / 'independent_audit.json', integrity)
            value = read(native / 'episode/verification.json')
        else:
            # Native launcher owns its own fresh output and all cleanup/guards.
            native.rmdir()
            command = [str(runtime.python), str(ROOT / 'scripts/arctic_astra_run.py'),
                '--number', str(args.clip_id), '--prepared-scene', str(prepared),
                '--controls-manifest', str(controls), '--profile-policy-input', str(handoff_path), '--out', str(native)]
            if getattr(args, 'runtime_files_manifest', None):
                command += ['--runtime-files-manifest', str(args.runtime_files_manifest)]
            from .v2d_sign_run import child_environment
            _call(command, ROOT, child_environment(runtime, ROOT), out / 'arctic_launcher.log', args.timeout)
            value = read(native / 'execution.json')
        task_pass, physical_pass = native_verdict(value, g1=g1)
        report.update(summary(task_pass, None, physical_pass, valid=True))
        report.update(status='COMPLETED', execution_status='EXECUTED')
        report['metrics'].update(source_persona=dict(status='NOT_EVALUATED'), authored_persona=None,
            native_checker=value, model_calls=value.get('model_calls', value.get('model_invocation_attempts')))
        report['evidence']['recording'] = str(native / 'episode')
        if args.render:
            # No generic renderer can truthfully substitute for this scene.
            report.update(status='PARTIAL_REPLAY', failure_reason='Native ARCTIC render adapter not registered; measured execution and scores retained')
    except Exception as exc:
        import traceback
        (out / 'arctic_failure.log').write_text(traceback.format_exc())
        report.update(status='ERROR' if report['execution_status'] == 'STARTED' else 'BLOCKED',
                      failure_reason=f'{type(exc).__name__}: {exc}')
        report['evidence']['failure_log'] = str(out / 'arctic_failure.log')
    return report
