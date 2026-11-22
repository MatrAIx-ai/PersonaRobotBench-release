"""Explicit auxiliary402 cycle route; never dispatch this through grasp."""
from pathlib import Path
import json
import sys
import traceback

from .v2d_run import ROOT, read, write, summary, _call
from .v2d_backend import settings, broker_arguments

CONTROL_SCHEMA='arctic.full_g1_authored402_control_qualification/1'


def opted_in(controls):
    if controls is None:return False
    try:return read(controls).get('schema_version')==CONTROL_SCHEMA
    except (OSError,ValueError,AttributeError):return False


def exact_condition(number,embodiment,prepared,controls):
    if number!=402 or embodiment!='g1':raise ValueError('Authored cycle controls admit only exact402 and G1')
    from arctic_g1_cycle_job import validate_qualification
    qualified,_=validate_qualification(controls)
    if Path(prepared).resolve()!=Path(qualified['condition']['candidate_directory']).resolve():
        raise ValueError('Prepared scene differs from the qualified authored402 candidate')
    return qualified


def selected_runtime(contract):
    from arctic_g1_cycle_loader import compiled
    manifest=read(contract['native_manifest']['path'])
    module=compiled(manifest['files']['scripts/components_runtime.py'],'_qualified_cycle_route_runtime')
    fields={k:Path(v)if v is not None and k in ('root','python','wrapper','deps','lock_path')else v
            for k,v in contract['runtime'].items()if k!='process_thread_limits'}
    runtime=module.Runtime(**fields)
    if runtime.record()!=contract['runtime']:raise ValueError('Qualified native runtime settings changed')
    qualification=read(contract['qualification']['path'])
    positive=next(row for row in qualification['controls']if row['role']=='positive')
    handoff=read(positive['handoff']['path'])
    env=runtime.environment(Path(manifest['producer_root']));env.update(handoff['environment_overrides'])
    return runtime,env,manifest


def loader_command(contract,job,role,receipt,arguments=()):
    from arctic_g1_cycle_qualification import artifact
    return [contract['runtime']['python'],contract['model_sources']['scripts/arctic_g1_cycle_loader.py']['path'],
        '--job',str(job),'--contract-sha256',artifact(job/'contract.json')['sha256'],
        '--origin-receipt',str(receipt),'--role',role,*(['--',*map(str,arguments)]if arguments else [])]


def verified_outcome(recording,proof):
    if (recording['status']!='MODEL_AUTHORED_CYCLE_RECORDED_AWAITING_AUDIT'or recording['valid_executions']!=0
            or recording.get('physical_execution_completed')is not True
            or recording.get('inference_action_audit')!='PENDING_POST_SHUTDOWN_CPU_AUDIT'
            or proof['status']!='PASS_AUTHORED402_MODEL_INFERENCE_AND_MOTOR_PROVENANCE'
            or recording['authored_cycle_outcome']not in ('PASS','FAIL')
            or recording['authored_cycle_outcome']!=proof['authored_cycle_outcome']
            or recording['contract']!=proof['contract']or recording['trace']!=proof['trace']
            or recording['model_calls']!=proof['model_calls']or not 1<=proof['model_calls']<=10):
        raise ValueError('No complete post-shutdown independently audited authored402 model episode')
    return proof['authored_cycle_outcome']=='PASS'


def run(args,handoff_path,unified_runtime,out):
    sys.path.insert(0,str(ROOT/'scripts'));out=Path(out)
    report=dict(subtask='v2d',clip_id=args.clip_id,status='BLOCKED',execution_status='NOT_RUN',evidence={},**summary())
    try:
        from arctic_g1_cycle_job import prepare,artifact
        from arctic_g1_cycle_episode import provider_options
        if getattr(args,'source_persona_criteria',None):raise ValueError('No original source-persona scorer is registered for authored402 cycle')
        if getattr(args,'implementation','current')!='current':raise ValueError('Only the explicit current authored402 cycle adapter is supported')
        exact_condition(args.clip_id,args.embodiment,args.prepared_scene,args.controls_manifest)
        provider=settings(args,require_credentials=not args.prepare_only)
        options=provider_options(broker_arguments(args))
        native=out/'arctic_cycle';native.mkdir();job=native/'job'
        contract=prepare(args.controls_manifest,handoff_path,job,source_root=ROOT)
        runtime,env,manifest=selected_runtime(contract);root=Path(manifest['producer_root'])
        if unified_runtime.lock_path.resolve()!=runtime.lock_path.resolve()or unified_runtime.gpu_index!=runtime.gpu_index:
            raise ValueError('Unified shared lock or GPU differs from qualified native402 runtime')
        preflight=loader_command(contract,job,'preflight',native/'preflight_origins.json')
        _call(preflight,root,env,native/'preflight.log',180.)
        timeout=min(float(args.timeout),1800.)
        if timeout<180.:raise ValueError('Authored402 model route requires at least180seconds active bound')
        episode=loader_command(contract,job,'episode',native/'supervisor_origins.json',
            ['--job',job,'--out',native,'--wall-seconds',str(timeout),'--broker-options-json',json.dumps(options)])
        guard_record=manifest['files']['scripts/run_v2d_guarded.py']
        if artifact(guard_record['path'])!=guard_record:raise ValueError('Qualified resource guard bytes changed')
        guard=[str(runtime.python),guard_record['path'],'--out',str(native/'guard01'),
            '--timeout',str(timeout),'--queue-timeout','3600','--lock',str(runtime.lock_path),'--cwd',str(root),'--',*episode]
        audit=loader_command(contract,job,'audit',native/'audit_origins.json',
            ['--job',job,'--episode',native/'episode','--out',native/'independent_audit.json'])
        plan=dict(schema_version='arctic.authored402_model_launch/1',contract=artifact(job/'contract.json'),
            implementation=contract['implementation'],provider=provider,runtime=runtime.record(),
            preflight_command=preflight,guard_command=guard,audit_command=audit,active_wall_s=timeout,queue_wall_s=3600.,
            prepared_scene=str(args.prepared_scene),qualification=contract['qualification'],
            source_use_outcome='NOT_VALIDATED',source_persona_outcome='NOT_VALIDATED',
            task_scope='Explicit authored auxiliary cycle; no archived source-use or grasp outcome.')
        write(native/'launch_plan.json',plan)
        report.update(implementation=contract['implementation'],task_scope=plan['task_scope'])
        report['evidence'].update(protocol=str(native/'launch_plan.json'),qualification=str(args.controls_manifest),recording=str(native/'episode'))
        if args.prepare_only:
            report.update(status='PREPARED',execution_status='NOT_RUN');return report
        report['execution_status']='STARTED'
        _call(guard,root,env,native/'guard.log',timeout+60.,start_marker=native/'active_started.json',queue_timeout=3610.)
        guard_result=read(native/'guard01/guard.json');supervisor=read(native/'execution.json');cleanup=read(native/'episode/cleanup.json')
        if (guard_result['status']!='exited'or guard_result['child_exit_code']!=0 or guard_result['stop_reason']is not None
                or guard_result['command']!=episode or guard_result['lock']!=str(runtime.lock_path)
                or guard_result['cleanup_errors']or (guard_result.get('cleanup')or{}).get('remaining')
                or supervisor['status']!='COMPLETED'or supervisor['driver_exit']!=0 or supervisor['broker_exit']!=0
                or cleanup.get('status')!='official_sdk_fast_worker_exit_requested'
                or cleanup.get('timeline_stopped')is not True or cleanup.get('worker_exit_code_requested')!=0):
            raise ValueError('Native/model resource or cleanup boundary failed')
        _call(audit,root,env,native/'audit.log',180.)
        value=read(native/'episode/verification.json');proof=read(native/'independent_audit.json')
        task_pass=verified_outcome(value,proof)
        report.update(summary(task_pass,None,True,valid=True))
        report.update(status='COMPLETED',execution_status='EXECUTED',task_scope=plan['task_scope'])
        report['metrics'].update(authored_cycle=value['authored_cycle_outcome'],original_source_use='NOT_VALIDATED',
            source_persona=dict(status='NOT_EVALUATED'),authored_persona=None,native_checker=value,
            physical_scope=proof['physical_scope'],model_calls=proof['model_calls'])
        report['evidence']['independent_audit']=str(native/'independent_audit.json')
        if args.render:report.update(status='PARTIAL_REPLAY',failure_reason='Native authored402 replay renderer is not registered; actual execution and raw score retained')
    except Exception as error:
        (out/'arctic_cycle_failure.log').write_text(traceback.format_exc())
        report.update(status='ERROR'if report['execution_status']=='STARTED'else'BLOCKED',failure_reason=f'{type(error).__name__}: {error}')
        report['evidence']['failure_log']=str(out/'arctic_cycle_failure.log')
    return report
