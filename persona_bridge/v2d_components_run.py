"""Connect public source profiles to released component runners and checkers.

This adapter does not convert Cartesian fixtures into G1 robots or substitute
designed A/B constraints for dataset-persona criteria. Preparation is CPU-only;
execution uses the existing Astra broker, process supervisor and receipt audit.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
# driver -> family, report, completed status, executed events, replay renderer
ROUTES = {
    'components_food.py': ('food', 'verification.json', 'EXECUTED', 'execution_events.json', 'components_food_render.py'),
    'components_food_b05.py': ('food', 'verification.json', 'EXECUTED', 'execution_events.json', 'components_food_b05_render.py'),
    'components_spread_clean.py': ('material', 'result.json', 'COMPLETED', 'autonomous_events.json', 'components_spread_clean_render.py'),
    'components_spread_clean_b05.py': ('material', 'result.json', 'COMPLETED', 'autonomous_events.json', 'components_spread_clean_b05_render.py'),
    'components_inventory.py': ('inventory', 'result.json', 'COMPLETE', 'autonomous_events.json', 'components_inventory_render.py'),
    'components_tap.py': ('tap', 'result.json', 'COMPLETED', 'autonomous_events.json', 'components_tap_render.py'),
    'components_jar_cycle.py': ('jar_cycle', 'result.json', 'COMPLETED', 'autonomous_events.json', 'components_jar_cycle_render.py'),
    'components_articulated.py': ('articulated', 'verification.json', 'EXECUTED', 'execution_events.json', 'components_articulated_render.py'),
    'components_remaining.py': ('remaining', 'verification.json', 'EXECUTED', 'execution_events.json', 'components_remaining_render.py'),
}


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def registered_ids():
    """IDs supported by this adapter, not a statement of physical readiness."""
    sys.path.insert(0, str(ROOT/'scripts'))
    from prepare_component_astra import COMPONENTS
    return tuple(sorted(n for n, route in COMPONENTS.items() if route[0] in ROUTES))


def qualified_drawer_opt_in(number, controls_manifest):
    """Dispatch additional drawer sources only through explicit qualification."""
    if controls_manifest is None:return False
    sys.path.insert(0, str(ROOT/'scripts'))
    from native_articulated_source_equivalence import SIBLINGS
    return number in (505,*SIBLINGS)


def qualified_potato_template_opt_in(number, controls_manifest):
    """Missing potato builders require the explicit qualified template route."""
    if controls_manifest is None:return False
    sys.path.insert(0, str(ROOT/'scripts'))
    from native_potato_template_equivalence import TARGETS
    return number in TARGETS


def qualified_cucumber_template_opt_in(number, controls_manifest):
    """Missing cucumber builders require exact qualified121 template binding."""
    if controls_manifest is None:return False
    sys.path.insert(0, str(ROOT/'scripts'))
    from native_cucumber_template_equivalence import TARGETS
    return number in TARGETS


def qualified_tap_opt_in(number, controls_manifest):
    """Turn-on templates and own521 closing require their distinct qualified controls."""
    if controls_manifest is None:return False
    from native_tap_source_equivalence import TARGETS
    from native_tap_close_source_equivalence import TARGETS as closing
    return number in (507,521,*TARGETS,*closing)


def native_tap_anchor(number):
    from native_tap_close_source_equivalence import TARGETS
    return 521 if number in (521,*TARGETS)else 507


def qualified_cupboard_opt_in(number, controls_manifest):
    """Only reviewed opening sources may request qualified501 mechanics."""
    if controls_manifest is None:return False
    from native_cupboard_source_equivalence import TARGETS
    return number in (501,*TARGETS)


def qualified_cupboard_close_opt_in(number, controls_manifest):
    if controls_manifest is None:return False
    from native_cupboard_close_source_equivalence import TARGETS
    return number in (503,*TARGETS)


def qualified_fridge_close_opt_in(number, controls_manifest):
    """Only explicitly reviewed own-source fridge bindings may request controls."""
    if controls_manifest is None:return False
    from native_fridge_close_source_equivalence import TARGETS
    return number in (512,*TARGETS)


def freeze_profile(job, prepared, handoff_path):
    """Bind the public context to already-frozen query files before inference."""
    from v2d_profile_handoff import load_public_handoff
    public, raw = load_public_handoff(handoff_path, prepared['clip_id'], job)
    entry = prepared['source_sample']
    row = next(s for s in read(job/f"manifests/{entry['dataset']}.json")['samples']
               if str(s['sample_id']) == str(entry['sample_id']))
    binding = job/'profile_binding'
    (binding/'motion_player').mkdir(parents=True)
    (binding/'manifests').mkdir()
    write(binding/'motion_player/index.json', {'samples': [entry]})
    write(binding/f"manifests/{entry['dataset']}.json", {'samples': [row]})
    (job/'profile_policy_input.json').write_bytes(raw)
    (job/'profile_policy_input.json').chmod(0o600)
    prepared['profile_handoff'] = dict(file='profile_policy_input.json', sha256=sha(job/'profile_policy_input.json'),
        scope='Source conditioning only; authored A/B checks remain separate',
        binding_files={str(p.relative_to(binding)): sha(p) for p in binding.rglob('*.json')})
    for path in [job/'profile_policy_input.json', *binding.rglob('*.json')]:
        prepared['source_files'][str(path.relative_to(job))] = sha(path)
    write(job/'prepared.json', prepared)
    from component_source_context import load_context, attach_context
    probe = attach_context({'clip_id': prepared['clip_id']}, load_context(job, prepared['clip_id']))
    if probe.get('profile_memory_context') != public:
        raise ValueError('Prepared component did not attach the frozen public profile')
    return public


def component_summary(family, result, *, valid):
    """Read existing checker outputs; unknown physical/source-persona is null."""
    checker = result.get('task' if family in ('material', 'inventory') else 'task_checker', {})
    task = {'PASS': True, 'FAIL': False}.get(checker.get('outcome'))
    if valid and task is None:
        raise ValueError('Component has no completed task checker outcome')
    authored = (result.get('persona_checker', {}) if family not in ('material', 'inventory') else
                result.get('persona', {}) if family == 'inventory' else
                dict(constraint_satisfied=result.get('persona_constraint_satisfied')))
    physics = result.get('physics_validation')
    physical = True if physics == 'PASS' else False if isinstance(physics, str) and physics.startswith('FAIL') else None
    if family in ('tap', 'jar_cycle'):
        physical = {'PASS': True, 'FAIL': False}.get(result.get('physical_quality', {}).get('outcome'))
    # Source-persona denominator remains zero: no source criterion scorer is
    # implemented for these fixtures, even when the designed A/B check passes.
    return dict(task_success=task if valid else None, persona_success=None,
        personalized_goal_state_success=False if valid and task is False else None,
        physical_quality=physical if valid else None, valid_executions=int(valid),
        metrics=dict(valid_executions=int(valid), successful_task_executions=int(valid and task is True),
            valid_persona_executions=0, successful_persona_executions=0,
            task_success_rate_percent=(100. if task else 0.) if valid else None,
            persona_success_rate_percent=None, task_checker=checker, authored_persona=authored,
            source_persona=dict(status='NOT_EVALUATED', reason='No source-persona checker registered for this component'),
            physical_quality_scope='Native contact/dynamics checker' if family in ('tap', 'jar_cycle') else
                'Existing runaway-dynamics gate only' if family in ('food', 'articulated') else
                'No complete physical-quality pass/fail checker; diagnostics remain separate',
            benchmark_claim='Single unseeded pipeline smoke; not a research success-rate estimate'))


def _call(command, job, runtime, log, timeout):
    from astra_process import terminate_group
    with Path(log).open('x') as stream:
        proc = subprocess.Popen(list(map(str, command)), cwd=job, env=runtime.environment(job),
            stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = proc.wait(timeout=timeout)
        finally:
            if proc.poll() is None:
                terminate_group(proc)
    if code:
        raise RuntimeError(f'Command exited {code}; see {log}')


def run(args, handoff_path, runtime, out):
    """Run one component from the unified CLI, returning its standard report."""
    sys.path.insert(0, str(ROOT/'scripts'))
    from prepare_component_astra import prepare_component, component_route
    from component_execution import run_component
    from components_runtime import source_state
    from v2d_profile_handoff import load_public_handoff
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out/'job').exists() or (out/'protocol.json').exists() or (out/'component_failure.log').exists():
        raise ValueError('Use a fresh output directory; existing trials are immutable')
    report = dict(subtask='v2d', clip_id=args.clip_id, status='BLOCKED', execution_status='NOT_RUN',
                  evidence={}, **component_summary('unknown', {}, valid=False))
    try:
        from .v2d_backend import settings, broker_arguments
        backend_config = settings(args, require_credentials=not args.prepare_only)
        if getattr(args, 'seed', None) is not None:
            raise ValueError('Component reset seeds are not implemented')
        if getattr(args, 'source_persona_criteria', None):
            raise ValueError('Source-persona criterion scoring is not registered for this component route')
        implementation = None if getattr(args, 'implementation', 'current') == 'current' else args.implementation
        controls = getattr(args, 'controls_manifest', None)
        native_articulated = qualified_drawer_opt_in(args.clip_id, controls)
        native_tap = qualified_tap_opt_in(args.clip_id, controls)
        native_cupboard = qualified_cupboard_opt_in(args.clip_id, controls)
        native_cupboard_close = qualified_cupboard_close_opt_in(args.clip_id, controls)
        native_fridge_close = qualified_fridge_close_opt_in(args.clip_id, controls)
        native_food = controls is not None and not (native_articulated or native_tap or native_cupboard or native_cupboard_close or native_fridge_close)
        native_qualified = native_food or native_articulated or native_tap or native_cupboard or native_cupboard_close or native_fridge_close
        embodiment = getattr(args, 'embodiment', 'g1')
        from native_food_source_equivalence import SIBLINGS as cucumber_siblings
        from native_potato_source_equivalence import SIBLINGS as potato_siblings
        from native_potato_template_equivalence import TARGETS as potato_templates
        from native_cucumber_template_equivalence import TARGETS as cucumber_templates
        if native_food and (args.clip_id not in (121, 123, *cucumber_siblings, *potato_siblings, *potato_templates, *cucumber_templates) or embodiment != 'g1' or implementation is not None):
            raise ValueError('Native food controls opt-in requires exact clip121, exact clip123 or reviewed food siblings, G1 and the current implementation')
        if native_articulated and (embodiment != 'g1' or implementation is not None):
            raise ValueError('Native drawer controls opt-in requires an explicitly reviewed source, G1 and the current implementation')
        if native_tap and (embodiment != 'g1' or implementation is not None):
            raise ValueError('Native tap controls opt-in requires a reviewed own source, G1 and the current implementation')
        if (native_cupboard or native_cupboard_close or native_fridge_close) and (embodiment != 'g1' or implementation is not None):
            raise ValueError('Native cupboard controls opt-in requires a reviewed own source, G1 and the current implementation')
        if native_tap:
            driver_name = 'components_remaining.py'
        elif native_articulated or native_cupboard or native_cupboard_close or native_fridge_close:
            driver_name = 'components_articulated.py'
        elif native_food and args.clip_id in (*potato_templates, *cucumber_templates):
            driver_name = 'components_food.py'
        else:
            route, _ = component_route(args.clip_id, implementation)
            driver_name = route[0]
        if driver_name not in ROUTES:
            raise ValueError(f'No unified source-profile/checker adapter for {driver_name}; native task-only runner is separate')
        family, filename, complete_status, events_name, renderer = ROUTES[driver_name]
        if embodiment not in ('fixture', 'g1'):
            raise ValueError('Choose fixture or g1 explicitly')
        if args.clip_id in (121, 123) and embodiment == 'g1' and not native_food:
            raise ValueError(f'Clip{args.clip_id} native G1 requires explicit --controls-manifest with qualified exact-source controls')
        if family != 'material' and embodiment != 'fixture' and not native_qualified:
            raise ValueError(f'{family} uses a Cartesian fixture, not G1; choose --embodiment fixture or implement a G1 controller')
        load_public_handoff(handoff_path, args.clip_id, ROOT)
        job = out/'job'
        from b01_task_catalog import TASK_ONLY_IDS
        if native_tap:
            if args.clip_id==521:
                from native_tap521_qualification import prepare_qualified
                prepared, qualification = prepare_qualified(controls, job, runtime)
            elif native_tap_anchor(args.clip_id)==521:
                from native_tap_close_source_equivalence import prepare_qualified,source_for
                prepared, qualification = prepare_qualified(controls,job,runtime,source_for(args.clip_id))
            elif args.clip_id==507:
                from native_tap507_qualification import prepare_qualified
                prepared, qualification = prepare_qualified(controls, job, runtime)
            else:
                from native_tap_source_equivalence import prepare_qualified
                source = next(row for row in read(ROOT/'motion_player/index.json')['samples'] if row['number'] == args.clip_id)
                prepared, qualification = prepare_qualified(controls,job,runtime,source)
        elif native_fridge_close:
            if args.clip_id==512:
                from native_fridge512_qualification import prepare_qualified
                prepared, qualification = prepare_qualified(controls,job,runtime)
            else:
                from native_fridge_close_source_equivalence import prepare_qualified,source_for
                prepared, qualification = prepare_qualified(controls,job,runtime,source_for(args.clip_id))
        elif native_cupboard_close:
            if args.clip_id==503:
                from native_cupboard503_qualification import prepare_qualified
                prepared, qualification = prepare_qualified(controls,job,runtime)
            else:
                from native_cupboard_close_source_equivalence import prepare_qualified,source_for
                prepared, qualification = prepare_qualified(controls,job,runtime,source_for(args.clip_id))
        elif native_cupboard:
            if args.clip_id==501:
                from native_cupboard501_qualification import prepare_qualified
                prepared, qualification = prepare_qualified(controls, job, runtime)
            else:
                from native_cupboard_source_equivalence import prepare_qualified
                source = next(row for row in read(ROOT/'motion_player/index.json')['samples'] if row['number'] == args.clip_id)
                prepared, qualification = prepare_qualified(controls, job, runtime,source)
        elif native_articulated:
            if args.clip_id == 505:
                from native_articulated505_qualification import prepare_qualified
                prepared, qualification = prepare_qualified(controls, job, runtime)
            else:
                from native_articulated_source_equivalence import prepare_qualified
                source = next(row for row in read(ROOT/'motion_player/index.json')['samples'] if row['number'] == args.clip_id)
                prepared, qualification = prepare_qualified(controls, job, runtime, source)
        elif native_food:
            if args.clip_id in (121, 123):
                if args.clip_id == 123:
                    from native_food123_qualification import prepare_qualified
                else:
                    from native_food121_qualification import prepare_qualified
                prepared, qualification = prepare_qualified(controls, job, runtime, args.authored_persona)
            else:
                if args.clip_id in cucumber_templates:
                    from native_cucumber_template_equivalence import prepare_qualified
                elif args.clip_id in potato_templates:
                    from native_potato_template_equivalence import prepare_qualified
                elif args.clip_id in potato_siblings:
                    from native_potato_source_equivalence import prepare_qualified
                else:
                    from native_food_source_equivalence import prepare_qualified
                source = next(row for row in read(ROOT/'motion_player/index.json')['samples'] if row['number'] == args.clip_id)
                prepared, qualification = prepare_qualified(controls, job, runtime, source, args.authored_persona)
        else:
            prepared = prepare_component(args.clip_id, job, None if args.clip_id in TASK_ONLY_IDS else args.authored_persona,
                embodiment=embodiment if family == 'material' else None, root=ROOT, implementation=implementation)
        # Pin existing source scenes/rules by bytes. These are lightweight
        # authored assets, not whole raw datasets or a G1 dependency-closure claim.
        asset_files = []
        for relative in (() if native_qualified else ('motion_player/task_models/groups', f'motion_player/task_models/clips/{args.clip_id}',
                         'success_check/configs/task_configs/actionsense', 'success_check/configs/task_group_configs/actionsense')):
            base = job/relative
            asset_files.extend(p for p in base.rglob('*') if p.is_file())
        for path in asset_files:
            prepared['source_files'][str(path.relative_to(job))] = sha(path)
        public = freeze_profile(job, prepared, handoff_path)
        driver = runtime.command(prepared['simulation_command'][1:])
        broker = [str(runtime.python), *prepared['broker_command'][1:], *broker_arguments(args)]
        protocol = dict(source=prepared, git=source_state(ROOT), model='gpt-6-astra', reasoning_effort='medium',
            backend=backend_config['backend'], provider_configuration=backend_config, runtime=runtime.record(), seed=None,
            driver_command=driver, broker_command=broker, source_binding=public['binding'],
            authored_persona=args.authored_persona, requested_embodiment=embodiment,
            source_persona_scope='NOT_EVALUATED', component_family=family,
            component_implementation=prepared['component_implementation'],
            embodiment_scope=prepared['scope'], scene_asset_scope='Authored scene/rule bytes; complete dependency closure not certified')
        if native_tap:
            tap_key=f'native_tap{native_tap_anchor(args.clip_id)}'
            protocol[tap_key+'_qualification']=prepared[tap_key+'_qualification']
            protocol.update(source_persona_scope='N/A',
                physics_environment=prepared['physics_environment'],
                scene_asset_scope='Unchanged qualified native tap core and original particles/checker; complete retained G1 assets with verified reference relocation')
            report['metrics']['source_persona'] = dict(status='N/A', reason='No source-persona checker for the authored mounted gate')
        elif native_fridge_close:
            protocol.update(source_persona_scope='N/A', native_fridge512_qualification=prepared['native_fridge512_qualification'],scene_asset_scope=prepared['scope'])
            report['metrics']['source_persona'] = dict(status='N/A',reason='No source-persona checker for authored fridge closing')
        elif native_cupboard_close:
            protocol.update(source_persona_scope='N/A', native_cupboard503_qualification=prepared['native_cupboard503_qualification'],scene_asset_scope=prepared['scope'])
            report['metrics']['source_persona'] = dict(status='N/A',reason='No source-persona checker for authored closing')
        elif native_cupboard:
            protocol.update(source_persona_scope='N/A', native_cupboard501_qualification=prepared['native_cupboard501_qualification'],
                scene_asset_scope=prepared['scope'])
            report['metrics']['source_persona'] = dict(status='N/A', reason='No source-persona checker for the authored mounted cupboard probe')
        elif native_food:
            protocol.update(source_persona_scope='N/A', native_food_qualification=prepared['native_food_qualification'],
                scene_asset_scope='Hash-bound authored food inputs and complete retained G1 asset directory; unused USD variants and renderer SDK assets are not certified')
            report['metrics']['source_persona'] = dict(status='N/A', reason='No source-persona mapping for this authored mounted-tool task')
        elif native_articulated:
            protocol.update(source_persona_scope='N/A', native_articulated_qualification=prepared['native_articulated_qualification'],
                scene_asset_scope='Hash-bound authored passive drawer and complete retained G1 asset directory; unused USD variants and renderer SDK assets are not certified')
            report['metrics']['source_persona'] = dict(status='N/A', reason='No source-persona mapping for this authored mounted-probe task')
        write(out/'protocol.json', protocol)
        report['evidence'].update(protocol=str(out/'protocol.json'), prepared=str(job/'prepared.json'),
            public_context=str(job/'profile_policy_input.json'))
        if args.prepare_only:
            report.update(status='PREPARED', execution_status='NOT_RUN')
            return report
        report['execution_status'] = 'STARTED'
        environment = runtime.environment(job)
        if native_tap: environment.update(prepared['physics_environment'])
        code = run_component(runtime, out, job, prepared, driver, broker, environment,
            report_name=filename, expected_status=complete_status, timeout=args.timeout)
        report['evidence']['execution'] = str(out/'execution.json')
        if code:
            raise RuntimeError('Component execution/artifact validation failed; see execution.json')
        ev = job/'evidence'
        from audit_component_inference import audit
        integrity = audit(ev/filename, ev/events_name, job/'spool', job/'inference')
        requests = list(job.glob('spool/*/requests/*.json'))
        if not requests or any(read(p)['task'].get('profile_memory_context') != public for p in requests):
            raise ValueError('Actual model requests do not contain the frozen public profile')
        write(out/'execution_integrity.json', integrity)
        result = read(ev/filename)
        if native_food and args.clip_id in (123, *potato_siblings, *potato_templates) and (
                result.get('source_sample') != prepared['source_sample'] or result.get('parameters', {}).get('clip') != args.clip_id):
            raise ValueError('Native potato final source identity differs from the prepared target')
        if native_food and args.clip_id in potato_templates:
            from native_potato_template_equivalence import verify_actual_identity
            write(out/'native_potato_template_identity_audit.json', verify_actual_identity(job, result, requests))
            report['evidence']['native_potato_template_identity_audit'] = str(out/'native_potato_template_identity_audit.json')
        if native_food and args.clip_id in cucumber_templates:
            from native_cucumber_template_equivalence import verify_actual_identity
            write(out/'native_cucumber_template_identity_audit.json', verify_actual_identity(job, result, requests))
            report['evidence']['native_cucumber_template_identity_audit'] = str(out/'native_cucumber_template_identity_audit.json')
        report.update(component_summary(family, result, valid=True))
        if native_tap:
            if args.clip_id==521:
                from native_tap521_qualification import verify_job, audit_actual
            elif native_tap_anchor(args.clip_id)==521:
                from native_tap_close_source_equivalence import verify_job, audit_actual
            elif args.clip_id==507:
                from native_tap507_qualification import verify_job, audit_actual
            else:
                from native_tap_source_equivalence import verify_job, audit_actual
            verify_job(job, runtime=runtime)
            if result.get('source_sample') != prepared['source_sample'] or result.get('clip_id') != args.clip_id:
                raise ValueError('Native tap actual source identity differs')
            tap_key=f'native_tap{native_tap_anchor(args.clip_id)}'
            mechanism = audit_actual(job, out/(tap_key+'_mechanism_audit.json'), runtime)
            report['physical_quality'] = mechanism['status'] == 'PASS'
            report['evidence'][tap_key+'_mechanism_audit'] = str(out/(tap_key+'_mechanism_audit.json'))
            report['metrics'][tap_key+'_mechanism']=mechanism
            report['metrics'].update(source_persona=dict(status='N/A', reason='No source-persona checker for the authored mounted gate'),
                physical_quality_scope=prepared['scope'])
        elif native_fridge_close:
            if args.clip_id==512:
                from native_fridge512_qualification import verify_job,audit_actual
            else:
                from native_fridge_close_source_equivalence import verify_job,audit_actual
            verify_job(job,runtime=runtime)
            mechanism=audit_actual(job,out/'native_fridge512_mechanism_audit.json',runtime)
            report['physical_quality']=mechanism['status']=='PASS'
            report['evidence']['native_fridge512_mechanism_audit']=str(out/'native_fridge512_mechanism_audit.json')
            report['metrics'].update(source_persona=dict(status='N/A',reason='No source-persona checker for authored fridge closing'),physical_quality_scope=qualification['physical_quality_scope'],native_fridge512_mechanism=mechanism)
        elif native_cupboard_close:
            if args.clip_id==503:
                from native_cupboard503_qualification import verify_job,audit_actual
            else:
                from native_cupboard_close_source_equivalence import verify_job,audit_actual
            verify_job(job,runtime=runtime)
            mechanism=audit_actual(job,out/'native_cupboard503_mechanism_audit.json',runtime)
            report['physical_quality']=mechanism['status']=='PASS'
            report['evidence']['native_cupboard503_mechanism_audit']=str(out/'native_cupboard503_mechanism_audit.json')
            report['metrics'].update(source_persona=dict(status='N/A',reason='No source-persona checker for authored closing'),physical_quality_scope=qualification['physical_quality_scope'],native_cupboard503_mechanism=mechanism)
        elif native_cupboard:
            if args.clip_id==501:
                from native_cupboard501_qualification import verify_job, audit_actual
            else:
                from native_cupboard_source_equivalence import verify_job, audit_actual
            verify_job(job, runtime=runtime)
            mechanism = audit_actual(job, out/'native_cupboard501_mechanism_audit.json', runtime)
            report['physical_quality'] = mechanism['status'] == 'PASS'
            report['evidence']['native_cupboard501_mechanism_audit'] = str(out/'native_cupboard501_mechanism_audit.json')
            report['metrics'].update(source_persona=dict(status='N/A', reason='No source-persona checker for the authored cupboard'),
                physical_quality_scope=qualification['physical_quality_scope'], native_cupboard501_mechanism=mechanism)
        elif native_food:
            if args.clip_id in (123, *potato_siblings, *potato_templates):
                from native_food123_qualification import audit_actual, validate_manifest
            else:
                from native_food121_qualification import audit_actual, validate_manifest
            report['physical_quality'] = None
            report['metrics'].update(source_persona=dict(status='N/A', reason='No source-persona mapping for this authored mounted-tool task'),
                physical_quality_scope=qualification['scope'])
            if args.clip_id in (121, 123):
                validate_manifest(job/'native_food_qualification.json', runtime=runtime, source=prepared['source_sample'])
            elif args.clip_id in cucumber_templates:
                from native_cucumber_template_equivalence import verify_job
                verify_job(job, runtime=runtime, number=args.clip_id)
            elif args.clip_id in potato_templates:
                from native_potato_template_equivalence import verify_job
                verify_job(job, runtime=runtime, number=args.clip_id)
            elif args.clip_id in potato_siblings:
                from native_potato_source_equivalence import verify_job
                verify_job(job, runtime=runtime, number=args.clip_id)
            else:
                from native_food_source_equivalence import validate_target
                validate_target(validate_manifest(job/'native_food_qualification.json', runtime=runtime), prepared['source_sample'])
            if result.get('physics_validation') == 'PASS':
                mechanism = audit_actual(job, out/'native_food_mechanism_audit.json', runtime)
                report['physical_quality'] = mechanism['status'] == 'PASS'
                report['evidence']['native_food_mechanism_audit'] = str(out/'native_food_mechanism_audit.json')
            else:
                mechanism = dict(status='NOT_EVALUABLE', reason='Original runaway-dynamics gate failed')
                report['physical_quality'] = False
            report['metrics'].update(source_persona=dict(status='N/A', reason='No source-persona mapping for this authored mounted-tool task'),
                native_food_mechanism=mechanism, physical_quality_scope=qualification['scope'])
        elif native_articulated:
            from native_articulated505_qualification import audit_actual, validate_manifest
            report['physical_quality'] = None
            report['metrics'].update(source_persona=dict(status='N/A', reason='No source-persona mapping for this authored mounted-probe task'),
                physical_quality_scope=qualification['physical_quality_scope'])
            if result.get('clip_id') != args.clip_id or result.get('source_sample') != prepared['source_sample']:
                raise ValueError('Native drawer final source identity differs from the prepared target')
            if args.clip_id == 505:
                validate_manifest(job/'native_articulated_qualification.json', runtime=runtime, source=prepared['source_sample'])
            else:
                from native_articulated_source_equivalence import verify_job
                verify_job(job, runtime=runtime, number=args.clip_id)
            if result.get('physics_validation') == 'PASS':
                mechanism = audit_actual(job, out/'native_articulated_mechanism_audit.json', runtime)
                report['physical_quality'] = mechanism['status'] == 'PASS'
                report['evidence']['native_articulated_mechanism_audit'] = str(out/'native_articulated_mechanism_audit.json')
            else:
                mechanism = dict(status='NOT_EVALUABLE', reason='Original runaway-dynamics gate failed')
                report['physical_quality'] = False
            report['metrics']['native_articulated_mechanism'] = mechanism
        report['metrics'].update(model_calls=integrity['model_calls'], component_family=family,
            physics_diagnostics=result.get('physics_health', result.get('physics_validity')))
        report.update(status='COMPLETED', execution_status='EXECUTED')
        report['evidence'].update(recording=str(ev), checker=str(ev/filename),
            execution_integrity=str(out/'execution_integrity.json'))
        if args.render:
            command = runtime.command([job/'scripts'/renderer, '--run', ev, '--out', out/'replay'])
            with runtime.lock():
                _call(command, job, runtime, out/'render.log', args.timeout)
            video = out/'replay/replay.mp4'
            if not video.is_file() or video.stat().st_size == 0:
                raise ValueError('Renderer produced no replay video')
            from audit_food_replay import decode_video
            decoded = decode_video(video)
            write(out/'replay_decode.json', dict(video_sha256=sha(video), decoded_frames=len(decoded['frames']),
                width=decoded['width'], height=decoded['height'], task_success_implied=False))
            report['evidence']['replay'] = str(video)
    except Exception as exc:
        log = out/'component_failure.log'
        log.write_text(traceback.format_exc())
        report.update(status='PARTIAL_REPLAY' if report.get('valid_executions') else
            'BLOCKED' if report['execution_status'] == 'NOT_RUN' else 'ERROR',
            failure_reason=f'{type(exc).__name__}: {exc}')
        report['evidence']['failure_log'] = str(log)
    return report
