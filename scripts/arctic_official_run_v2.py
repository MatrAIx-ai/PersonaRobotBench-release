"""Version2 fresh ARCTIC entry: explicit laptop binding and1800s active budget.

This is a future-use adapter for already qualified producers. CPU preparation
never starts Isaac or a model. An explicit run command starts exactly one new
episode; an existing output or failed attempt is never retried. Original native
task/physics remain in run.json; the developmental persona sidecar is separate.
"""
import argparse
import copy
import json
import os
from pathlib import Path
import shutil
import subprocess

import arctic_persona_pilot as common

ROOT = Path(__file__).resolve().parents[1]
PYTHON = '/home/haichao/code/PersonaRobotBench/.venv-isaac6-v2d/bin/python'
SCRIPTS = ROOT/'scripts'


def replace_option(command, flag, value):
    result = list(command)
    common.require(result.count(flag) == 1, 'Missing/duplicate command option: '+flag)
    result[result.index(flag)+1] = str(value)
    return result


def environment():
    result = dict(os.environ, PRB_CODEX_IDENTITY_RETRIES='0', PRB_ARCTIC_REGISTRY_B05='1',
                  OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                  PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1')
    result.pop('PRB_ISAAC_LOCK_HELD', None)
    return result


def call(command, cwd, log, timeout):
    with log.open('x') as stream:
        stream.write(json.dumps(command)+'\n');stream.flush()
        result = subprocess.run(command, cwd=cwd, env=environment(), stdin=subprocess.DEVNULL,
                                stdout=stream, stderr=subprocess.STDOUT, timeout=timeout)
    common.require(result.returncode == 0, 'Command failed; original attempt retained: '+str(log))


def prepare(bindings_path, expected, clip, output):
    common.require(common.sha(bindings_path) == expected, 'Execution bindings changed')
    bindings = json.loads(bindings_path.read_text())
    matches = [r for r in bindings['rows'] if r['clip_id'] == clip]
    common.require(len(matches) == 1, 'Source is not uniquely selected')
    row = matches[0]
    common.require(row.get('model_producer') and row.get('model_plan') and row.get('controls_manifest'),
                   'Source has no own qualified model route; no fallback to another source')
    old_plan_path = common.verify(row['model_plan'])
    old = json.loads(old_plan_path.read_text())
    if clip == 413:
        common.require(row['model_producer']['commit'] == '4ac9b5b787ba0b3f9282fa0449b59d98534d08b2'
                       and row['native_producer']['commit'] == '208d70f8efc18366d4c17597027f3c98f14dad71',
                       'Source413 must use its explicit own qualified cross-part route')
    common.require(old['source'] == clip and old['producer_commit'] == row['model_producer']['commit'],
                   'Source/producer differs from exact execution binding')
    producer = Path(old['producer_root'])
    common.require(subprocess.check_output(['git','rev-parse','HEAD'], cwd=producer, text=True).strip()
                   == old['producer_commit'], 'Frozen model producer changed')
    common.require(not subprocess.check_output(['git','status','--porcelain'], cwd=producer),
                   'Frozen model producer is dirty')
    for key in ('profile', 'geometry', 'persona_criterion', 'selection', 'source_input_closure'):
        common.verify(old[key])
    common.require(row['profile_handoff'] == old['profile'] and row['criterion'] == old['persona_criterion'],
                   'Public/private source binding differs')
    candidate = Path(old['prepared_scene'])
    common.require(not output.exists(), 'Fresh recipe directory required')
    output.mkdir(parents=True)
    # Source411 used the earlier geometry schema. Re-export the same qualified
    # scene with explicit source/criterion binding; reject any mechanical change.
    from arctic_persona20_measure import export_geometry
    from arctic_persona20_archive import verify_geometry
    from arctic_persona20_native456 import verify_geometry_candidate
    geometry_path = output/'native_geometry.json'
    geometry = export_geometry(common.verify(old['persona_criterion']), candidate, geometry_path)
    verify_geometry(old['geometry'], common.artifact(geometry_path))
    verify_geometry_candidate(geometry, candidate, common.verify(old['persona_criterion']))
    profile = output/'public_input.json';shutil.copyfile(common.verify(old['profile']), profile)
    cases = output/'cases.json';name = f'clip{clip}_official_fresh'
    common.write(cases, dict(cases=[dict(clip_id=clip, name=name, prepared_scene=old['prepared_scene'],
        controls_manifest=old['controls_manifest'], profile_handoff=str(profile))]))
    prepared = output/'cpu_prepared';actual = output/'actual';archives = output/'archives'
    prepare_command = replace_option(row['prepare_command'], '--cases', cases)
    prepare_command = replace_option(prepare_command, '--output-root', prepared)
    common.require('--prepare-only' in prepare_command, 'CPU preparation must not launch a trial')
    call(prepare_command, producer, output/'prepare.log', 300)
    prepared_job = prepared/f'001_{name}'
    status = json.loads((prepared_job/'run.json').read_text())
    common.require(status['status'] == 'PREPARED', 'Own native control/source preflight failed')
    native_receipt = prepared_job/'arctic/frozen_producer.json'
    frozen = json.loads(native_receipt.read_text())
    common.require(frozen['producer_commit'] == row['native_producer']['commit']
                   and frozen['manifest'] == row['runtime_manifest'], 'Native producer/runtime changed')
    actor = replace_option(old['command'], '--cases', cases)
    actor = replace_option(actor, '--output-root', actual)
    actor = replace_option(actor, '--archive-root', archives)
    actor = replace_option(actor, '--timeout', 1800)
    dispatcher_source = old_plan_path.parent/'run_arctic_qualified_grab_model.py'
    expected_dispatcher = next(r for r in old['inputs'] if r['path'] == str(dispatcher_source))
    common.verify(expected_dispatcher)
    dispatcher = output/dispatcher_source.name;shutil.copyfile(dispatcher_source, dispatcher)
    plan = copy.deepcopy(old)
    plan.update(schema_version='arctic.official_fresh_episode/2', output_root=str(actual), command=actor,
        prepared_frozen_receipt=str(native_receipt), launcher_log=str(output/'actual_batch.log'),
        native_start_marker=str(actual/f'001_{name}/arctic/physics.log'), profile=common.artifact(profile),
        geometry=common.artifact(geometry_path), max_group_rss_bytes=6*1024**3,
        native_active_seconds=1800, outer_active_seconds=1860, queue_seconds=3600,
        outer_active_extra_scope='60 seconds only for terminal native audit/archive; native execute independently enforces 1800 seconds',
        scope='One fresh original source grab, own frozen native controls, original task/physics and separately scored frozen developmental persona.',
        original_attempts_reused=False, previous_model_score_used=False,
        resource_guard_change='6GiB group limit, same shared GPU lock; prospective1800active/3600queue; max20decisions unchanged; no semantic/physics change.')
    refs = {r['path']:r for r in old['inputs'] if Path(r['path']).is_relative_to(producer)}
    for ref in (old['geometry'], old['persona_criterion'], old['selection'], old['source_input_closure']):
        refs[ref['path']] = ref
    audit_file = SCRIPTS/('arctic_persona20_laptop_episode_audit.py' if clip == 413 else 'arctic_persona20_audit.py')
    plan['independent_auditor'] = common.artifact(audit_file)
    code = [Path(__file__), SCRIPTS/'arctic_persona20_archive.py', SCRIPTS/'arctic_persona20_measure.py',
            audit_file, SCRIPTS/'arctic_persona_pilot.py']
    if clip == 413:
        # Retain the exact original checker closure under a separate archive
        # view; the historical generic archive classifier misses this route.
        code += [SCRIPTS/('arctic_persona20_laptop_'+name+'.py')
                 for name in ('complete', 'retention', 'storage', 'episode_audit_v2')]
        plan['checker_retention_mode'] = 'arctic.laptop_checker_retention/1'
    for path in [bindings_path, cases, profile, geometry_path, native_receipt, dispatcher, *code,
                 *[p for p in prepared_job.rglob('*') if p.is_file() and p.suffix in ('.json','.py','.kit')]]:
        refs[str(path)] = common.artifact(path)
    plan['inputs'] = list(refs.values())
    for ref in plan['inputs']:common.verify(ref)
    plan_path = output/'model_plan.json';common.write(plan_path, plan)
    inner = [PYTHON, '-B', str(dispatcher), '--plan', str(plan_path), '--plan-sha256', common.sha(plan_path)]
    call(inner+['--preflight-only'], producer, output/'fresh_preflight.log', 300)
    launch = [PYTHON, '-B', str(producer/'scripts/run_v2d_guarded.py'), '--out', str(output/'outer_guard'),
        '--timeout', '5580', '--max-rss-gib', '6', '--lock', str(output/'duplicate_attempt.lock'),
        '--cwd', str(producer), '--', *inner]
    recipe = dict(schema='arctic.official_fresh_recipe/2', status='CPU_PREPARED_NO_ACTOR', clip_id=clip,
        bindings=common.artifact(bindings_path), plan=common.artifact(plan_path), prepare_command=prepare_command,
        actor_guard_command=launch, code=[common.artifact(p) for p in code], new_model_calls=0, new_simulations=0,
        previous_model_score_used=False, automatic_retry=False,
        scorer_scope='Original frozen developmental ratio criterion. Any later public global tolerance calibration is a separate versioned offline step, never a native task/physical change.')
    common.write(output/'recipe.json', recipe)
    return recipe


def checked_recipe(path, expected):
    common.require(common.sha(path) == expected, 'Fresh recipe changed')
    recipe = json.loads(path.read_text())
    common.require(recipe['schema'] == 'arctic.official_fresh_recipe/2', 'Unknown recipe')
    for ref in recipe['code']:common.verify(ref)
    plan = json.loads(common.verify(recipe['plan']).read_text())
    for ref in plan['inputs']:common.verify(ref)
    return recipe, plan


def score(path, expected):
    recipe, plan = checked_recipe(path, expected)
    actual = Path(plan['output_root']);batch = json.loads((actual/'batch.json').read_text())
    common.require(len(batch['runs']) == 1 and batch['runs'][0]['clip_id'] == recipe['clip_id'],
                   'Fresh batch has a foreign or duplicate episode')
    row = batch['runs'][0];run = Path(row['run_dir'])/'run.json'
    common.require(run.resolve().is_relative_to(actual.resolve()), 'Fresh run escaped its planned output')
    native = json.loads(run.read_text())
    common.require(native['status'] == 'COMPLETED' and native['valid_executions'] == 1,
                   'Fresh episode invalid; preserve original ERROR, do not score it as FAIL')
    # Reuse the public CLI so all original/stored and same-episode hash checks
    # remain in the existing immutable archive helper.
    if recipe['clip_id'] == 413:
        helper = SCRIPTS/'arctic_persona20_laptop_complete.py'
        pinned = [ref for ref in plan['inputs'] if Path(ref['path']).resolve() == helper.resolve()]
        common.require(len(pinned) == 1, 'Source413 checker-retention closure must be pinned before execution')
        common.verify(pinned[0])
        closure = actual/'checker_retention_closure01'
        call([PYTHON,'-B',str(helper),'--plan',recipe['plan']['path'],
              '--plan-sha256',recipe['plan']['sha256'],'--out',str(closure),
              '--score-name','persona_score01'], ROOT, path.parent/'checker_retention.log', 1800)
        value = json.loads((closure/'result.json').read_text())
        common.require(value['status'] == 'VALID_ACTUAL_AND_OFFLINE_SCORE_CLOSED'
                       and value['run'] == common.artifact(run), 'Foreign or incomplete source413 CPU closure')
        result = dict(status='FRESH_EPISODE_AND_PERSONA_CLOSED', clip_id=413,
            run=common.artifact(run), persona_score=common.artifact(actual/'persona_score01/summary.json'),
            independent_review=common.artifact(actual/'independent_native_review01.json'),
            checker_retention=common.artifact(closure/'result.json'),
            previous_score_used=False, original_run_modified=False)
        common.write(path.parent/'result.json', result)
        return result
    archive = Path(row['archive']['manifest_path']);supplement = actual/'criterion_supplement01/manifest.json'
    call([PYTHON,'-B',str(SCRIPTS/'arctic_persona20_archive.py'),'--plan',recipe['plan']['path'],
          '--archive',str(archive),'--geometry',plan['geometry']['path'],'--out',str(supplement.parent)],
         ROOT, path.parent/'supplement.log', 300)
    call([PYTHON,'-B',str(SCRIPTS/'arctic_persona20_measure.py'),'score','--criterion',plan['persona_criterion']['path'],
          '--geometry',plan['geometry']['path'],'--run',str(run),'--archive',str(archive),'--supplement',str(supplement),
          '--out',str(actual/'persona_score01')], ROOT, path.parent/'score.log', 300)
    call([PYTHON,'-B',str(common.verify(plan['independent_auditor'])),'--plan',recipe['plan']['path'],
          '--plan-sha256',recipe['plan']['sha256'],'--supplement',str(supplement),
          '--out',str(actual/'independent_native_review01.json')], ROOT, path.parent/'audit.log', 300)
    result = dict(status='FRESH_EPISODE_AND_PERSONA_CLOSED', clip_id=recipe['clip_id'],
        run=common.artifact(run), persona_score=common.artifact(actual/'persona_score01/summary.json'),
        independent_review=common.artifact(actual/'independent_native_review01.json'),
        previous_score_used=False, original_run_modified=False)
    common.write(path.parent/'result.json', result)
    return result


def run(path, expected):
    recipe, plan = checked_recipe(path, expected)
    common.require(not Path(plan['output_root']).exists(), 'Attempt already exists; no automatic retry')
    with (path.parent/'run_started.json').open('x') as stream:
        json.dump(dict(recipe=common.artifact(path), one_fresh_attempt=True), stream)
    common.write(path.parent/'launch_receipt.json', dict(plan=recipe['plan'],
        recipe=common.artifact(path), command=recipe['actor_guard_command'], one_fresh_attempt=True))
    call(recipe['actor_guard_command'], plan['producer_root'], path.parent/'actor_guard.log', 5640)
    return score(path, expected)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__);sub = p.add_subparsers(dest='command', required=True)
    a = sub.add_parser('prepare');a.add_argument('--bindings',type=Path,required=True);a.add_argument('--bindings-sha256',required=True)
    a.add_argument('--clip-id',type=int,required=True);a.add_argument('--out',type=Path,required=True)
    for name in ('run','score'):
        a=sub.add_parser(name);a.add_argument('--recipe',type=Path,required=True);a.add_argument('--recipe-sha256',required=True)
    a=p.parse_args()
    value = prepare(a.bindings.resolve(), a.bindings_sha256, a.clip_id, a.out.resolve()) if a.command=='prepare' else (
        run(a.recipe.resolve(),a.recipe_sha256) if a.command=='run' else score(a.recipe.resolve(),a.recipe_sha256))
    print(json.dumps({k:v for k,v in value.items() if k not in ('actor_guard_command','code','prepare_command')}))
