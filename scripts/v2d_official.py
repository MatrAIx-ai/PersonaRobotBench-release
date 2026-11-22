#!/usr/bin/env python3
"""Official V2D cohort dispatcher; reuses qualified native runners and scorers.

Inventory and score are CPU-only. A run requires an explicit fresh directory.
Each source is executed once; errors remain errors, and are never auto-retried.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
CONFIG=ROOT/'configs/persona_run/v2d_official.json'
# claude_code runs a separately committed producer that adds only that transport to a frozen one.
CLAUDE_CODE_PRODUCERS=ROOT/'configs/persona_run/v2d_claude_code_producers.json'
DEFAULT=ROOT/json.loads(CONFIG.read_bytes())['manifest']


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def path_of(record):
    p=Path(record['path'])
    return p if p.is_absolute() else ROOT/p


def check_file(record):
    p=path_of(record)
    if not p.is_file() or digest(p)!=record['sha256']:
        raise ValueError(f'Missing or changed release input: {p}')
    return p


def load_release(path=DEFAULT, clips=None):
    if Path(path).resolve()==DEFAULT.resolve():
        configuration=json.loads((ROOT/'configs/persona_run/v2d_official.json').read_bytes())
        configured=Path(configuration['manifest'])
        configured=configured if configured.is_absolute() else ROOT/configured
        if configured.resolve()!=Path(path).resolve() or digest(path)!=configuration['manifest_sha256']:
            raise ValueError('Official dataset configuration does not bind this release manifest')
    value=json.loads(Path(path).read_bytes())
    rows=value['rows'];ids=[r['clip_id'] for r in rows]
    if value.get('schema')!='v2d.official_release/1' or len(ids)!=value['sample_count'] or len(set(ids))!=len(ids):
        raise ValueError('Invalid official cohort')
    if sorted(ids)!=value['clip_ids']:
        raise ValueError('Official ID index differs from rows')
    if clips is not None:
        if not clips or len(set(clips))!=len(clips) or set(clips)-set(ids):
            raise ValueError('Select unique IDs from this official cohort')
        rows=[r for r in rows if r['clip_id'] in clips]
    return value,rows


def guards(row):
    check_file(row['public_input']);check_file(row['private_criterion'])
    for asset in row.get('mandatory_scene_guard',{}).get('assets',{}).values():check_file(asset)
    return True


def producer(row,backend='codex'):
    if '_producer_adaptation' in row:
        if backend == 'claude_code':
            raise ValueError('DeepSeek producer adaptation cannot use claude_code')
        from v2d_deepseek_adaptation import verified_producer
        return verified_producer(row, row['_producer_adaptation'])
    spec=row['producer']
    root=ROOT if spec.get('kind')=='release_checkout' else Path(spec.get('path') or spec['root'])
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip()
    if backend=='claude_code':
        claude_code_producer(row,spec,root,commit)
    elif spec.get('commit') and commit!=spec['commit']:
        raise ValueError(f"Source {row['clip_id']} requires producer {spec['commit']}, found {commit}")
    # Tracked edits in a frozen producer would invalidate its qualification.
    if spec.get('kind')!='release_checkout' and subprocess.check_output(['git','status','--porcelain','--untracked-files=no'],cwd=root,text=True).strip():
        raise ValueError(f'Frozen producer has tracked modifications: {root}')
    return root,commit


def producer_for(row,backend):
    """codex/api call producer(row) exactly as before; only claude_code selects its bound producer."""
    return producer(row,'claude_code') if backend=='claude_code' else producer(row)


def claude_code_producer(row,spec,root,commit):
    """Accept only the bound claude_code producer: a descendant of the frozen one that changes only its listed files."""
    original=spec.get('commit')
    bound=json.loads(CLAUDE_CODE_PRODUCERS.read_bytes())['producers'].get(original or '')
    if bound is None or row['dataset'] not in bound['datasets']:
        raise ValueError(f"Source {row['clip_id']}: no claude_code producer is bound to its frozen producer {original}")
    if commit!=bound['commit']:
        raise ValueError(f"Source {row['clip_id']} requires claude_code producer {bound['commit']}, found {commit}")
    if subprocess.run(['git','merge-base','--is-ancestor',original,commit],cwd=root).returncode!=0:
        raise ValueError(f'claude_code producer {commit} does not descend from the frozen producer {original}')
    changed=sorted(subprocess.check_output(['git','diff','--name-only',original,commit],cwd=root,text=True).split())
    if changed!=sorted(bound['changed_files']):
        raise ValueError('claude_code producer changes files outside its binding: '+', '.join(sorted(set(changed)^set(bound['changed_files']))))


def command_for(row,out,mode,*,runtime_root=None,staging_root=None,timeout=None,provider_config=None):
    from v2d_official_provider import resolve, batch_flags
    provider_config=provider_config or resolve()
    if provider_config['model'] == 'deepseek-flash' and '_producer_adaptation' not in row:
        raise ValueError('DeepSeek requires an explicit validated producer adaptation')
    if '_producer_adaptation' in row and provider_config['model'] != 'deepseek-flash':
        raise ValueError('Derived DeepSeek producer requires deepseek-flash')
    out=Path(out).resolve()
    binding=row['execution_binding'];ds=row['dataset']
    root,_=producer_for(row,provider_config['backend'])
    if ds=='arctic':
        # The specialized wrapper retains the exact native qualification and
        # actor guard. It must derive a new plan, never execute an old one.
        source=row['execution_binding_source']
        wrapper='arctic_official_api_run.py' if provider_config['backend']=='api' else 'arctic_official_run_v2.py'
        command=[str(binding['runtime']['python']),str(ROOT/'scripts'/wrapper),'prepare',
                     '--bindings',str(check_file(source)),'--bindings-sha256',source['sha256'],
                     '--clip-id',str(row['clip_id']),'--out',str(out/'native')]
        if provider_config['backend']=='api':
            command+=['--api-id',provider_config['api_id'],'--api-key-env',provider_config['api_key_env'],
                      '--api-base-url-env',provider_config['api_base_url_env']]
        return root,command
    runtime=runtime_root or binding.get('runtime',{}).get('root') or binding.get('execution_parameters',{}).get('runtime_root')
    staging=staging_root or binding.get('execution_parameters',{}).get('staging_root')
    from components_runtime import resolve_runtime
    python=binding.get('runtime',{}).get('python') or resolve_runtime(root).python
    command=[str(python),'-B','scripts/persona_run/batch.py','--cases',str(out/'cases.json'),
             '--output-root',str(out/'native'),*batch_flags(provider_config),'--no-render','--archive-root',str(out/'archives'),
             '--archive-max-file-mib','512','--archive-max-decoded-mib','1024',
             '--timeout',str(timeout or binding.get('active_timeout_s') or 1900)]
    if runtime:command+=['--runtime-root',str(runtime)]
    if staging:command+=['--staging-root',str(staging)]
    if mode=='prepare':command+=['--prepare-only']
    return root,command


def save(path,value):
    path=Path(path)
    with path.open('x') as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n')


def ensure_scoring_runtime(arguments, runtime_root=None):
    """Resolve the existing NumPy/USD interpreter before any actor can run."""
    from components_runtime import executable, resolve_runtime
    environment=dict(os.environ)
    if runtime_root is not None:
        environment['PRB_RUNTIME_ROOT']=str(runtime_root)
    runtime=resolve_runtime(ROOT,environment)
    selected=executable(environment.get('PRB_RUN_PYTHON',runtime.python),'PRB_RUN_PYTHON')
    # Do not resolve interpreter symlinks: the venv's pyvenv.cfg matters.
    if Path(sys.executable).absolute()!=selected.absolute():
        os.execve(str(selected),[str(selected),'-B',str(Path(__file__).resolve()),*arguments],
                  runtime.environment(ROOT,environment))
    try:
        importlib.import_module('numpy')
        importlib.import_module('pxr.Usd')
    except ImportError as exc:
        raise ValueError('Official scoring requires NumPy and USD. Set PRB_RUN_PYTHON to the existing Isaac Python; no actor was launched.') from exc


def new_episode(batch_path,clip):
    batch=json.loads(Path(batch_path).read_bytes())
    rows=[r for r in batch.get('runs',[]) if r.get('clip_id')==clip]
    if len(rows)!=1 or not rows[0].get('report'):
        raise ValueError('Expected one explicit new episode in batch ledger')
    item=rows[0];run=Path(item['report'])
    if not run.is_absolute():run=Path(batch_path).parent/run
    if not run.resolve().is_relative_to(Path(batch_path).parent.resolve()):
        raise ValueError('Batch points outside its new execution directory')
    if not item.get('report_sha256') or digest(run)!=item['report_sha256']:
        raise ValueError('Batch report hash differs from its saved episode')
    archive=(item.get('archive') or {}).get('archive_dir')
    archive=Path(archive) if archive else None
    if archive and not archive.is_absolute():archive=ROOT/archive
    return run,archive


def _persona(row,batch_path,out,run,archive):
    binding=row['execution_binding'];ds=row['dataset']
    if ds in ('gait3d','autsl','ntu120'):
        from v2d_official_persona_score import score as score_early
        persona=score_early(row,run,out/'persona',expected_run_sha256=digest(run),
                            archive_manifest=archive/'manifest.json' if archive else None,
                            expected_archive_sha256=digest(archive/'manifest.json') if archive else None)
    elif ds=='wlasl':
        from v2d_official_persona_score import score_wlasl
        persona=score_wlasl(binding,Path(batch_path),out/'persona',adaptation=row.get('_producer_adaptation'))
    elif ds in ('actionsense','epic_kitchens'):
        from persona_pilot_future_score import score as score_material
        persona=score_material(binding,Path(batch_path),out/'persona')
    else:
        recipe_root=Path(batch_path).parent.parent
        if (recipe_root/'provider_recipe.json').exists():
            from arctic_official_api_run import score as score_arctic
            # Offline scoring authenticates the saved recipe. It must not
            # require credentials or the original caller's environment.
            from arctic_official_run_v2 import checked_recipe
            recipe_path=recipe_root/'provider_recipe.json'
        else:
            from arctic_official_run_v2 import score as score_arctic,checked_recipe
            recipe_path=recipe_root/'recipe.json'
        recipe,plan=checked_recipe(recipe_path,digest(recipe_path))
        if recipe['bindings']['sha256']!=row['execution_binding_source']['sha256']:
            raise ValueError('Fresh ARCTIC recipe uses a different execution binding')
        if Path(plan['output_root']).resolve()!=Path(batch_path).parent.resolve():
            raise ValueError('Fresh ARCTIC recipe points to a different episode')
        result_path=recipe_path.parent/'result.json'
        result=json.loads(result_path.read_bytes()) if result_path.exists() else score_arctic(recipe_path,digest(recipe_path))
        if result['run']['sha256']!=digest(run) or result['clip_id']!=row['clip_id']:
            raise ValueError('ARCTIC score belongs to a different episode')
        persona=check_file(result['persona_score'])
        check_file(result['independent_review'])
        value=json.loads(persona.read_bytes())
        if value.get('run',{}).get('sha256')!=digest(run) or value.get('source_contract',{}).get('sha256')!=row['private_criterion']['sha256']:
            raise ValueError('ARCTIC score internal episode/criterion binding differs')
    return persona


def score(row,batch_path,out):
    """Score this new episode; no historical outcome or model request is reused."""
    guards(row);out=Path(out).resolve();out.mkdir(parents=True,exist_ok=False)
    ds=row['dataset'];run,archive=new_episode(batch_path,row['clip_id'])
    raw=json.loads(run.read_bytes())
    if raw.get('valid_executions')!=1:
        result=dict(clip_id=row['clip_id'],dataset=ds,status='NO_VALID_EXECUTION',valid_executions=0,
                    task_success=None,persona_constraints_pass=None,source_run_sha256=digest(run))
        save(out/'result.json',result);return result
    from v2d_task_precision import load_policy,score_archive
    policy_version=row.get('evaluation_policy',{}).get('task_version','v2d_task_precision16_v1')
    policy,policy_sha,helper=load_policy(policy_version)
    evaluation=row.get('evaluation_policy')
    if evaluation and evaluation['task_policy']['sha256']!=policy_sha:
        raise ValueError('Official row task policy changed')
    if archive is None:raise ValueError('New episode needs its immutable action archive for official task scoring')
    task=score_archive(archive,policy,helper)
    task['valid_executions']=1;task['new_model_calls_by_scorer']=0
    try:
        persona=_persona(row,batch_path,out,run,archive)
    except (OSError,ValueError,KeyError,RuntimeError,subprocess.SubprocessError) as exc:
        task.update(persona_status='UNAVAILABLE',persona_reason=str(exc),persona_constraints_pass=None,
                    persona_constraints_pass_original=None,joint_success_official=None)
        save(out/'result.json',task);return task
    if isinstance(persona,(str,Path)):
        persona_path=Path(persona);persona_value=json.loads(persona_path.read_bytes())
    else:
        persona_value=persona
        persona_path=out/'persona_result.json';save(persona_path,persona)
    recorded=persona_value.get('source_run') or persona_value.get('run')
    recorded_sha=recorded.get('sha256') if isinstance(recorded,dict) else persona_value.get('source_run_sha256')
    if persona_value.get('clip_id')!=row['clip_id'] or recorded_sha!=digest(run):
        raise ValueError('External persona result is not bound to this exact episode')
    # Every scorer authenticates the episode. Normalization must not confuse
    # standalone constraints with joint Task+Persona success.
    pvalue=persona_value.get('persona_constraints_pass')
    if type(pvalue) is not bool:
        task.update(persona_status='UNAVAILABLE',persona_reason=persona_value.get('reason') or persona_value.get('status'),
                    persona_constraints_pass=None,persona_constraints_pass_original=None,joint_success_official=None,
                    persona_external_evidence=dict(path=str(persona_path),sha256=digest(persona_path)))
        save(out/'result.json',task);return task
    task['persona_constraints_pass_original']=pvalue
    if ds in ('actionsense','arctic'):
        from calibrate_v2d_persona_release import apply_to_new_score
        calibrated=apply_to_new_score(ds,persona_value,json.loads(check_file(row['private_criterion']).read_bytes()),
                                      json.loads(check_file(row['persona_calibration']['release']).read_bytes()))
        task['persona_calibration']=calibrated
        pvalue=calibrated['persona_constraints_pass_calibrated']
    task['persona_constraints_pass_previous']=pvalue
    if evaluation and evaluation.get('persona_distance_policy'):
        from v2d_persona_distance_half import apply_score
        check_file(evaluation['persona_distance_policy'])
        revised=apply_score(ds,persona_value,json.loads(check_file(row['private_criterion']).read_bytes()),
            json.loads(check_file(row['persona_calibration']['release']).read_bytes()) if row.get('persona_calibration') else None,
            read_artifact=lambda ref: json.loads(check_file(ref).read_bytes()))
        if revised['persona_constraints_pass_previous'] is not pvalue:
            raise ValueError('Persona half-distance predecessor differs from frozen release score')
        task['persona_distance_evaluation']=revised
        task['persona_policy_version']=revised['persona_policy_version']
        pvalue=revised['persona_constraints_pass']
    if evaluation and evaluation.get('wlasl_persona_policy'):
        if ds!='wlasl' or not evaluation.get('persona_distance_policy'):
            raise ValueError('WLASL persona override requires the WLASL half-distance predecessor')
        from v2d_wlasl_persona_policy import VERSION, apply_score, load_policy
        override_ref=evaluation['wlasl_persona_policy']
        check_file(override_ref)
        override_policy,override_sha=load_policy()
        if override_policy.get('version')!=VERSION or override_sha!=override_ref['sha256']:
            raise ValueError('Official WLASL persona policy differs from the loaded policy')
        revised=apply_score(persona_value,json.loads(check_file(row['private_criterion']).read_bytes()),
            read_artifact=lambda ref: json.loads(check_file(ref).read_bytes()))
        if (revised.get('persona_policy_version')!=VERSION
                or revised.get('persona_policy_sha256')!=override_sha):
            raise ValueError('WLASL persona result policy version or hash differs')
        if revised['persona_constraints_pass_previous'] is not pvalue:
            raise ValueError('WLASL persona predecessor differs from the half-distance score')
        task['persona_constraints_pass_previous']=pvalue
        task['persona_wlasl_evaluation']=revised
        task['persona_policy_version']=revised['persona_policy_version']
        pvalue=revised['persona_constraints_pass']
    task['persona_constraints_pass']=pvalue
    task['joint_success_original']=task['task_success_original'] and task['persona_constraints_pass_original']
    task['joint_success_official']=(task['task_success'] and pvalue
                                     if type(task['task_success']) is bool and type(pvalue) is bool else None)
    task['joint_success']=task['joint_success_official']
    task['persona_external_evidence']=dict(path=str(persona_path),sha256=digest(persona_path))
    task['valid_executions']=1;task['new_model_calls_by_scorer']=0
    save(out/'result.json',task);return task


def execute(row,out,mode,**kwargs):
    guards(row)
    out=Path(out).resolve();out.mkdir(parents=True,exist_ok=False)
    save(out/'binding.json',row['execution_binding']);save(out/'official_row.json',row)
    if row['case'] is not None:save(out/'cases.json',dict(cases=[row['case']]))
    root,command=command_for(row,out,mode,**kwargs)
    save(out/'launch.json',dict(cwd=str(root),command=command,producer_commit=producer_for(row,(kwargs.get('provider_config') or {}).get('backend','codex'))[1],
                               mode=mode,automatic_retry=False,official_source_id=row['clip_id']))
    # Runtime resolution is the native repository's existing implementation.
    previous_path=list(sys.path)
    try:
        sys.path.insert(0,str(root/'scripts'))
        from components_runtime import resolve_runtime
        env=resolve_runtime(root).environment(root)
    finally:
        # Frozen producers may contain an older scorer and sparse reports.
        # Their import path is needed only while resolving the native runtime.
        sys.path[:]=previous_path
    from v2d_official_provider import environment as provider_environment,resolve as resolve_provider
    provider_config=kwargs.get('provider_config') or resolve_provider()
    env=provider_environment(provider_config,env)
    with (out/'native.log').open('w') as log:
        code=subprocess.call(command,cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT)
        if row['dataset']=='arctic' and mode=='run' and code==0:
            api=provider_config['backend']=='api'
            recipe=out/('native/provider_recipe.json' if api else 'native/recipe.json')
            wrapper='arctic_official_api_run.py' if api else 'arctic_official_run_v2.py'
            launch=[str(row['execution_binding']['runtime']['python']),str(ROOT/'scripts'/wrapper),
                    'run','--recipe',str(recipe),'--recipe-sha256',digest(recipe)]
            save(out/'actor_launch.json',dict(command=launch,recipe_sha256=digest(recipe),automatic_retry=False))
            code=subprocess.call(launch,cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT)
    guards(row)
    if mode=='prepare':
        return dict(clip_id=row['clip_id'],status='PREPARED' if code==0 else 'PREPARE_ERROR',exit_code=code)
    batch_path=out/('native/actual/batch.json' if row['dataset']=='arctic' else 'native/batch.json')
    if not batch_path.exists():
        return dict(clip_id=row['clip_id'],status='RUNNER_ERROR',exit_code=code,valid_executions=0,
                    task_success=None,persona_constraints_pass=None)
    result=score(row,batch_path,out/'score')
    result['runner_exit_code']=code
    return result


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['inventory','prepare','run','score'])
    p.add_argument('--manifest',type=Path,default=DEFAULT)
    p.add_argument('--clips',type=int,nargs='+')
    p.add_argument('--out',type=Path)
    p.add_argument('--batch',type=Path)
    p.add_argument('--runtime-root',type=Path)
    p.add_argument('--staging-root',type=Path)
    p.add_argument('--timeout',type=float)
    p.add_argument('--dry-run',action='store_true')
    p.add_argument('--stop-on-error',action='store_true')
    p.add_argument('--backend',choices=['codex','api','claude_code'],default='codex')
    p.add_argument('--model',choices=['gpt-6-astra','deepseek-flash','claude-opus-5-5'])
    p.add_argument('--reasoning-effort')
    p.add_argument('--producer-adaptation',type=Path)
    p.add_argument('--api-id')
    p.add_argument('--api-key-env')
    p.add_argument('--api-base-url-env')
    p.add_argument('--path-map',type=Path,help='Hash-checked process-local aliases for frozen absolute paths (Linux bubblewrap)')
    arguments=list(sys.argv[1:] if argv is None else argv)
    a=p.parse_args(arguments)
    if a.path_map is not None:
        from v2d_path_map import launch
        return launch(ROOT,arguments,a.path_map)
    from v2d_official_provider import resolve as resolve_provider
    provider_config=resolve_provider(backend=a.backend,api_id=a.api_id,api_key_env=a.api_key_env,
        api_base_url_env=a.api_base_url_env,require_credentials=a.mode=='run' and not a.dry_run,
        model=a.model,reasoning_effort=a.reasoning_effort)
    if a.mode in ('run','score') and not a.dry_run:
        ensure_scoring_runtime(arguments,a.runtime_root)
    release,rows=load_release(a.manifest,a.clips)
    if provider_config['model'] == 'deepseek-flash' or a.producer_adaptation is not None:
        from v2d_deepseek_adaptation import bind_rows
        rows=bind_rows(rows,a.producer_adaptation,provider_config)
    if a.mode=='score' and (len(rows)!=1 or a.batch is None):p.error('score requires one --clips ID and --batch')
    if a.mode!='inventory' and a.out is None:p.error('--out is required')
    if a.mode=='inventory' or a.dry_run:
        plans=[]
        for row in rows:
            try:
                guards(row);root,commit=producer_for(row,provider_config['backend'])
                target=(a.out or Path('FRESH_OUTPUT_ROOT')).resolve()/f"clip{row['clip_id']:04d}"
                _,command=command_for(row,target,'run' if a.mode=='inventory' else a.mode,
                                      runtime_root=a.runtime_root,staging_root=a.staging_root,timeout=a.timeout,provider_config=provider_config)
                plans.append(dict(clip_id=row['clip_id'],dataset=row['dataset'],status='BOUND_INPUTS_PRESENT',
                                  cwd=str(root),producer_commit=commit,command=command,
                                  new_execution_verified=False))
            except (OSError,ValueError,KeyError,subprocess.SubprocessError) as exc:
                plans.append(dict(clip_id=row['clip_id'],dataset=row['dataset'],status='BLOCKED',reason=str(exc)))
        print(json.dumps(dict(version=release['version'],rows=plans,new_model_calls=0,new_simulations=0),indent=2))
        return 1 if any(r['status']=='BLOCKED' for r in plans) else 0
    if a.mode=='score':
        print(json.dumps(score(rows[0],a.batch,a.out),indent=2));return 0
    a.out.mkdir(parents=True,exist_ok=False)
    results=[]
    for row in rows:
        try:result=execute(row,a.out/f"clip{row['clip_id']:04d}",a.mode,runtime_root=a.runtime_root,staging_root=a.staging_root,timeout=a.timeout,provider_config=provider_config)
        except Exception as exc:
            result=dict(clip_id=row['clip_id'],dataset=row['dataset'],status='ERROR',valid_executions=0,
                        task_success=None,persona_constraints_pass=None,error_type=type(exc).__name__,reason=str(exc))
        results.append(result)
        (a.out/'results.json').write_text(json.dumps(dict(version=release['version'],rows=results),indent=2,allow_nan=False)+'\n')
        if a.stop_on_error and result.get('status') in ('ERROR','RUNNER_ERROR','PREPARE_ERROR','NO_VALID_EXECUTION'):
            break
    attempted=len(results)
    seen={r['clip_id'] for r in results}
    for row in rows:
        if row['clip_id'] not in seen:
            results.append(dict(clip_id=row['clip_id'],dataset=row['dataset'],status='NOT_RUN',
                                valid_executions=0,task_success=None,persona_constraints_pass=None,
                                reason='Stopped after the preceding execution error'))
    (a.out/'results.json').write_text(json.dumps(dict(version=release['version'],rows=results),indent=2,allow_nan=False)+'\n')
    from build_v2d_official_release import metrics
    save(a.out/'summary.json',dict(version=release['version'],total_selected=len(rows),attempted_sources=attempted,
                                 not_run_sources=len(rows)-attempted,metrics=metrics(results),
                                 task_and_persona_are_separate=True,automatic_retry=False))
    return 1 if any(r.get('status') in ('ERROR','RUNNER_ERROR','PREPARE_ERROR') for r in results) else 0


if __name__=='__main__':raise SystemExit(main())
