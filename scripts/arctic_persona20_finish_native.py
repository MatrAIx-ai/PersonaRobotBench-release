#!/usr/bin/env python3
"""Prepare exactly source456 through its own newly qualified native producer.

Only reserved406/413 can enter, after their own actual positive/negative gate.
The public interface includes immutable native joint-frame geometry.
No positive motor plans, source query pose, target persona bounds or controller
changes are exposed. Existing native action validation and scoring are reused.
"""
from __future__ import annotations
import argparse
import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import arctic_persona_pilot as common

ROOT=Path(__file__).resolve().parents[1]
PRODUCERS = {
    406: (Path('/home/haichao/code/PersonaRobotBench-arctic465-model-producer-20261113-run01'), '4aa57cab446d5718c59525b245561a9a74f13d18'),
    413: (Path('/home/haichao/code/PersonaRobotBench-arctic413-model-interface-20261114'), '4ac9b5b787ba0b3f9282fa0449b59d98534d08b2'),
}

def selected_producer(number):
    common.require(number in PRODUCERS, 'Only the two reserved scope10 sources406/413 may be prepared')
    return PRODUCERS[number]
RUNTIME=Path('/home/haichao/code/PersonaRobotBench')
PYTHON=RUNTIME/'.venv-isaac6-v2d/bin/python'
LOCK=RUNTIME/'outputs/scale100/isaac_queue.lock'
OLD_HANDOFF=common.STAGING/'validation_runs/arctic411_model_handoff_20261113_run01'


def mechanism_context(geometry):
    joints=[]
    for row in geometry['joints']:
        fields=('name','body0','body1','frame0','frame1','revolute','axis','limits_rad')
        joints.append({k:copy.deepcopy(row[k]) for k in fields if k in row})
    return {'scope':'Read-only actual robot mechanical geometry, not user preference or task-solution targets',
        'units':'metres, radians; homogeneous matrices use column vectors',
        'positive_revolute_direction':'Right-hand rotation about the specified X/Y/Z axis in joint frame0',
        'transform_equation':'world_body1 = world_body0 @ frame0 @ rotation(axis, measured_q) @ inverse(frame1); reverse this relation when traversing backwards',
        'root_body':geometry['spec']['pelvis_body'],'world_from_fixed_base':geometry['world_from_base'],
        'hand_mounts':geometry['spec']['hand_mounts'],'joint_frames':joints,
        'object_surface_geometry':geometry['object_geometry'],
        'action_semantics':'Both arms and finger joints remain independently commandable through command_joints; unspecified targets persist. The existing motor rate, joint and physical checks apply.',
        'not_provided':['positive-control motor targets','source-query motion','persona acceptance interval']}


def verify_geometry_candidate(geometry, candidate, criterion_path):
    """Reject a same-source export from a different robot placement/reset."""
    spec_path = candidate/'g1_candidate.json'
    spec = json.loads(spec_path.read_text())
    common.require(geometry['candidate_spec'] == common.artifact(spec_path),
                   'Geometry must be exported from the exact qualified candidate')
    common.require(geometry['criterion'] == common.artifact(criterion_path),
                   'Geometry criterion differs from the frozen source contract')
    scene = common.artifact(candidate/spec['scene'])
    common.require(scene['sha256'] == spec['scene_sha256'] and scene in geometry['inputs'],
                   'Geometry does not bind the qualified scene bytes')
    common.require(geometry['spec'] == {k:spec[k] for k in ('pelvis_body','hand_mounts','object_bodies')},
                   'Geometry robot/object body binding differs')
    for ref in geometry['inputs']:common.verify(ref)


def run_logged(command,cwd,env,path,timeout):
    with path.open('x') as f:
        f.write(json.dumps(command)+'\n');f.flush()
        result=subprocess.run(command,cwd=cwd,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=timeout)
    common.require(result.returncode==0,'CPU preparation failed; retained log: '+str(path))


def prepare(source_contracts,geometry_path,out,actual,number,candidate,controls):
    PRODUCER, PRODUCER_COMMIT = selected_producer(number)
    common.require(actual.resolve() == ROOT/'results/v2d_persona20/arctic'/f'source{number}_01',
                   'Use only the one canonical reserved actual path; no additional attempt directories')
    common.require(not out.exists() and not actual.exists(),'Fresh preparation and actual paths required')
    out.mkdir(parents=True)
    rows=json.loads((source_contracts/'summary.json').read_text())['rows'];row=next(r for r in rows if r['clip_id']==number)
    public_path=common.verify(row['public_input']);common.verify(row['criterion'])
    g=json.loads(geometry_path.read_text())
    common.require(g['clip_id']==number and g['query_id']==row['sample_id'],'Geometry belongs to another source')
    verify_geometry_candidate(g,candidate,common.verify(row['criterion']))
    public=json.loads(public_path.read_text());public['condition']['native_robot_geometry']=mechanism_context(g)
    public['personalized_instruction']+='\nThe condition also contains read-only native robot joint frames and positive axis conventions. These describe actuation mechanics, not additional user preferences or a prescribed grasp.'
    profile=out/'public_input.json';common.write(profile,public)
    sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
    from v2d_profile_handoff import load_public_handoff
    from persona_bridge.memory import validate_user_evidence
    from persona_bridge.profiles import normalize_profile
    from audit_arctic_inference import _check_no_answer_inputs
    load_public_handoff(profile,number,PRODUCER);validate_user_evidence(public['user_evidence']);normalize_profile(public['profile']);_check_no_answer_inputs(public)
    old=json.loads((OLD_HANDOFF/'model_plan.json').read_text())
    common.require(subprocess.check_output(['git','rev-parse','HEAD'],cwd=PRODUCER,text=True).strip()==PRODUCER_COMMIT,'Unified producer changed')
    common.require(not subprocess.check_output(['git','status','--porcelain'],cwd=PRODUCER),'Unified producer is dirty')
    cases=out/'cases.json';name=f'clip{number}_persona20'
    common.write(cases,{'cases':[{'clip_id':number,'name':name,'prepared_scene':str(candidate),
        'controls_manifest':str(controls),'profile_handoff':str(profile.resolve())}]})
    environment=dict(os.environ,PRB_ISAAC_LOCK=str(LOCK),PRB_CODEX_IDENTITY_RETRIES='0',PRB_ARCTIC_REGISTRY_B05='1',
        OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1')
    environment.pop('PRB_ISAAC_LOCK_HELD',None)
    prepare_root=out/'cpu_prepared'
    common_args=[str(PYTHON),'-B','scripts/persona_run/batch.py','--cases',str(cases.resolve()),'--staging-root',str(common.STAGING),
        '--runtime-root',str(RUNTIME),'--backend','codex','--model','gpt-6-astra','--reasoning-effort','medium',
        '--no-render','--timeout','1800','--stop-on-error']
    run_logged(common_args+['--output-root',str(prepare_root.resolve()),'--prepare-only'],PRODUCER,environment,out/'prepare.log',300)
    prepared=prepare_root/f'001_{name}';receipt=prepared/'arctic/frozen_producer.json'
    status=json.loads((prepared/'run.json').read_text());common.require(status['status']=='PREPARED','Frozen CPU prepare not complete')
    actual_args=common_args+['--output-root',str(actual.resolve()),'--archive-root',str((actual.parent/'archives').resolve()),
        '--api-id','codex','--archive-max-file-mib','512','--archive-max-decoded-mib','1024']
    dispatcher=out/'run_arctic_qualified_grab_model.py';shutil.copyfile(OLD_HANDOFF/dispatcher.name,dispatcher)
    plan={k:copy.deepcopy(v) for k,v in old.items() if k not in {'inputs','command','output_root','prepared_frozen_receipt','launcher_log','native_start_marker','historical_failures_retained'}}
    plan.update(schema_version='arctic.persona20_new_context_trial/1',producer_root=str(PRODUCER),producer_commit=PRODUCER_COMMIT,source=number,source_id=row['sample_id'],
        prepared_scene=str(candidate),controls_manifest=str(controls),output_root=str(actual.resolve()),command=actual_args,
        prepared_frozen_receipt=str(receipt.resolve()),launcher_log=str((out/'actual_batch.log').resolve()),
        native_start_marker=str((actual/f'001_{name}/arctic/physics.log').resolve()),
        scope='One new real source-bound original grab trial with source-history persona context; experimental persona scored separately; original physical criteria unchanged',
        historical_failures_retained=['All prior source attempts remain unchanged; this is the separately authorized persona20 trial'],
        additions='Read-only native axes/frames and independent measured user history; no controller/schema/checker changes',
        persona_criterion=common.artifact(source_contracts/f'clip{number}/criterion.private.json'),
        selection=common.artifact(source_contracts/'selection.json'),source_input_closure=common.artifact(source_contracts/'input_closure.json'),
        profile=common.artifact(profile),geometry=common.artifact(geometry_path),preparer=common.artifact(__file__))
    # Keep the existing immutable producer closure and add the exact prospective
    # public context, criterion, geometry and CPU preparation outputs.
    old_root=Path(old['producer_root'])
    refs={}
    permitted_changes={'scripts/arctic_grab_registry.py','scripts/arctic_frozen_route.py','tests/test_arctic_frozen_route.py'}
    for previous in old['inputs']:
        prior=Path(previous['path'])
        if not prior.is_relative_to(old_root):continue
        relative=str(prior.relative_to(old_root));replacement=common.artifact(PRODUCER/relative)
        common.require(relative in permitted_changes or previous['sha256']==replacement['sha256'],
                       'Unexpected change to the reused unified producer: '+relative)
        refs[replacement['path']]=replacement
    tracked=subprocess.check_output(['git','ls-files','-z'],cwd=PRODUCER).decode().split('\0')
    available = [n for n in tracked if n.endswith(('.py','.kit')) and (PRODUCER/n).is_file()]
    refs.update({str(PRODUCER/n):common.artifact(PRODUCER/n) for n in available})
    plan['frontend_sparse_closure'] = dict(
        required_original_executable_inputs_preserved=True,
        available_tracked_python_kit_files=len(available),
        absent_optional_tracked_files=[n for n in tracked if n.endswith(('.py','.kit')) and not (PRODUCER/n).is_file()],
        native_producer_manifest_unchanged_and_fully_verified=True,
        note='The existing immutable frontend sparse checkout is unchanged; every original required executable input above remains mandatory. Absent files cannot execute and are not presented as verified present.')
    common.require((plan['max_decisions'], plan['max_actions'], plan['max_simulation_seconds']) == (20,80,180), 'Original bounded decisions/actions/simulation budget changed')
    plan.update(max_group_rss_bytes=6*1024**3, native_active_seconds=1800, outer_active_seconds=1860, queue_seconds=3600)
    plan['outer_active_extra_scope']='60 seconds only for terminal native audit/archive; native execute independently enforces 1800 seconds'
    auditor=ROOT/'scripts'/('arctic_persona20_laptop_episode_audit.py' if number==413 else 'arctic_persona20_audit.py')
    plan['independent_auditor']=common.artifact(auditor)
    for extra in [auditor,ROOT/'scripts/arctic_persona20_archive.py',ROOT/'scripts/arctic_persona20_measure.py',ROOT/'scripts/arctic_persona_pilot.py']:
        refs[str(extra)]=common.artifact(extra)
    plan['unified_producer_reuse']='Exact406 original4aa route or exact413 explicit4ac9 cross-part route. Each own new P/F/F selects its separately verified native scene/source; no inherited outcome.'
    plan['scope10_reserved_source']=number
    plan['resource_guard_change']='Predeclared1800active/3600queue/6GiB; model requests remain20, no retry and no changes to original8 episodes.'
    for p in [cases,profile,receipt,dispatcher,Path(__file__),geometry_path,source_contracts/'selection.json',
              source_contracts/'input_closure.json',source_contracts/f'clip{number}/criterion.private.json']:
        refs[str(p.resolve())]=common.artifact(p)
    for p in prepared.rglob('*'):
        if p.is_file() and p.suffix in ('.json','.py','.kit'):refs[str(p.resolve())]=common.artifact(p)
    plan['inputs']=list(refs.values())
    for ref in plan['inputs']:common.verify(ref)
    plan_path=out/'model_plan.json';common.write(plan_path,plan)
    command=[str(PYTHON),'-B',str(dispatcher.resolve()),'--plan',str(plan_path.resolve()),'--plan-sha256',common.sha(plan_path),'--preflight-only']
    run_logged(command,PRODUCER,environment,out/'fresh_preflight.log',300)
    launch=[str(PYTHON),'-B',str(PRODUCER/'scripts/run_v2d_guarded.py'),'--out',str((out/'outer_guard').resolve()),
        '--timeout','5580','--max-rss-gib','6','--lock',str((out/'duplicate_attempt.lock').resolve()),'--cwd',str(PRODUCER),'--',*command[:-1]]
    common.write(out/'review_handoff.json',{'status':'PREPARED_NOT_LAUNCHED','plan':common.artifact(plan_path),'launch_command':launch,
        'shared_native_lock':str(LOCK),'independent_control_gate':'fresh original source-specific P/F/F recomputation',
        'new_model_calls':0,'new_simulations':0,'automatic_retries':0})
    print(json.dumps({'status':'FROZEN_SMOKE_READY','handoff':str((out/'review_handoff.json').resolve()),'plan_sha256':common.sha(plan_path)}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source-contracts',type=Path,required=True)
    p.add_argument('--geometry',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--actual',type=Path,required=True)
    p.add_argument('--number',type=int,required=True);p.add_argument('--candidate',type=Path,required=True);p.add_argument('--controls',type=Path,required=True)
    a=p.parse_args();prepare(a.source_contracts.resolve(),a.geometry.resolve(),a.out.resolve(),a.actual.resolve(),a.number,a.candidate.resolve(),a.controls.resolve())
