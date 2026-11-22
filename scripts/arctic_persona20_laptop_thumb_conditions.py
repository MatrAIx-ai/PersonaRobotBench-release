"""One source413 finite-bottom-face thumb correction, original v2 mechanics.

Only native motor targets for the five thumb joints may change. The existing
failed scene/reset/contact contract and all numeric criteria are preserved.
This creates fresh auxiliary jobs, never a model or inferred qualification.
"""
import argparse
import copy
import json
from pathlib import Path
import subprocess
import sys

PRODUCER = Path('/home/haichao/code/PersonaRobotBench-arctic-laptop-cross-part-v2-producer-20261114')
COMMIT = 'd3c0ac0a8e41a1d7eb5e97790c02e838ab6ff335'
OLD = Path('/home/haichao/code/persona_pilot_staging/validation_runs/arctic_persona20_20261114/source413_cross_controls01')
THUMB = {'right_thumb_CMC_FE','right_thumb_CMC_AA','right_thumb_MCP_FE','right_thumb_MCP_AA','right_thumb_IP'}


def require(value, message):
    if not value: raise ValueError(message)


def validate_delta(original, changed, targets):
    require(set(targets) == THUMB, 'Exactly five native thumb targets required')
    expected = copy.deepcopy(original)
    expected.pop('declared_action_time_s', None)
    for step in expected['steps']: step['joint_targets_rad'].update(targets)
    require(changed == expected, 'Only fixed thumb targets may change; timing/other joints remain original')


def prepare(proof_path, out):
    require(not out.exists(), 'Fresh source413 control conditions required')
    require(subprocess.check_output(['git','rev-parse','HEAD'],cwd=PRODUCER,text=True).strip()==COMMIT
            and not subprocess.check_output(['git','status','--porcelain'],cwd=PRODUCER), 'Native producer changed')
    sys.path.insert(0,str(PRODUCER/'scripts'))
    import arctic_g1_grasp_run as worker
    import prepare_arctic_g1_candidate as base
    import arctic_persona20_laptop_cross_part as cross
    import prepare_arctic_frozen_controls as controls
    proof=json.loads(proof_path.read_text())
    require(proof['source_clip_id']==413 and proof['status']=='CPU_SCREEN_COMPLETE_AWAITING_BOUNDARY_REVIEW',
            'Expected the single exact source413 finite-face CPU candidate')
    for ref in [*proof['inputs'], *proof['artifacts'], proof['fit']]:
        require(base.artifact(ref['path'])==ref, 'CPU input changed: '+ref['path'])
    require(not proof['initial_overlaps'] and not proof['outside_approach_overlaps']
        and not proof['table_or_nonhand_path_overlaps'] and proof['wrong_action_overlap_count']==0,
        'Initial, outside, wrong-action and nonhand/table paths must remain clear')
    require(proof['robot_colliders']==88 and proof['positive_samples']==123 and proof['wrong_samples']==41
        and proof['measured_pose_envelope_rows']==781, 'CPU measurement/path closure changed')
    package=controls.verify_package(OLD/'package.json',base.artifact(OLD/'package.json')['sha256'])
    fit=json.loads(Path(proof['fit']['path']).read_text());targets=fit['thumb_joint_targets_rad']
    require(fit['geometry_preload_m']==.0005 and fit['source_clip_id']==413,
            'Original preload/source changed')
    plans={}
    for mode in ('positive','wrong_action'):
        original=json.loads((OLD/(mode+'_job')/'job.json').read_text())
        path=proof_path.parent/(mode+'_motor_plan.json')
        changed=json.loads(path.read_text());validate_delta(original['motor_plan'],changed,targets)
        plans[mode]=path
    candidate=Path(package['candidate']);spec=base.preflight(candidate)
    require(spec['number']==413 and base.artifact(candidate/'g1_candidate.json')==package['candidate_spec']
        and base.artifact(candidate/spec['scene'])==package['scene'], 'Original scene or source changed')
    out.mkdir(parents=True)
    refs=[]
    fields=('number','mode','candidate_spec','sensors','reset_state','initial_settle_s','final_hold_s',
            'motor_interpolation','clock','model_calls_allowed','source_persona_outcome',
            'original_numeric_task_thresholds_changed','cross_part_laptop_v2')
    for mode in ('positive','no_action','wrong_action'):
        fresh=worker.prepare(candidate,out/mode,mode=mode,motor_plan=plans.get(mode),
            selected='right_index_elastomer',opposing='right_thumb_elastomer',part='top',cross_part_laptop_v2=True)
        prior=json.loads((OLD/(mode+'_job')/'job.json').read_text())
        for field in fields:require(fresh.get(field)==prior.get(field), 'Native condition changed: '+field)
        cross.validate_binding(cross.binding_from_spec(fresh['sensors']))
        refs.append(dict(job=str(out/mode)))
    base.save(out/'source_control_conditions.json',refs)
    result=dict(status='FRESH_SINGLE_THUMB_CORRECTION_CONDITIONS_NO_EXECUTION',source=413,
        cpu_proof=base.artifact(proof_path),previous_failed_package=base.artifact(OLD/'package.json'),
        candidate_spec=package['candidate_spec'],scene=package['scene'],producer_commit=COMMIT,
        only_change='Same five thumb targets substituted in the original 4/4/3s positive and original wrong action.',
        same_scene_reset_source_materials_drives_sensor_pairs_and_numeric_criteria=True,
        original_preload_m=.0005,orientation_author_preference_met=proof['original_fit_orientation_preference_met'],
        orientation_residual_rad=proof['fit_normal_error_rad'],envelope_summary=proof['envelope_summary'],
        limitations=proof['limitations'],native_qualification=False,model_calls=0,new_simulations=0,
        physical_quality_requires_actual_fixed_skin_forces=True,controls=refs,code=base.artifact(__file__))
    base.save(out/'conditions_proof.json',result)
    print(json.dumps(dict(status=result['status'],proof=base.artifact(out/'conditions_proof.json'))))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cpu-proof',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();prepare(a.cpu_proof.resolve(),a.out.resolve())
