"""Export exact existing execution bindings; never launch or infer readiness."""
from datetime import datetime, timezone
import argparse
import json
from pathlib import Path
import subprocess
import arctic_persona_pilot as common
import arctic_persona20_scope10 as scope

ROOT = Path(__file__).resolve().parents[1]
STAGING = Path('/home/haichao/code/persona_pilot_staging/validation_runs/arctic_persona20_20261114')
REPORT = ROOT / 'reports/v2d_persona20_20261114/arctic'
PYTHON = '/home/haichao/code/PersonaRobotBench/.venv-isaac6-v2d/bin/python'


def export(out):
    common.require(not out.exists(), 'Fresh binding export required')
    rows, producers = [], {}

    def producer(root, commit):
        actual = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip()
        common.require(actual == commit, 'Producer revision changed')
        if commit not in producers:
            refs = subprocess.check_output(['git', 'for-each-ref', '--contains', commit,
                '--format=%(refname)', 'refs/heads/', 'refs/remotes/origin/'], cwd=ROOT, text=True).splitlines()
            producers[commit] = dict(root=str(root), commit=commit, local_refs_containing_commit=refs,
                remote_reachability='LOCALLY_RECORDED_REMOTE_REF' if any(
                    r.startswith('refs/remotes/origin/') for r in refs) else 'REQUIRES_PARENT_PUSH_OR_REMOTE_VERIFICATION')
        return producers[commit]

    for n in scope.SELECTED:
        row = dict(clip_id=n, dataset='arctic',
            criterion=common.artifact(REPORT/f'source_contracts01/clip{n}/criterion.private.json'),
            source_public_context=common.artifact(REPORT/f'source_contracts01/clip{n}/public_input.json'),
            automatic_retry=False)
        if n in scope.FUTURE:
            controls = STAGING / ('source406_controls05' if n == 406 else 'source413_cross_controls01')
            package = json.loads((controls/'package.json').read_text())
            manifest = json.loads(common.verify(package['producer_manifest']).read_text())
            row.update(status='AWAITING_OWN_CONTROLS' if n == 406 else 'AWAITING_OWN_CONTROLS_AND_MODEL_ADAPTER',
                native_producer=producer(Path(manifest['producer_root']), manifest['producer_commit']),
                model_producer=None, profile_handoff=None, actor_contract=None,
                prepared_scene=package['scene'], candidate_spec=package['candidate_spec'],
                control_package=common.artifact(controls/'package.json'), controls_manifest=None,
                prospective_controls_manifest=str(controls/'native_controls_run01/controls_manifest.json'),
                runtime_manifest=package['producer_manifest'], runtime=manifest['runtime'],
                runtime_files=manifest['runtime_files'], prepare_command=None, actor_command=None,
                scorer_command=None, reason='Own fresh P/F/F is mandatory. No actor plan exists. '
                    'Future actor must use arctic_persona20_scope10.py; no outcome inferred.')
            rows.append(row)
            continue
        directory = STAGING / ('smoke411_prepare01' if n == 411 else f'source{n}_prepare01')
        plan_path = directory/'model_plan.json'
        plan = json.loads(plan_path.read_text())
        frozen_path = Path(plan['prepared_frozen_receipt'])
        frozen = json.loads(frozen_path.read_text())
        manifest = json.loads(common.verify(frozen['manifest']).read_text())
        launch = json.loads((directory/'launch_receipt.json').read_text())
        actual = Path(plan['output_root'])
        batch_path = actual/'batch.json'
        run = archive = None
        if batch_path.exists():
            batch = json.loads(batch_path.read_text())
            common.require(len(batch['runs']) <= 1, 'Unexpected multi-run source')
            if batch['runs']:
                run = Path(batch['runs'][0]['run_dir'])/'run.json'
                archived = batch['runs'][0].get('archive')
                if archived and archived.get('manifest_path'):
                    archive = Path(archived['manifest_path'])
        if run is None:
            found = list(actual.glob('*/run.json'))
            run = found[0] if len(found) == 1 else None
        contract = frozen_path.parent/'job/contract.json'
        live_contracts = list(actual.glob('*/arctic/job/contract.json'))
        if len(live_contracts) == 1:
            contract = live_contracts[0]
        prepare_command = json.loads((directory/'prepare.log').read_text().splitlines()[0])
        score = actual/'persona_experimental_score01/summary.json'
        supplement = actual/'criterion_supplement01/manifest.json'
        scorer_command = None
        if n == 416:
            score = ROOT/'results/v2d_persona20/arctic/source416_postexecution_recovery02/summary.json'
            scorer_command = [PYTHON, '-B', str(ROOT/'scripts/arctic_persona20_recover.py'),
                '--plan', str(plan_path), '--plan-sha256', common.sha(plan_path),
                '--out', '<FRESH_RECOVERY_OUTPUT_DIR>']
        elif run and archive and supplement.exists():
            scorer_command = [PYTHON, '-B', str(ROOT/'scripts/arctic_persona20_measure.py'), 'score',
                '--criterion', plan['persona_criterion']['path'], '--geometry', plan['geometry']['path'],
                '--run', str(run), '--archive', str(archive), '--supplement', str(supplement),
                '--out', '<FRESH_OFFLINE_SCORE_OUTPUT_DIR>']
        row.update(status='SCORED' if score.exists() else 'IN_FLIGHT',
            model_plan=common.artifact(plan_path),
            model_producer=producer(Path(plan['producer_root']), plan['producer_commit']),
            native_producer=producer(Path(frozen['producer_root']), frozen['producer_commit']),
            frozen_preparation=common.artifact(frozen_path), profile_handoff=plan['profile'],
            actor_contract=common.artifact(contract) if contract.exists() else None,
            prepared_scene=common.artifact(Path(plan['prepared_scene'])/'initial.usda'),
            candidate_spec=common.artifact(Path(plan['prepared_scene'])/'g1_candidate.json'),
            controls_manifest=common.artifact(plan['controls_manifest']), control_package=frozen['package'],
            runtime_manifest=frozen['manifest'], runtime=manifest['runtime'], runtime_files=manifest['runtime_files'],
            native_source_binding=frozen['current_exact_source'],
            native_quality_contract_sha256=frozen['current_quality_contract_sha256'], geometry=plan['geometry'],
            prepare_command=prepare_command, prepare_command_cwd=plan['producer_root'],
            actor_batch_command=plan['command'], actor_guard_command=launch['command'],
            actor_launch_receipt=common.artifact(directory/'launch_receipt.json'),
            existing_actor_must_not_be_relaunched=True, scorer_command=scorer_command,
            scorer_command_semantics='CPU reproduction from same retained source/actual; fresh output required. '
                'Not a claim that this exact reproduction argv was historically invoked.',
            score=common.artifact(score) if score.exists() else None,
            run=common.artifact(run) if run and run.exists() else None,
            archive=common.artifact(archive) if archive and archive.exists() else None)
        for ref in (row['criterion'], row['profile_handoff'], row['geometry']):
            common.verify(ref)
        rows.append(row)
    value = dict(schema='arctic.execution_bindings10/1', created_at_utc=datetime.now(timezone.utc).isoformat(),
        scope=common.artifact(REPORT/'scope10_01/manifest.json'), rows=rows,
        producer_revisions=list(producers.values()), old_error_ids_audit_only=[412, 448],
        no_actors_launched_by_this_export=True, global_registry_readiness_claimed=False,
        remaining_route_work='406 requires own controls.413 requires own cross-part controls and explicit '
            'model adapter; do not route its new native producer through unchanged same-part actor code.')
    common.write(out, value)
    print(json.dumps(dict(output=common.artifact(out), rows=len(rows),
                         producers=list(producers))))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    export(a.out.resolve())
