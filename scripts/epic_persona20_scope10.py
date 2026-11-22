"""Close the user's original first ten EPIC episodes; no scoring or execution."""
import argparse
import copy
import json
import subprocess
from pathlib import Path

from epic_persona20_final_audit import merge_hashes, rehash, validate_row
from epic_persona20_prepare import BASE, ROOT, SELECTED, sha
from epic_persona20_score import FROZEN

IDS = (505, 506, 517, 525, 532, 549, 550, 569, 570, 579)


def selected_rows(rows):
    if [r['clip_id'] for r in rows] != list(SELECTED):
        raise ValueError('Original twenty-source order changed')
    selected = rows[:10]
    if tuple(r['clip_id'] for r in selected) != IDS:
        raise ValueError('Selected prefix differs')
    if any(r['execution_status'] != 'PENDING' or r['model_calls'] != 0 for r in rows[10:]):
        raise ValueError('An excluded source has execution activity')
    if any(r['execution_status'] != 'COMPLETED' or r['valid_executions'] != 1 or
           not isinstance(r['persona_constraints_pass'], bool) for r in selected):
        raise ValueError('Need ten valid measurable episodes; FAIL remains eligible')
    return selected


def artifact(path):
    path = Path(path).resolve()
    return {'path': str(path), 'sha256': sha(path),
            'repository_relative': str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else None}


def bind_artifacts(value, captured):
    if isinstance(value, dict):
        if isinstance(value.get('path'), str) and isinstance(value.get('sha256'), str):
            merge_hashes(captured, {value['path']: value['sha256']})
        for child in value.values():
            bind_artifacts(child, captured)
    elif isinstance(value, list):
        for child in value:
            bind_artifacts(child, captured)


def archive_files(manifest_path, runpath, clip, captured):
    manifest = json.loads(manifest_path.read_text())
    if manifest['clip_id'] != clip or Path(manifest['source_run_dir']).resolve() != runpath.parent.resolve():
        raise ValueError('Foreign archive source')
    if manifest['status'] != 'ARCHIVED' or manifest['missing_evidence']:
        raise ValueError('Original archive incomplete')
    total = 0
    for row in manifest['files']:
        stored = (manifest_path.parent / row['archive_relative']).resolve()
        if not stored.is_relative_to(manifest_path.parent.resolve()):
            raise ValueError('Archive path escapes attempt')
        merge_hashes(captured, {str(stored): row['stored_sha256']})
        if stored.stat().st_size != row['stored_bytes']:
            raise ValueError('Stored archive length differs')
        total += row['stored_bytes']
    return {'manifest': artifact(manifest_path), 'status': manifest['status'],
            'stored_files': len(manifest['files']), 'stored_bytes': total,
            'action_index_rows': len(manifest['actions_index'])}


def close(out):
    if out.exists():
        raise ValueError('Output must be fresh')
    canonical = BASE / 'sample_results.json'
    draft_path = BASE / 'execution_bindings10_prepared.json'
    ready_path = FROZEN / 'readiness.json'
    limit = BASE.parent / 'limit10_switch01/epic_plan.json'
    data = json.loads(canonical.read_text())
    selected = selected_rows(data['rows'])
    draft = json.loads(draft_path.read_text())
    if draft['selected_ids'] != list(IDS) or [r['clip_id'] for r in draft['rows']] != list(IDS):
        raise ValueError('Execution binding selection differs')
    ready = json.loads(ready_path.read_text())
    expected = {r['clip_id']: r for r in ready['rows']}
    captured = {str(p): sha(p) for p in (canonical, draft_path, ready_path, limit, Path(__file__).resolve())}
    merge_hashes(captured, ready['input_sha256'])
    bind_artifacts(draft, captured)
    original_runs = set()
    closure = []
    for summary, binding in zip(selected, draft['rows']):
        scorepath = Path(summary['result_path']); score = json.loads(scorepath.read_text())
        runpath = Path(score['source_run']); run = json.loads(runpath.read_text())
        validate_row(summary, score, run, expected[summary['clip_id']])
        if str(runpath.resolve()) in original_runs:
            raise ValueError('Duplicate episode')
        original_runs.add(str(runpath.resolve()))
        merge_hashes(captured, score['input_sha256'])
        captured[str(scorepath)] = sha(scorepath)
        merge_hashes(captured, {str(runpath): score['source_run_sha256'],
                               str(scorepath.parent / 'scorer.py'): score['scorer_sha256']})
        verification = json.loads((runpath.parent / 'job/evidence/verification.json').read_text())
        invocations = list((runpath.parent / 'job/inference').glob('*/invocation.json'))
        if len(invocations) != score['model_calls'] or len(verification['astra_decisions']) != score['model_calls']:
            raise ValueError('Invocation count differs')
        for path in invocations:
            invocation = json.loads(path.read_text())
            if invocation.get('backend') != 'codex' or invocation.get('model') != 'gpt-6-astra':
                raise ValueError('Foreign backend')
            captured[str(path)] = sha(path)
        if binding['source_binding']['query_id'] != score['source_sample_id']:
            raise ValueError('Execution binding query differs')
        if binding['private_external_persona_criterion']['sha256'] != score['criterion_sha256']:
            raise ValueError('Execution binding criterion differs')
        producer = binding['producer']
        actual_commit = subprocess.check_output(['git', '-C', producer['path'], 'rev-parse', 'HEAD'], text=True).strip()
        if actual_commit != producer['commit']:
            raise ValueError('Producer commit differs')
        binding['source_run'] = artifact(runpath)
        binding['source_score'] = artifact(scorepath)
        binding['score_status'] = score['execution_status']
        binding['future_scoring'] = {
            'entrypoint': 'scripts/epic_persona20_score.py',
            'call': 'evaluate(fresh_batch_json, clip_id, fresh_score_directory)',
            'requires_new_episode_binding': True,
            'old_score_or_run_reused': False,
            'invariants': ['source/query', 'private criterion bytes', 'public history bytes', 'producer commit', 'native qualification'],
            'allowed_new_episode_fields': ['batch/output/archive directories', 'actual run path', 'batch case name'],
            'model_scope': 'Existing scorer authenticates Codex gpt-6-astra; other model support needs explicit validator review.'}
        closure.append({'clip_id': summary['clip_id'], 'source_run': artifact(runpath),
                        'source_score': artifact(scorepath), 'archive': archive_files(Path(score['archive_manifest']), runpath, summary['clip_id'], captured)})
    rehash(captured)
    draft['status'] = 'EXACT10_VALID_MEASURABLE_COMPLETED'
    draft['parent_prepared_bindings'] = artifact(draft_path)
    draft['final_scope'] = str(out / 'sample_results.json')
    rows = copy.deepcopy(selected)
    for row in rows:
        score = json.loads(Path(row['result_path']).read_text())
        row['source_run'] = score['source_run']; row['source_run_sha256'] = score['source_run_sha256']
    summary = {'schema': 'epic_persona20.scope10.v1', 'status': 'COMPLETE_USER_LIMIT_REACHED',
               'selected_ids': list(IDS), 'rows': rows, 'selected_count': 10,
               'valid_count': 10, 'persona_scored': 10,
               'task_pass': sum(r['task_success'] is True for r in rows),
               'persona_pass': sum(r['persona_constraints_pass'] is True for r in rows),
               'physical_pass': sum(r['physical_quality'] is True for r in rows),
               'model_calls': sum(r['model_calls'] for r in rows),
               'not_run_user_cap': list(SELECTED[10:]), 'selection_rule': 'Original first ten, no outcome filtering',
               'criterion_scope': 'Exploratory source-history consistency; no stable identity or causal personalization claim',
               'original_twenty_selection_unchanged': True, 'new_model_calls': 0, 'new_simulations': 0}
    receipt = {'schema': 'epic_persona20.scope10_hash_closure.v1', 'status': 'PASS', 'rows': closure,
               'input_sha256': {k: v for k, v in captured.items() if '/attempt0001/files/' not in k},
               'all_bound_files_rehashed': len(captured),
               'stored_archive_files': sum(r['archive']['stored_files'] for r in closure),
               'stored_archive_bytes': sum(r['archive']['stored_bytes'] for r in closure),
               'archive_payload_hashes_bound_by_manifest': True,
               'historical_batch_snapshots_unchanged': True, 'new_model_calls': 0, 'new_simulations': 0}
    out.mkdir(parents=True)
    for name, value in [('sample_results.json', summary), ('execution_bindings10.json', draft), ('closure.json', receipt)]:
        with (out / name).open('x') as handle:
            json.dump(value, handle, indent=2); handle.write('\n')
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = close(args.out.resolve())
    print(json.dumps({k: v for k, v in result.items() if k != 'rows'}))
