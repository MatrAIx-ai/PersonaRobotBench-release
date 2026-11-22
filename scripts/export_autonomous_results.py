"""Export reviewed evidence as a portable, privacy-checked derivative bundle.

Original runs are read-only. Full trajectories and raw invocation commands stay
in the original evidence store. Receipt summaries explicitly retain that scope.
"""
import argparse
import hashlib
import json
import shutil
import tarfile
from pathlib import Path


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_text())


def write(p, value):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def export(matrix_path, artifact_root, checker_root, output, include_media=False):
    matrix = read(matrix_path)
    audit_path = matrix_path.with_name('matrix_evidence_audit.json')
    audit = read(audit_path)
    if audit['status'] != 'PASS' or audit['verified_episodes'] != 51 or len(matrix['episodes']) != 51:
        raise ValueError('Requires the complete audited 51-episode matrix')
    output.mkdir(parents=True, exist_ok=False)
    originals = {}

    def copy(src, relative):
        dest = output / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)
        originals[str(relative)] = digest(src)

    copy(audit_path, Path('matrix_evidence_audit.json'))
    public_matrix = {k: matrix[k] for k in ('schema_version', 'source_snapshot_sha256', 'episodes_expected', 'scope')}
    public_matrix.update(status='recorded_results', conditions=[], episodes=[])
    summary = dict(schema_version=1, source_snapshot_sha256=matrix['source_snapshot_sha256'],
                   original_matrix_sha256=digest(matrix_path), original_matrix_audit_sha256=digest(audit_path),
                   scope='One episode per condition. Privileged measured state and existing physical skills. Not multi-seed success rates.',
                   evidence_scope='Portable derivative: original audited reports and model payloads; invocation summaries are not raw receipts. Full traces and raw process logs are retained separately.',
                   model='gpt-6-astra', reasoning_effort='medium', episodes=[], by_condition={})
    for c in matrix['conditions']:
        key = c['persona'] + '_' + c['stress']
        public_matrix['conditions'].append(dict(persona=c['persona'], stress=c['stress'], batch_path='episodes/' + key))
        counts = dict(episodes=0, original=0, object_state=0, physics=0, persona=0,
                      action_recovery=0 if c['stress'] != 'none' else None,
                      complete_task_recovery=0 if c['stress'] != 'none' else None)
        summary['by_condition'][key] = counts
        for e in matrix['episodes']:
            if (e['persona'], e['stress']) != (c['persona'], c['stress']):
                continue
            src = artifact_root / e['path']
            rel = Path('episodes') / key / f"clip_{e['clip']}"
            manifest = read(src / 'manifest.json')
            evidence = read(src / 'autonomous_evidence_audit.json')
            if evidence['status'] != 'PASS':
                raise ValueError(f'Unaudited episode: {rel}')
            safe_manifest = {k: manifest[k] for k in ('clip', 'tag', 'status', 'source', 'model_calls', 'video_ready')}
            safe_manifest['video_ready'] = bool(include_media)
            safe_manifest['original_manifest_sha256'] = digest(src / 'manifest.json')
            write(output / rel / 'manifest.json', safe_manifest)
            for name in ['checker_config.json', 'checker_measurements.json', 'checker_results.json',
                         'original_checker_report.json', 'autonomy_persona_results.json', 'autonomous_events.json']:
                copy(src / 'physics' / name, rel / 'physics' / name)
            copy(src / 'autonomous_evidence_audit.json', rel / 'autonomous_evidence_audit.json')
            payloads = []
            for receipt in sorted((src / 'inference').glob('*/invocation.json')):
                invocation = read(receipt)
                ir = rel / 'inference' / receipt.parent.name
                for name in ('request.json', 'response.json', 'schema.json', 'prompt.txt'):
                    copy(receipt.parent / name, ir / name)
                selected = {k: invocation[k] for k in ['request_id', 'model', 'reasoning_effort', 'status',
                            'request_sha256', 'response_sha256', 'prompt_sha256', 'usage'] if k in invocation}
                selected.update(original_invocation_sha256=digest(receipt),
                                scope='Receipt summary; machine paths and invocation command omitted. Original retained in evidence store.')
                write(output / ir / 'receipt_summary.json', selected)
                payloads.append(str(ir))
            if len(payloads) != manifest['model_calls']:
                raise ValueError(f'Model count mismatch: {rel}')
            if include_media:
                for name in ('replay.mp4', 'contact_sheet.jpg'):
                    copy(src / 'replay' / name, rel / 'replay' / name)
            outcomes = evidence['outcomes']
            counts['episodes'] += 1
            for result, field in [('original', 'original_checker'), ('object_state', 'object_state'),
                                  ('physics', 'physical_quality'), ('persona', 'persona')]:
                counts[result] += outcomes[field] == 'PASS'
            task_quality = all(outcomes[f] == 'PASS' for f in ('original_checker', 'object_state', 'physical_quality'))
            if c['stress'] != 'none':
                counts['action_recovery'] += outcomes['recovery'] == 'PASS'
                counts['complete_task_recovery'] += task_quality and outcomes['recovery'] == 'PASS'
            summary['episodes'].append(dict(clip=e['clip'], condition=key, path=str(rel), outcomes=outcomes,
                                           model_calls=manifest['model_calls'], actions=evidence['actions'], frames=evidence['frames'],
                                           accepted_model_decisions=evidence.get('accepted_model_decisions', manifest['model_calls']),
                                           payloads=payloads, video=evidence['video']))
            pe = dict(e); pe['path'] = str(rel); pe['video_ready'] = bool(include_media)
            public_matrix['episodes'].append(pe)
    with tarfile.open(output / 'original_checker.tar.gz', 'w:gz') as archive:
        for p in sorted(checker_root.rglob('*')):
            if p.is_file() and 'docs' not in p.relative_to(checker_root).parts and '__pycache__' not in p.parts and '.pytest_cache' not in p.parts:
                if any(marker in p.read_bytes() for marker in (b'/Users/', b'/root/', b'127.0.0.1')):
                    raise ValueError('Private address in checker runtime: ' + str(p.relative_to(checker_root)))
                archive.add(p, arcname=str(p.relative_to(checker_root)), recursive=False)
    write(output / 'matrix.json', public_matrix)
    write(output / 'summary.json', summary)
    # Fail closed: exported evidence must not silently leak original machine paths.
    for p in output.rglob('*'):
        if p.is_file() and p.suffix in ('.json', '.txt', '.md', '.py'):
            text = p.read_text()
            for marker in ('/Users/', '/root/', '127.0.0.1', 'localhost:', 'ssh://'):
                if marker in text:
                    raise ValueError(f'Private address marker {marker!r} in {p.relative_to(output)}')
    write(output / 'bundle_manifest.json', dict(schema_version=1, scope=summary['evidence_scope'],
          original_artifact_hashes=originals,
          files={str(p.relative_to(output)): digest(p) for p in sorted(output.rglob('*')) if p.is_file()}))
    return summary


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--matrix', type=Path, required=True)
    p.add_argument('--artifact-root', type=Path, required=True)
    p.add_argument('--checker-root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--include-media', action='store_true')
    a = p.parse_args()
    result = export(a.matrix, a.artifact_root, a.checker_root, a.output, a.include_media)
    print(json.dumps(dict(episodes=len(result['episodes']), by_condition=result['by_condition'])))
