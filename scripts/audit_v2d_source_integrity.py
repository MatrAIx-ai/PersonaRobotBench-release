"""Verify manifest-bound source bytes; no model, simulator or source mutation.

Hash equality establishes byte provenance, not semantic correctness, tracking
quality or a complete robot task. Missing optional/derived files are itemized,
not silently equated with corrupt original recordings.
"""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text())


@lru_cache(maxsize=None)
def digest(path, size, modified_ns):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def check_file(staging, relative, expected=None, expected_bytes=None):
    p = Path(relative)
    if p.is_absolute() or '..' in p.parts:
        return dict(path=str(p), status='INVALID_RELATIVE_PATH', expected_sha256=expected)
    path = staging / p
    if not path.is_file():
        return dict(path=str(p), status='MISSING', expected_sha256=expected)
    stat = path.stat()
    actual = digest(str(path), stat.st_size, stat.st_mtime_ns)
    status = ('HASH_MISMATCH' if expected and expected != actual else
              'SIZE_MISMATCH' if expected_bytes is not None and expected_bytes != stat.st_size else
              'EMPTY' if stat.st_size == 0 else
              'HASH_VERIFIED' if expected else 'PRESENT_NO_EXPECTED_HASH')
    return dict(path=str(p), status=status, bytes=stat.st_size, sha256=actual, expected_sha256=expected)


def audit_sample(entry, source, staging):
    dataset = entry['dataset']
    provenance = source.get('provenance', {})
    primary = source['source_file']
    expected = {r['local_path']: r for r in provenance.get('source_files', [])
                if isinstance(r, dict) and r.get('local_path')}
    primary_hash = (provenance.get('sequence_index_sha256') if dataset == 'gait3d' else
                    provenance.get('skeleton_sha256') if dataset == 'ntu120' else
                    provenance.get('sha256') if dataset in ('actionsense', 'autsl') else
                    provenance.get('video_sha256') if dataset in ('wlasl', 'epic_kitchens') else
                    expected.get(primary, {}).get('sha256'))
    paths = {primary, *(v for v in source.get('files', {}).values() if isinstance(v, str)), *expected}
    files = [check_file(staging, p, primary_hash if p == primary else expected.get(p, {}).get('sha256'),
                        expected.get(p, {}).get('bytes')) for p in sorted(paths)]
    identity = (str(entry['sample_id']) == str(source['sample_id'])
                and str(entry['user_id']) == str(source['user_id']) and entry['action'] == source['action'])
    result = dict(clip_id=entry['number'], dataset=dataset, sample_id=source['sample_id'], user_id=source['user_id'],
                  identity_action_binding=identity, primary_source=next(r for r in files if r['path'] == primary),
                  files=files, source_decode_status='NOT_TESTED_BY_HASH_AUDIT',
                  task_data_complete=None, model_success_used=False)
    if dataset == 'gait3d' and result['primary_source']['status'] == 'HASH_VERIFIED':
        index = read(staging / primary)
        frames = index.get('frames', [])
        child_checks = [check_file(staging, str(Path(primary).parent / f['file']), f.get('sha256'), f.get('bytes'))
                        for f in frames]
        result['indexed_motion'] = dict(frame_count=len(frames), expected_frames=index.get('expected_frames'),
            identity_match=str(index.get('user_id')) == str(source['user_id']),
            unique_paths=len({r['path'] for r in child_checks}) == len(child_checks),
            status_counts=dict(Counter(r['status'] for r in child_checks)),
            problems=[r for r in child_checks if r['status'] != 'HASH_VERIFIED'],
            schema_and_finite_motion_validation='NOT_TESTED')
    result['artifact_problems'] = [r for r in files if r['status'] not in ('HASH_VERIFIED', 'PRESENT_NO_EXPECTED_HASH')]
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--staging-root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    entries = read(args.root / 'motion_player/index.json')['samples']
    if len(entries) != 700 or {r['number'] for r in entries} != set(range(1, 701)):
        raise ValueError('Expected the complete immutable 700-ID source catalog')
    manifests = {d: {s['sample_id']: s for s in read(args.root / f'manifests/{d}.json')['samples']}
                 for d in {r['dataset'] for r in entries}}
    rows = [audit_sample(e, manifests[e['dataset']][e['sample_id']], args.staging_root) for e in entries]
    result = dict(schema='v2d_source_integrity.v1', audited_at=datetime.now(timezone.utc).isoformat(),
        source_count=len(rows), staging_root=str(args.staging_root),
        primary_status_counts=dict(Counter(r['primary_source']['status'] for r in rows)),
        samples_with_declared_artifact_problems=sum(bool(r['artifact_problems']) for r in rows),
        scope='Manifest/identity/byte provenance only; no source decoding or robot task completeness inferred',
        model_calls=0, physics_runs=0, rows=rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k != 'rows'}, indent=2))


if __name__ == '__main__':
    main()
