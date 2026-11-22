"""Lossless CPU storage view for the fixed source413 checker-retention archive.

Only gzip_added storage is converted to the exact original source bytes. Native
gzip traces, checker code, outcomes and all original archives stay unchanged.
"""
from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import io
import json
from pathlib import Path
import shutil
import tempfile
import types

RETENTION_SHA256 = 'b5d60dc1d8c7189a6d7f04f4eec65298c5b97c44bd0243a559101824fc0b8f07'
SCHEMA = 'arctic.laptop_lossless_storage_view/1'
MAX_STORED = 512 * 1024 ** 2
MAX_DECODED = 1024 ** 3


def require(value, message):
    if not value:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def artifact(path):
    p = Path(path).resolve()
    return dict(path=str(p), bytes=p.stat().st_size, sha256=sha(p))


def capture(path, expected=None):
    p = Path(path).resolve()
    require(p.stat().st_size <= MAX_STORED, 'Oversized stored input')
    data = p.read_bytes()
    ref = dict(path=str(p), bytes=len(data), sha256=digest(data))
    if expected is not None:
        require(ref == expected, 'Captured input changed')
    return data, ref


def child(root, relative):
    p = Path(relative)
    require(not p.is_absolute() and p.parts and '..' not in p.parts, 'Unsafe storage path')
    result = Path(root) / p
    require(result.resolve().is_relative_to(Path(root).resolve()), 'Storage path escapes its view')
    return result


def bound_retention():
    path = Path(__file__).with_name('arctic_persona20_laptop_retention.py').resolve()
    raw, ref = capture(path)
    require(ref['sha256'] == RETENTION_SHA256, 'Fixed retention verifier changed')
    module = types.ModuleType('_source413_fixed_retention')
    module.__file__ = str(path)
    exec(compile(raw, str(path), 'exec', dont_inherit=True), module.__dict__)
    return module, ref


def decode_added(row, stored):
    """One captured gzip stream, bounded output, CRC and three-way hash proof."""
    require(row['encoding'] == 'gzip_added', 'Only gzip_added may be normalized')
    require(type(row['decoded_bytes']) is int and 0 <= row['decoded_bytes'] <= MAX_DECODED and
            row['source_bytes'] == row['decoded_bytes'] and
            row['source_sha256'] == row['decoded_sha256'], 'Decoded bytes are not the original source')
    require(len(stored) == row['stored_bytes'] <= MAX_STORED and digest(stored) == row['stored_sha256'],
            'Compressed storage changed')
    parts, size = [], 0
    with gzip.GzipFile(fileobj=io.BytesIO(stored), mode='rb') as stream:
        while True:
            block = stream.read(min(1024 * 1024, row['decoded_bytes'] - size + 1))
            if not block:
                break
            size += len(block)
            require(size <= row['decoded_bytes'], 'Gzip output exceeds bound')
            parts.append(block)
    raw = b''.join(parts)
    require(size == row['decoded_bytes'] and digest(raw) == row['decoded_sha256'], 'Decoded hash differs')
    source, ref = capture(row['original_path'])
    require(ref['bytes'] == size and ref['sha256'] == row['source_sha256'] and source == raw,
            'Decoded archive is not the exact original source bytes')
    return raw


def changed_row(old):
    row = copy.deepcopy(old)
    row.update(archive_relative='identity_storage/' + old['source_relative'],
               encoding='identity', stored_bytes=old['source_bytes'], stored_sha256=old['source_sha256'])
    return row


def expected_view(old, source_view, plan, original, verifier, helper):
    result = copy.deepcopy(old)
    conversions = []
    for index, row in enumerate(old['files']):
        if row['encoding'] == 'gzip_added':
            new = changed_row(row)
            result['files'][index] = new
            conversions.append(dict(index=index, original_row=row, new_row=new))
    require(conversions, 'No gzip_added incompatibility to normalize')
    require(len({r['archive_relative'] for r in result['files']}) == len(result['files']), 'Storage path collision')
    result['checker_storage'] = dict(schema=SCHEMA, status='LOSSLESS_SAME_EPISODE_STORAGE_VIEW',
        source_retention_view=source_view, original_archive=original, plan=plan,
        original_status=old['status'], original_missing_evidence=old['missing_evidence'],
        converted_rows=conversions, helper=helper, retention_verifier=verifier,
        original_retention_manifest_copy=dict(relative='_storage/retention_manifest.json',
                                             bytes=source_view['bytes'], sha256=source_view['sha256']),
        original_archive_or_retention_changed=False, original_source_or_outcomes_changed=False,
        numeric_changes=False, new_model_calls=0, new_simulations=0)
    return result


def prepared(plan_path, original_path, retention_path):
    plan_path, original_path, retention_path = map(lambda p: Path(p).resolve(), (plan_path, original_path, retention_path))
    module, verifier = bound_retention()
    module.verify(retention_path, original_path, plan_path)
    data, retained = capture(retention_path)
    old = json.loads(data)
    require(old['clip_id'] == 413 and old['status'] == 'PARTIAL' and old['missing_evidence'] == ['criteria'],
            'Only the exact verified source413 checker view is eligible')
    require('checker_storage' not in old, 'Already-normalized or nested storage view')
    refs = dict(plan=artifact(plan_path), original=artifact(original_path), retained=retained,
                verifier=verifier, helper=artifact(__file__))
    return module, old, data, refs


def recheck(refs):
    for ref in refs.values():
        require(artifact(ref['path']) == ref, 'Input changed during storage conversion')


def verify(new_view, original_archive, plan):
    new_view, original_archive, plan = map(lambda p: Path(p).resolve(), (new_view, original_archive, plan))
    raw, view_ref = capture(new_view)
    value = json.loads(raw)
    storage = value['checker_storage']
    require(storage['schema'] == SCHEMA and storage['original_archive'] == artifact(original_archive) and
            storage['plan'] == artifact(plan), 'Foreign storage view binding')
    retained = storage['source_retention_view']
    module, old, original_bytes, refs = prepared(plan, original_archive, retained['path'])
    require(retained == refs['retained'], 'Original retention view changed')
    expected = expected_view(old, refs['retained'], refs['plan'], refs['original'], refs['verifier'], refs['helper'])
    require(value == expected, 'Lossless view metadata or original rows changed')
    copied_manifest = child(new_view.parent, storage['original_retention_manifest_copy']['relative'])
    require(copied_manifest.read_bytes() == original_bytes, 'Retained original view manifest changed')
    retention_root = Path(retained['path']).parent
    for before, after in zip(old['files'], value['files']):
        module.check_payload(after, new_view.parent)
        if before['encoding'] == 'gzip_added':
            source_gzip, _ = capture(child(retention_root, before['archive_relative']))
            decoded = decode_added(before, source_gzip)
            require(child(new_view.parent, after['archive_relative']).read_bytes() == decoded, 'Normalized bytes differ')
    index = old['actions_index']
    require(sha(child(new_view.parent, index['path'])) == index['sha256'], 'Action index changed')
    module.verify(retained['path'], original_archive, plan)
    recheck(refs)
    require(artifact(new_view) == view_ref, 'New view changed during verification')
    return new_view


def create(plan, original_archive, retention_view, out):
    plan, original_archive, retention_view, out = map(lambda p: Path(p).resolve(), (plan, original_archive, retention_view, out))
    require(not out.exists(), 'Fresh storage output required')
    module, old, raw_manifest, refs = prepared(plan, original_archive, retention_view)
    require(not any(out.is_relative_to(root) for root in (original_archive.parent, retention_view.parent, Path(old['source_run_dir']))),
            'Storage output must not mutate an original evidence tree')
    result = expected_view(old, refs['retained'], refs['plan'], refs['original'], refs['verifier'], refs['helper'])
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=out.name + '.incomplete-', dir=out.parent))
    try:
        for before, after in zip(old['files'], result['files']):
            src = child(retention_view.parent, before['archive_relative'])
            dst = child(temporary, after['archive_relative'])
            if before['encoding'] == 'gzip_added':
                stored, _ = capture(src)
                decoded = decode_added(before, stored)
                dst.parent.mkdir(parents=True, exist_ok=True)
                with dst.open('xb') as stream:
                    stream.write(decoded)
            else:
                module.copy_checked(src, dst, before['stored_sha256'], before['stored_bytes'])
            module.check_payload(after, temporary)
        index = old['actions_index'];src = child(retention_view.parent, index['path'])
        module.copy_checked(src, child(temporary, index['path']), index['sha256'], src.stat().st_size)
        copied = temporary/'_storage/retention_manifest.json';copied.parent.mkdir();copied.write_bytes(raw_manifest)
        module.verify(retention_view, original_archive, plan);recheck(refs)
        (temporary/'manifest.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
        verify(temporary/'manifest.json', original_archive, plan)
        require(not out.exists(), 'Output appeared during conversion')
        temporary.rename(out)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return out/'manifest.json'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--retention-view', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--verify', type=Path)
    args = parser.parse_args()
    require(bool(args.verify) != bool(args.out), 'Choose --out or --verify')
    if args.verify:
        path = verify(args.verify, args.archive, args.plan)
    else:
        require(args.retention_view is not None, 'Original retention view required')
        path = create(args.plan, args.archive, args.retention_view, args.out)
    print(json.dumps(dict(manifest=artifact(path), new_model_calls=0, new_simulations=0)))
