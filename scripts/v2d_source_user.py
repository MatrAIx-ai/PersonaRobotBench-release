"""Released source-user context, compatible with the upstream contact route.

Support is a provenance inventory, not observed motion or chronological history.
Known query duplicates and overlapping recording intervals are excluded. These
checks do not establish source-persona validity or cross-action generalization.
"""
import hashlib
import json
import math
from pathlib import Path
import re

VERSION = 'source_user_inventory_v2'
ROLE = (
    'Released subject-mapped metadata and a same-user support inventory, included as conditioning input. '
    'The inventory lists IDs, labels and hashes only (no media or trajectories) and is not chronological history. '
    'Known duplicate videos and overlapping query intervals are excluded; unknown independence stays unvalidated. '
    'Items from the query recording session are flagged. Do not invent behavioural constraints from body measures, '
    'expertise or session workload. The designed A/B preference in persona is the evaluated persona; '
    'source-persona success is N/A.'
)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _read(path):
    raw = Path(path).read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def _unique(rows, field, value, label):
    matches = [row for row in rows if row.get(field) == value]
    if len(matches) != 1:
        raise ValueError(f'{label}: expected one {field}={value!r}, found {len(matches)}')
    return matches[0]


def source_rows(number, root):
    root = Path(root)
    index, index_sha = _read(root/'motion_player/index.json')
    entry = _unique(index['samples'], 'number', number, 'Source index')
    for field in ('dataset', 'sample_id', 'user_id', 'action'):
        if not isinstance(entry.get(field), str) or not entry[field].strip():
            raise ValueError(f'Source index requires a nonempty {field}')
    if not re.fullmatch(r'[a-zA-Z0-9_-]+', entry['dataset']):
        raise ValueError('Unsafe dataset name in source index')
    relative = f"manifests/{entry['dataset']}.json"
    manifest, manifest_sha = _read(root/relative)
    samples = manifest['samples']
    query = _unique(samples, 'sample_id', entry['sample_id'], 'Source manifest')
    if any(query.get(k) != entry[k] for k in ('user_id', 'action')):
        raise ValueError('Source identity mismatch between motion index and manifest')
    ids = [x.get('sample_id') for x in samples]
    if any(not isinstance(x, str) or not x for x in ids) or len(set(ids)) != len(ids):
        raise ValueError('Source manifest sample IDs must be nonempty and unique')
    return entry, query, samples, {'motion_player/index.json': index_sha, relative: manifest_sha}


def session(dataset, sample_id):
    return sample_id.split('_label')[0] if dataset == 'actionsense' else sample_id


def _video_sha(row):
    value = row.get('provenance', {}).get('video_sha256')
    return value.lower() if isinstance(value, str) and re.fullmatch(r'[0-9a-fA-F]{64}', value) else None


def _interval(row):
    """Source timestamps only: independently cropped videos all start locally at 0."""
    p = row.get('provenance', {})
    a, b = p.get('source_start_time'), p.get('source_end_time')
    if (isinstance(a, (int, float)) and not isinstance(a, bool)
            and isinstance(b, (int, float)) and not isinstance(b, bool)
            and math.isfinite(a) and math.isfinite(b) and 0 <= a < b):
        return [a, b]
    return None


def _same_recording(dataset, a, b):
    pa, pb = a.get('provenance', {}), b.get('provenance', {})
    # A shared download URL can identify an archive containing many recordings.
    # Prefer comparable recording/video IDs; a container URL must not override
    # distinct released IDs (for example NTU skeletons in the same archive).
    for field in ('source_recording_id', 'source_video_id'):
        if pa.get(field) and pb.get(field):
            return pa[field] == pb[field]
    if pa.get('source_url') and pa.get('source_url') == pb.get('source_url'):
        if pa.get('archive_member') and pb.get('archive_member'):
            return pa['archive_member'] == pb['archive_member']
        return True
    return session(dataset, a['sample_id']) == session(dataset, b['sample_id'])


def source_user(number, root):
    entry, query, samples, hashes = source_rows(number, root)
    dataset = entry['dataset']
    query_hash, query_interval = _video_sha(query), _interval(query)
    seen_hashes = {query_hash} if query_hash else set()
    support, excluded = [], {}
    for row in sorted(samples, key=lambda x: x['sample_id']):
        reason = None
        if row['sample_id'] == query['sample_id']:
            reason = 'query'
        elif row.get('user_id') != query['user_id']:
            reason = 'different_user'
        elif not row.get('action') or row['action'] == query['action']:
            reason = 'same_or_missing_action'
        digest, interval = _video_sha(row), _interval(row)
        same_recording = _same_recording(dataset, row, query)
        if reason is None:
            if digest and digest in seen_hashes:
                reason = 'duplicate_video'
            elif same_recording and (query_interval is None or interval is None):
                reason = 'same_recording_unknown_interval'
            elif same_recording and max(interval[0], query_interval[0]) < min(interval[1], query_interval[1]):
                reason = 'overlapping_query_interval'
        if reason:
            excluded[reason] = excluded.get(reason, 0) + 1
            continue
        item = dict(sample_id=row['sample_id'], semantic_action=row['action'], video_sha256=digest,
                    same_recording_session_as_query=same_recording,
                    independence='NOT VALIDATED')
        if interval is not None:
            item['source_interval_s'] = interval
        support.append(item)
        if digest:
            seen_hashes.add(digest)
    return {
        'source_condition': dict(dataset=dataset, sample_id=query['sample_id'], user_id=query['user_id'],
                                 semantic_action=query['action'], condition=query.get('condition', {})),
        'source_explicit_persona': query.get('explicit_persona', {}),
        'source_persona_evidence': query.get('persona_evidence', {}),
        'source_user_support': support,
        'source_user_information_role': ROLE,
        'source_persona_evaluation': 'N/A',
        'source_user_provenance': dict(version=VERSION,
            index_sha256=hashes['motion_player/index.json'], manifest_sha256=hashes[f'manifests/{dataset}.json'],
            support_rule='same user, different action; query, known duplicate videos and query overlaps excluded; IDs and labels only',
            exclusions=excluded),
    }
