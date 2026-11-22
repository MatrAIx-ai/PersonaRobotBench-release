"""Freeze and verify source metadata for component jobs; no model or GPU calls."""
import copy
import hashlib
import json
from pathlib import Path
from v2d_source_user import source_rows, source_user

VERSION = 'component_frozen_source_v1'
DRIVERS = {'components_pour.py', 'components_food_b05.py', 'components_spread_clean_b05.py', 'components_food.py', 'components_spread_clean.py', 'components_inventory.py', 'components_tap.py', 'components_jar_cycle.py', 'components_articulated.py', 'components_remaining.py'}
RELEASED_FIELDS = ('user_id', 'source_subject_id', 'explicit_persona', 'available_user_metadata',
                   'persona_evidence', 'condition', 'metadata')


def prepare_context(root, number):
    entry, query, _, hashes = source_rows(number, root)
    context = source_user(number, root)
    # A concurrent metadata change must fail rather than mix two snapshots.
    if (context['source_user_provenance']['index_sha256'] != hashes['motion_player/index.json']
            or context['source_user_provenance']['manifest_sha256'] != hashes[f"manifests/{entry['dataset']}.json"]):
        raise ValueError('Source metadata changed during preparation')
    return dict(schema_version=VERSION, clip_id=number, policy_context=context,
                released_user_information={k: copy.deepcopy(query[k]) for k in RELEASED_FIELDS if k in query},
                input_sha256=hashes)


def load_context(root, number):
    """Load a prepared component's source context and optional public profile."""
    root = Path(root)
    if not (root/'prepared.json').is_file():
        raise ValueError('Missing frozen source-context contract; prepare a fresh job with the component runner')
    prepared = json.loads((root/'prepared.json').read_text(encoding='utf-8'))
    descriptor = prepared.get('source_context', {})
    if prepared.get('clip_id') != number or descriptor.get('version') != VERSION:
        raise ValueError('Missing or mismatched frozen source-context contract; prepare a fresh job')
    raw = (root/'source_user.json').read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != descriptor.get('sha256') or prepared.get('source_files', {}).get('source_user.json') != digest:
        raise ValueError('Frozen source-user hash mismatch')
    bundle = json.loads(raw)
    if bundle.get('schema_version') != VERSION or bundle.get('clip_id') != number:
        raise ValueError('Frozen source-user clip/schema mismatch')
    sample, condition = prepared['source_sample'], bundle['policy_context']['source_condition']
    if any(condition.get(k) != sample.get(k) for k in ('dataset', 'sample_id', 'user_id')) or condition.get('semantic_action') != sample.get('action'):
        raise ValueError('Frozen source identity mismatch')
    expected = {'motion_player/index.json', f"manifests/{sample['dataset']}.json"}
    if set(bundle['input_sha256']) != expected:
        raise ValueError('Unexpected source metadata paths')
    for relative, expected_hash in bundle['input_sha256'].items():
        if prepared['source_files'].get(relative) != expected_hash or hashlib.sha256((root/relative).read_bytes()).hexdigest() != expected_hash:
            raise ValueError(f'Frozen source metadata hash mismatch: {relative}')
    if bundle['policy_context'].get('source_persona_evaluation') != 'N/A':
        raise ValueError('Source-persona evaluation is not implemented for this contract')
    profile = root/'profile_policy_input.json'
    if prepared.get('profile_handoff') or profile.exists():
        if not profile.is_file():
            raise ValueError('Missing frozen public profile handoff')
        from v2d_profile_handoff import attach_public_handoff
        attach_public_handoff({'clip_id': number}, root)
        # Transient adapter state only: the frozen source_user.json is unchanged.
        bundle['_profile_handoff_job'] = str(root)
    return bundle


def attach_context(task, bundle):
    """Preserve authored task/persona and attach the verified upstream field schema."""
    context = bundle['policy_context']
    if task.get('clip_id') != bundle['clip_id'] or set(task).intersection(context):
        raise ValueError('Source context conflicts with the task')
    result = copy.deepcopy(task)
    result.update(copy.deepcopy(context))
    # Retain the legacy food field for downstream consumers.
    result['source_user_id'] = context['source_condition']['user_id']
    if '_profile_handoff_job' in bundle:
        from v2d_profile_handoff import attach_public_handoff
        if attach_public_handoff(result, bundle['_profile_handoff_job']) is None:
            raise ValueError('Frozen public profile disappeared before policy construction')
    return result
