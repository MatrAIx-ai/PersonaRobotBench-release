"""Bind a public persona_bridge V2D handoff to a frozen autonomous job.

The bridge is an opt-in source-context adapter. It does not alter physical task
goals or the separately authored A/B evaluator, and never loads private criteria.
"""
import hashlib
import json
from pathlib import Path


FIELDS = {'schema_version', 'status', 'binding', 'raw_instruction',
          'semantic_action', 'condition', 'profile', 'user_evidence', 'support',
          'history_protocol', 'persona_constraints_status', 'unknowns',
          'dataset_contract', 'personalized_instruction', 'withheld_condition_fields'}


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    allow_nan=False, separators=(',', ':')).encode()).hexdigest()


def load_public_handoff(path, number, root):
    """Check dataset/user/query binding before creating or executing a job."""
    raw = Path(path).read_bytes()
    def unique(pairs):
        out = {}
        for k, v in pairs:
            if k in out:
                raise ValueError('Duplicate public handoff key: ' + k)
            out[k] = v
        return out
    def bad(value):
        raise ValueError('Nonfinite handoff JSON: ' + value)
    data = json.loads(raw, object_pairs_hook=unique, parse_constant=bad)
    if not isinstance(data, dict) or set(data) not in (FIELDS, FIELDS | {'instruction_origin'}):
        raise ValueError('Expected only the public V2D handoff fields; private criteria are not policy input')
    if data['schema_version'] != 'persona_bridge.v2d_handoff.v1' or data['status'] != 'CONTEXT_READY':
        raise ValueError('Unsupported or incomplete source context handoff')
    root = Path(root)
    entry = next((x for x in json.loads((root/'motion_player/index.json').read_text())['samples']
                  if x['number'] == number), None)
    if entry is None:
        raise ValueError('Unknown V2D clip ID')
    row = next(x for x in json.loads((root/'manifests'/f"{entry['dataset']}.json").read_text())['samples']
               if str(x['sample_id']) == str(entry['sample_id']))
    expected = {'source_dataset': entry['dataset'], 'user_id': str(entry['user_id']),
                'query_id': str(entry['sample_id']), 'source_record_sha256': json_hash(row)}
    binding = data['binding']
    if any(binding.get(k) != v for k, v in expected.items()):
        raise ValueError('Public handoff dataset/user/query/source hash does not match this clip')
    if str(binding.get('source_subject_id')) != str(row.get('source_subject_id', row['user_id'])):
        raise ValueError('Public handoff source subject differs from the released record')
    if data['semantic_action'] != entry['action']:
        raise ValueError('Handoff action does not match the clip action')
    full_user = entry['dataset'] + ':' + str(entry['user_id'])
    if data['profile'].get('persona_id') != full_user or data['user_evidence'].get('user_id') != full_user:
        raise ValueError('Inner profile/evidence belongs to another source user')
    if any(m.get('user_id') != full_user for m in data['user_evidence'].get('memories', [])):
        raise ValueError('Support memory belongs to another source user')
    support_ids = [s['support_id'] for s in data['support']]
    if len(support_ids) != len(set(support_ids)) or str(entry['sample_id']) in support_ids:
        raise ValueError('Duplicate or query-leaking support inventory')
    if data['persona_constraints_status'] != 'NOT_EVALUATED':
        raise ValueError('This context-only adapter cannot import an asserted persona success')
    for key in ('raw_instruction', 'personalized_instruction'):
        if not isinstance(data[key], str) or not data[key].strip():
            raise ValueError('Missing public instruction')
    return data, raw


def attach_public_handoff(task, job):
    """Called by the existing contact and jar runners, once before their first model request."""
    job = Path(job)
    path = job/'profile_policy_input.json'
    if not path.exists():
        return None
    record = json.loads((job/'prepared.json').read_text()).get('profile_handoff', {})
    binding_root = job/'profile_binding'
    hashes = record.get('binding_files', {})
    if not hashes:
        raise ValueError('Prepared job is missing frozen source binding files')
    for name, expected in hashes.items():
        bound_file = binding_root/name
        if not bound_file.resolve().is_relative_to(binding_root.resolve()):
            raise ValueError('Source binding file must stay in its prepared directory')
        if hashlib.sha256(bound_file.read_bytes()).hexdigest() != expected:
            raise ValueError('Frozen source binding changed')
    data, raw = load_public_handoff(path, task['clip_id'], binding_root)
    digest = hashlib.sha256(raw).hexdigest()
    if record.get('sha256') != digest:
        raise ValueError('Prepared public profile handoff changed after freezing')
    # Use the bridge's stricter admissible support instead of the old broad
    # same-session inventory. Keep the designed A/B observation independently.
    # source_user_information is the jar route's released metadata (explicit persona included).
    for key in ('source_condition', 'source_explicit_persona', 'source_persona_evidence', 'source_user_support',
                'source_user_information', 'source_user_information_role', 'source_persona_evaluation', 'source_user_provenance'):
        task.pop(key, None)
    task['profile_memory_context'] = data
    task['source_conditioning_instruction'] = data['personalized_instruction']
    task['source_persona_evaluation'] = 'NOT_EVALUATED'
    return {'schema_version': data['schema_version'], 'sha256': digest,
            'binding': data['binding'], 'support_count': len(data['support']),
            'source_persona_evaluation': 'NOT_EVALUATED',
            'execution_scope': 'Existing privileged-state skill runner; public source context connected, no new source-persona score'}
