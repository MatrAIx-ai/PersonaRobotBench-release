"""Inventory per-ID persona evidence and explicit gaps, without inventing criteria.

Checks existing source-only descriptors and hashes. Assigned query trajectories
are never loaded. Frozen criteria,policy handoffs and measured scores stay intact.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def audit(root, ntu_report):
    base = root/'outputs/v2d_tasks'
    ids = list(range(454, 501))+[605, 606, 607]
    policies = {n: read(base/f'b07_source_handoff_20261106_02/clip_{n}/policy_input.json') for n in ids}
    # Every assigned query is held out, including queries from the other NTU
    # tasks. Per-query support admission is weaker than this strict protocol.
    forbidden = {policy['binding']['query_id'] for policy in policies.values()}
    features = base/'b07_support_features_20261107_02'
    arctic = {row['id']: row for row in read(features/'audit.json')['rows']}
    descriptors = {row['id']: row for row in read(features/'descriptors.private.json')}
    ntu = {row['id']: row for row in read(ntu_report)['samples']}
    cache, rows = {}, []
    for number in ids:
        policy = policies[number]
        binding = policy['binding']
        profile = policy['profile']
        identity = binding['source_dataset']+':'+binding['user_id']
        if (profile['persona_id'] != identity
                or profile['metadata']['source_dataset'] != binding['source_dataset']
                or profile['metadata']['verbatim_user_id'] != binding['user_id']
                or any(memory['user_id'] != identity for memory in policy['user_evidence']['memories'])):
            raise ValueError('Profile or memory identity differs from source binding')
        criteria_path = base/f'b07_source_handoff_20261106_02/clip_{number}/criteria.private.json'
        criteria = read(criteria_path)
        if criteria['binding'] != binding or criteria['constraints']:
            raise ValueError('Binding or empty-criteria baseline changed;review before gap audit')
        inventory = {row['support_id']: row for row in policy['support']}
        if len(inventory) != len(policy['support']) or binding['query_id'] in inventory:
            raise ValueError('Duplicate support or held-out query in support inventory')
        if number < 605:
            entries = descriptors[number]['independent_descriptors']
            audited = {row['support_id']: row for row in arctic[number]['supports']}
            actual = {row['support_id']: row for row in entries}
            if actual.keys() != audited.keys():
                raise ValueError('Descriptor inventory and source audit differ')
            for sid, entry in actual.items():
                original = copy.deepcopy(entry)
                digest = original.pop('descriptor_sha256')
                if (sid in forbidden or sid not in inventory
                        or entry['user_id'] != binding['user_id']
                        or digest != canonical(original)
                        or digest != audited[sid]['descriptor_sha256']
                        or inventory[sid]['source_record_sha256'] != audited[sid]['source_record_sha256']):
                    raise ValueError('Invalid independent descriptor provenance')
                path = root/'data/raw/arctic_authorized/raw_seqs'/(sid+'.mano.npy')
                if sid not in cache:
                    cache[sid] = sha(path)
                if cache[sid] != entry['raw_motion_sha256']:
                    raise ValueError('Independent source hash changed')
            excluded = sorted(set(inventory) & forbidden)
            missing = sorted(set(inventory)-set(actual)-set(excluded))
            if missing:
                raise ValueError('Unexplained independent support descriptor gap:'+str(missing))
            verified_count = len(actual)
            detail = dict(excluded_other_assigned_query_support_ids=excluded,
                missing_raw_support_claim=False,
                source_descriptor_scope='Native MANO translation/rotation/articulation shares;source-only diagnostics',
                independent_descriptor_support_ids=sorted(actual))
        else:
            sample = ntu[number]
            if sample['handoff_sha256'] != sha(base/f'b07_source_handoff_20261106_02/clip_{number}/policy_input.json'):
                raise ValueError('NTU report belongs to another policy handoff')
            actual = {row['support_id']: row for row in sample['records']}
            if actual.keys() != inventory.keys():
                raise ValueError('NTU raw support inventory differs')
            excluded = sorted(set(actual) & forbidden)
            actual = {sid: entry for sid, entry in actual.items() if sid not in forbidden}
            partial = []
            for sid, entry in actual.items():
                if (entry['status'] != 'RAW_ARRAYS_AND_NOMINAL_CLOCK_VERIFIED'
                        or entry['source_record_sha256'] != inventory[sid]['source_record_sha256']):
                    raise ValueError('Unverified NTU raw support')
                if sid not in cache:
                    cache[sid] = sha(Path(entry['raw_path']))
                if cache[sid] != entry['raw_skeleton_sha256']:
                    raise ValueError('NTU raw source hash changed')
                if any(side['fully_tracked_root_and_hand_frames'] < entry['frames']
                       for side in entry['hand_path_descriptors'].values()):
                    partial.append(sid)
            verified_count = len(actual)
            detail = dict(partially_tracked_hand_support_ids=partial,
                excluded_other_assigned_query_support_ids=excluded,
                independent_descriptor_support_ids=sorted(actual),
                missing_raw_support_claim=False,
                source_descriptor_scope='Only fully tracked consecutive root-relative hand segments;gaps not bridged',
                clock_scope='Nominal30Hz frame order;not measured capture timing or RGB synchronization')
        rows.append(dict(id=number, source_dataset=binding['source_dataset'],
            source_query_id=binding['query_id'], source_user_id=binding['user_id'],
            released_profile_attribute_count=len(policy['profile']['attributes']),
            released_profile_attribute_ids=[row['id'] for row in policy['profile']['attributes']],
            profile_fact_scope='Released context facts;not behavioral preference rules',
            declared_support_count=len(inventory), verified_independent_descriptor_count=verified_count,
            constraint_count=0, Persona='UNVERIFIED',
            missing_requirements=['independent released-support cross-embodiment calibration',
                'validated measured robot-behavior feature adapter',
                'behavioral consistency and violating-persona controls'],
            criteria_reason=criteria['reason'], criteria_file_sha256=sha(criteria_path),
            policy_handoff_file_sha256=sha(base/f'b07_source_handoff_20261106_02/clip_{number}/policy_input.json'),
            **detail))
    return dict(schema='b07_per_id_persona_gap_audit.v2', scope_ids=ids,
        independent_support_protocol='Exclude every assigned query across all50 IDs',
        profile_and_criteria_bindings_verified=len(rows),
        profile_and_memory_identity_bindings_verified=len(rows),
        unique_independent_raw_source_hashes_verified=len(cache),
        arctic_independent_descriptor_count_range=[min(row['verified_independent_descriptor_count'] for row in rows[:47]),
                                                 max(row['verified_independent_descriptor_count'] for row in rows[:47])],
        nonempty_validated_criteria_count=0, persona_pass_count=0,
        inputs=dict(arctic_audit_sha256=sha(features/'audit.json'),
            arctic_descriptors_sha256=sha(features/'descriptors.private.json'), ntu_report_sha256=sha(ntu_report)),
        rows=rows, query_trajectories_loaded=False, source_arrays_or_criteria_modified=False,
        new_model_calls=0, new_physics_steps=0, auditor_sha256=sha(Path(__file__)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['root', 'ntu-report', 'output']:
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.root.resolve(), args.ntu_report.resolve())
    with args.output.open('x') as stream:
        stream.write(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    print(json.dumps({key: value for key, value in result.items() if key != 'rows'}))
