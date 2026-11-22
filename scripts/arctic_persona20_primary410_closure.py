"""Authenticate the separately versioned primary-object source410 route.

This is a new-source binding verifier, not a historical robot-file exemption.
It authenticates unchanged original source/config/assets and the exact raw
object first state. It does not declare any contact qualification or result.
"""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

SCOPE = 'PRIMARY_RELEASED_OBJECT_INITIAL_STATE_AUTHORED_G1'
SAMPLE = 's7/box_grab_01'
OBJECT_REL = 'data/raw/arctic_artigrasp/rsc/arctic/box/s7/box_grab_01.object.npy'
OBJECT_SHA = 'ded644a2488626691488cb91868a9022dd9c67e55948e071c54ebffe971beef7'
MANO_SHA = '92652467dead195a00e8bcc8964dfbee3eafe11c5c90d7efa29b2070c285c3b6'
CHECKER_SHA = '54c56df786e3427587519f3c5b5f8935a56222cd0a300ebfab7fea4919e80c9f'
URDF_SHA = '2b2f2edbd50130e1531eb9790461f79d877455b7fdd96f66234de03919f7fac4'
HISTORICAL_ROBOT_SHA = 'db9db31316ee247b0c8d3a1ca279f6aeed7a12f4d4d70d1d2f5acf824729dadf'
IDENTITY = ('number', 'dataset', 'sample_id', 'user_id', 'key', 'action')


def require(value, message):
    if not value: raise ValueError(message)


def artifact(path):
    path = Path(path).resolve(strict=True)
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''): h.update(block)
    return {'path': str(path), 'bytes': path.stat().st_size, 'sha256': h.hexdigest()}


def checked(record):
    require(set(record) == {'path', 'sha256', 'bytes'} and artifact(record['path']) == record, 'Frozen primary-source artifact changed')
    return record


def read(path): return json.loads(Path(path).read_text())


def verify_raw(record, state, limits):
    checked(record)
    require(record['sha256'] == OBJECT_SHA, 'Not the original source410 raw object array')
    # Verify original bytes before decoding; fail on every malformed or illegal frame.
    import numpy as np
    raw = np.load(record['path'], allow_pickle=False)
    require(raw.shape == (725, 7) and np.isfinite(raw).all(), 'Invalid primary source array')
    require(len(limits) == 2 and all(math.isfinite(x) for x in limits) and limits[0] < limits[1], 'Invalid native limits')
    require(np.all(raw[:, 0] >= limits[0]) and np.all(raw[:, 0] <= limits[1]), 'Primary hinge outside unchanged native bounds')
    row = raw[0].astype(np.float64)
    expected = {'object_position': (row[4:]/1000.).tolist(), 'object_axis_angle': row[1:4].tolist(), 'object_joint_rad': float(row[0])}
    require(all(state.get(k) == v for k, v in expected.items()), 'New scene changed the released first object state')
    checked(record)
    return {'frames': 725, 'first_state': expected, 'source_arrays_modified': False, 'numeric_tolerance_used': 0.}


def exact_primary_source(candidate, runtime_root):
    runtime_root = Path(runtime_root).resolve(strict=True)
    require(candidate.get('number') == 410 and candidate.get('source_validation_scope') == SCOPE and
            candidate.get('historical_robot_trajectory_reconstructed') is False, 'Exact explicitly declared primary410 candidate required')
    source = candidate['source']; identity = source['source_sample']; binding = source['native_binding']
    expected = dict(number=410, dataset='arctic', sample_id=SAMPLE, user_id='s7', key='arctic/'+SAMPLE, action='grab box')
    require(all(identity.get(k) == v for k, v in expected.items()), 'Primary route cannot relabel another source')
    matches = [x for x in read(runtime_root/'motion_player/index.json')['samples'] if x.get('number') == 410]
    require(len(matches) == 1 and all(matches[0].get(k) == v for k, v in expected.items()), 'Current runtime source index differs')
    manifests = [x for x in read(runtime_root/'manifests/arctic.json')['samples'] if x.get('sample_id') == SAMPLE]
    require(len(manifests) == 1 and manifests[0]['user_id'] == 's7' and manifests[0]['action'] == 'grab box', 'Current source manifest differs')
    require(binding.get('schema') == 'arctic.primary_object_authored_g1_binding/1' and binding.get('number') == 410 and
            binding.get('sample_id') == SAMPLE and binding.get('historical_trajectory_reconstructed') is False and
            binding.get('source_array_changes') is False and binding.get('native_limits_changed') is False,
            'Explicit separate primary-source provenance is required')
    require(source['source_file'] == binding['source_file'] == OBJECT_REL and source['source_sha256'] == binding['source_sha256'] == OBJECT_SHA,
            'Original primary object binding differs')
    primary_records = manifests[0]['provenance']['source_files']
    recorded = [x for x in primary_records if x['source_path'] == 'rsc/arctic/box/s7/box_grab_01.object.npy']
    require(len(recorded) == 1 and recorded[0]['sha256'] == OBJECT_SHA and recorded[0]['bytes'] == binding['raw_object']['bytes'], 'Released manifest does not authenticate raw object bytes')
    proof = read(checked(binding['identity_proof'])['path'])
    require(proof['clip_id'] == 410 and proof['retained_catalog_id'] == SAMPLE and proof['official_recording_id'] == 's07/box_grab_01' and
            proof['status'] == 'PROVEN_SAME_RELEASED_HAND_OBJECT_RECORDING_ONLY' and proof['general_s7_to_s07_rule_asserted'] is False,
            'Scoped exact recording identity proof missing')
    require(len(proof['pairs']) == 2 and {x['field'] for x in proof['pairs']} == {'motion', 'articulated_object_motion'}, 'Complete independent hand/object identity pairs required')
    for pair in proof['pairs']:
        a = checked(pair['author_artifact']); b = checked(pair['official_artifact'])
        digest = MANO_SHA if pair['field'] == 'motion' else OBJECT_SHA
        require(a['sha256'] == b['sha256'] == digest and a['path'] != b['path'], 'Independent official/author source bytes differ')
        primary = pair['official_archive_record']
        require(primary['reused_original'] is False and primary['acquisition'] == 'Exact authorized HTTP 206 ZIP member; CRC verified' and primary['sha256'] == digest,
                'Independent official archive acquisition not authenticated')
    for record in proof['inputs']: checked(record)
    urdf = checked(binding['object_urdf']); require(urdf['sha256'] == URDF_SHA, 'Original native object URDF differs')
    hinge = ET.parse(urdf['path']).getroot().find("joint[@name='rotation']")
    limit = hinge.find('limit'); limits = [float(limit.get('lower')), float(limit.get('upper'))]
    require(binding['object_joint_limits_rad'] == limits, 'Native hinge range was altered')
    numerical = verify_raw(binding['raw_object'], source, limits)
    checker = artifact(runtime_root/'success_check/configs/task_configs/arctic'/f'{SAMPLE}.json')
    original_checker = checked(candidate['original_checker']); checked(binding['original_checker'])
    require(checker['sha256'] == original_checker['sha256'] == binding['original_checker']['sha256'] == CHECKER_SHA, 'Original task checker changed')
    delivery = {}
    for name in ('arctic_artifacts.json', 'arctic_files.json'):
        for item in read(runtime_root/'reports/internal_data_delivery'/name)['files']:
            if item['path'] in delivery:
                require(all(item[k] == delivery[item['path']][k] for k in ('bytes', 'sha256')), 'Conflicting independent asset delivery')
            delivery[item['path']] = item
    prefix = 'data/isaac/arctic_box_native6_full/converted_assets/'
    expected_assets = {name: value for name, value in delivery.items() if name.startswith(prefix)}
    observed = {}
    for record in binding['asset_files']:
        checked(record); parts = record['path'].split('/'+prefix, 1)
        require(len(parts) == 2, 'Foreign source410 converted asset')
        name = prefix+parts[1]
        require(name not in observed and name in expected_assets and all(record[k] == expected_assets[name][k] for k in ('bytes', 'sha256')), 'Asset differs from independent delivery')
        observed[name] = record
    require(observed.keys() == expected_assets.keys() and observed, 'Incomplete source410 native asset closure')
    receipt = checked(binding['historical_asset_receipt']); receipt_expected = delivery['data/isaac/arctic_box_native6_full/replay_evidence.json']
    require(all(receipt[k] == receipt_expected[k] for k in ('bytes', 'sha256')), 'Historical asset receipt not independently bound')
    historical = read(receipt['path'])
    require(binding['historical_missing_robot_trajectory'] == historical['source_files'][0] and historical['source_files'][0]['sha256'] == HISTORICAL_ROBOT_SHA,
            'Historical missing trajectory was replaced or relabeled')
    # Every imported native asset must still be part of the executed candidate closure.
    candidate_files = {x['path']: x for x in candidate['asset_dependencies']}
    for record in candidate['asset_dependencies']: checked(record)
    for name, record in observed.items():
        if (name.endswith('.usda') and '/right/' in name) or name.endswith('/box.usda'):
            require(candidate_files.get(record['path']) == record, 'Native right hand/object is not in the candidate dependency closure')
    return {'identity': expected, 'raw_numeric_sources': [binding['raw_object']], 'target_checker': checker,
        'original_checker': original_checker, 'primary_source_validation': numerical,
        'source_validation_scope': SCOPE, 'historical_robot_trajectory_reconstructed': False,
        'physical_qualification_inherited': False, 'source_persona_outcome': 'NOT_VALIDATED'}
