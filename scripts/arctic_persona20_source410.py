"""CPU-only primary-source 410 fixture, separate from missing robot replay.

The historical db9db3 robot partition is neither reconstructed nor replaced.
Only the released object's first state initializes a new authored G1 task.
This module does not admit a worker, qualify contacts or launch any process.
"""
from __future__ import annotations
import argparse
import copy
import json
from pathlib import Path
from types import FunctionType
import xml.etree.ElementTree as ET
import numpy as np
import arctic_persona_pilot as common

ROOT = Path(__file__).resolve().parents[1]
RESOURCE = Path('/home/haichao/code/PersonaRobotBench-arctic416-immutable-producer-20261113')
OBJECT_REL = 'data/raw/arctic_artigrasp/rsc/arctic/box/s7/box_grab_01.object.npy'
OBJECT_SHA = 'ded644a2488626691488cb91868a9022dd9c67e55948e071c54ebffe971beef7'
MANO_SHA = '92652467dead195a00e8bcc8964dfbee3eafe11c5c90d7efa29b2070c285c3b6'
CHECKER_SHA = '54c56df786e3427587519f3c5b5f8935a56222cd0a300ebfab7fea4919e80c9f'
SAMPLE = 's7/box_grab_01'


def object_state(raw, limits):
    values = np.asarray(raw)
    common.require(values.shape == (725, 7) and np.isfinite(values).all(), 'Exact finite 725-frame primary object recording required')
    common.require(len(limits) == 2 and np.isfinite(limits).all() and limits[0] < limits[1], 'Finite unchanged native hinge bounds required')
    common.require(np.all(values[:, 0] >= limits[0]) and np.all(values[:, 0] <= limits[1]), 'Primary source hinge conflicts with native range; no clamp')
    # Declared original loader mapping, no fit or coordinate correction.
    row = values[0].astype(np.float64)
    return {'object_position': (row[4:7] / 1000.).tolist(),
            'object_axis_angle': row[1:4].tolist(), 'object_joint_rad': float(row[0])}


def isolated_function(function, replacements):
    """Copy function globals; never alter the imported native module."""
    namespace = dict(function.__globals__); namespace.update(replacements)
    clone = FunctionType(function.__code__, namespace, function.__name__, function.__defaults__, function.__closure__)
    clone.__kwdefaults__ = copy.deepcopy(function.__kwdefaults__)
    return clone


def resolve(identity_proof):
    proof = json.loads(identity_proof.read_text())
    common.require(proof['clip_id'] == 410 and proof['retained_catalog_id'] == SAMPLE and
                   proof['status'] == 'PROVEN_SAME_RELEASED_HAND_OBJECT_RECORDING_ONLY', 'Exact independently recorded 410 identity proof required')
    for pair in proof['pairs']:
        common.verify(pair['author_artifact']); common.verify(pair['official_artifact'])
        expected = MANO_SHA if pair['field'] == 'motion' else OBJECT_SHA
        common.require(pair['author_artifact']['sha256'] == pair['official_artifact']['sha256'] == expected, 'Primary/official recording differs')
    for ref in proof['inputs']: common.verify(ref)
    index = next(r for r in json.loads((RESOURCE/'motion_player/index.json').read_text())['samples'] if r['number'] == 410)
    common.require(index['sample_id'] == SAMPLE and index['user_id'] == 's7' and index['action'] == 'grab box', 'Original catalog identity differs')
    checker = RESOURCE/'success_check/configs/task_configs/arctic'/f'{SAMPLE}.json'
    common.require(common.sha(checker) == CHECKER_SHA, 'Original checker differs')
    primary = RESOURCE/OBJECT_REL
    common.require(common.sha(primary) == OBJECT_SHA, 'Primary object recording changed before first read')
    import arctic_grab_registry as registry
    hand_limits, hand_urdf = registry._hand_limits(RESOURCE, None)
    object_urdf = RESOURCE/'data/v2d/arctic_authorized_pilot/human_motion_data/arctic/object_assets/urdfs/arctic/box.urdf'
    common.require(common.sha(object_urdf) == registry.OBJECT_URDF_SHA256['box'], 'Unchanged native object URDF required')
    hinge = ET.parse(object_urdf).getroot().find("joint[@name='rotation']")
    limit = hinge.find('limit'); limits = [float(limit.get('lower')), float(limit.get('upper'))]
    state = object_state(np.load(primary, allow_pickle=False), limits)
    common.require(common.sha(primary) == OBJECT_SHA, 'Primary object recording changed during read')
    # A fixed engineering reset anchor; no missing retargeted human wrist is inferred.
    state.update(hand_position=(np.asarray(state['object_position']) + [-.45, 0., .30]).tolist(),
        hand_quaternion_wxyz=[1., 0., 0., 0.], hand_joints={n: 0. for n in hand_limits},
        source_sample=index, source_file=OBJECT_REL, source_sha256=OBJECT_SHA,
        hand_reset_provenance='AUTHORED_NEUTRAL_NOT_RECONSTRUCTED_HUMAN_OR_HISTORICAL_ROBOT')
    folder = RESOURCE/'data/isaac/arctic_box_native6_full'
    inventory = {}
    for name in ['arctic_artifacts.json', 'arctic_files.json']:
        for row in json.loads((RESOURCE/'reports/internal_data_delivery'/name).read_text())['files']:
            if row['path'] in inventory:
                common.require(all(row[k] == inventory[row['path']][k] for k in ('sha256', 'bytes')), 'Conflicting historical asset inventory')
            inventory[row['path']] = row
    prefix = str((folder/'converted_assets').relative_to(RESOURCE)) + '/'
    expected = {k for k in inventory if k.startswith(prefix)}
    actual = {str(p.relative_to(RESOURCE)) for p in (folder/'converted_assets').rglob('*') if p.is_file()}
    common.require(expected == actual and actual, 'Original source410 asset closure differs')
    assets = []
    for name in sorted(actual):
        record = common.artifact(RESOURCE/name)
        common.require(all(record[k] == inventory[name][k] for k in ('sha256', 'bytes')), 'Original converted asset changed')
        assets.append(record)
    receipt = folder/'replay_evidence.json'; historical = json.loads(receipt.read_text())
    receipt_expected = inventory[str(receipt.relative_to(RESOURCE))]
    common.require(all(common.artifact(receipt)[k] == receipt_expected[k] for k in ('sha256', 'bytes')), 'Historical asset receipt differs from independent inventory')
    common.require(historical['object_name'] == 'box' and historical['source_frames'] == 725 and
                   historical['urdfs']['object']['sha256'] == common.sha(object_urdf), 'Historical asset family/URDF binding differs')
    missing = historical['source_files'][0]
    common.require(missing['sha256'] == 'db9db31316ee247b0c8d3a1ca279f6aeed7a12f4d4d70d1d2f5acf824729dadf', 'Historical missing trajectory identity differs')
    binding = {'schema': 'arctic.primary_object_authored_g1_binding/1', 'number': 410,
        'sample_id': SAMPLE, 'source_file': OBJECT_REL, 'source_sha256': OBJECT_SHA,
        'raw_object': common.artifact(primary), 'identity_proof': common.artifact(identity_proof),
        'object_urdf': common.artifact(object_urdf), 'object_joint_limits_rad': limits,
        'hand_urdf': hand_urdf, 'asset_files': assets, 'original_checker': common.artifact(checker),
        'historical_asset_receipt': common.artifact(receipt),
        'historical_missing_robot_trajectory': missing, 'historical_trajectory_reconstructed': False,
        'source_array_changes': False, 'native_limits_changed': False,
        'conversion': {'position': 'released columns4:7 millimetres /1000', 'axis_angle': 'released columns1:4 radians unchanged', 'hinge': 'released column0 radians unchanged'},
        'robot_initialization': 'Authored zero native joints and fixed object-relative placement; no human hand trajectory or retargeted robot trajectory',
        'native_qualification': 'NOT_VALIDATED_NEW_OWN_CONTROLS_REQUIRED',
        'production_worker_admission': 'NOT_IMPLEMENTED_PRIMARY_SOURCE_CLOSURE_REQUIRED'}
    state['native_binding'] = binding
    return folder, state, binding


def prepare(identity_proof, out):
    import arctic_grasp_physx as native
    import prepare_arctic_g1_candidate as base
    folder, state, binding = resolve(identity_proof)
    original_supported = dict(native.SUPPORTED)
    supported = dict(native.SUPPORTED); supported[410] = (SAMPLE, 'box')
    scope = isolated_function(native.scope_for, {'SUPPORTED': supported})
    def first_state(root, number):
        common.require(Path(root).resolve() == RESOURCE and number == 410, 'Primary source adapter is exact410 only')
        return folder, copy.deepcopy(state)
    build = isolated_function(native.build_scene, {'SUPPORTED': supported, 'scope_for': scope, 'first_state': first_state})
    def fixture(destination, root, number):
        return build(destination, root=root, number=number, contact_link='right_index_PP',
            thumb_contact_link='right_thumb_DP', solver_profile='pgs', grasp_object_part='base', enable_wrist_rotation=False)
    author = isolated_function(base.prepare, {'_native_fixture': fixture})
    author(RESOURCE, out, number=410)
    common.require(native.SUPPORTED == original_supported, 'Native module globals were mutated')
    path = out/'g1_candidate.json'; candidate = json.loads(path.read_text())
    candidate['preparation_sources'].append(common.artifact(__file__))
    candidate['primary_source_adapter'] = common.artifact(__file__)
    candidate['source_validation_scope'] = 'PRIMARY_RELEASED_OBJECT_INITIAL_STATE_AUTHORED_G1'
    candidate['readiness'] = 'CPU_ONLY_NOT_ADMITTED_PRIMARY_SOURCE_CLOSURE_REQUIRED'
    candidate['historical_robot_trajectory_reconstructed'] = False
    path.write_text(json.dumps(candidate, indent=2, allow_nan=False)+'\n')
    base.preflight(out)
    common.write(out/'primary_source_binding.json', binding)
    common.write(out/'cpu_receipt.json', {'status': 'SOURCE410_PRIMARY_OBJECT_CPU_FIXTURE_AUTHORED_NOT_QUALIFIED',
        'candidate': common.artifact(path), 'binding': common.artifact(out/'primary_source_binding.json'),
        'author': common.artifact(__file__), 'original_native_modules_unmodified': True,
        'original_checker': binding['original_checker'], 'model_calls': 0, 'simulation_calls': 0,
        'next_gate': 'Explicit new primary-source closure branch, original native collision audit and own positive/no_action/wrong_action qualification; no original historical replay claim'})
    print(json.dumps({'status': 'CPU_ONLY_NOT_ADMITTED', 'candidate': str(path)}))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--identity-proof', type=Path, required=True); p.add_argument('--out', type=Path, required=True)
    a = p.parse_args(); prepare(a.identity_proof.resolve(), a.out.resolve())
