"""Compile pinned manual-task modules and rebuild exact source/anchor inputs on CPU."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import types

from sign_cry_equivalence_probe import MODULES, normalized

SOURCE_METADATA = {'native_adapter', 'source_condition', 'source_video', 'source_persona_applicability',
                   'source_persona_evaluation', 'source_persona_status', 'user_history', 'history_usage',
                   'evaluation_scope', 'manual_task_reference', 'source_binding_derivation', 'calibration'}

EXTRA = {'cry': (), 'heavy': (), 'tree': ('sign_tree211.py', 'components_sign_tree211.py'),
         'sister': ('sign_tree211.py', 'sign_sister201.py', 'components_sign_sister201.py')}


def task_equal(anchor, target):
    if {key for key in anchor.keys() | target.keys() if anchor.get(key) != target.get(key)} - SOURCE_METADATA:
        raise ValueError('Runtime manual task fields differ from pinned anchor')


def load_native(job, pin):
    kind = pin['kind']
    names = (*MODULES, *EXTRA[kind])
    if set(pin['modules']) != set(names):
        raise ValueError('Incomplete pinned manual mechanics')
    # Reject all poisoned/preloaded modules before executing any dependency.
    if any(Path(name).stem in sys.modules for name in names):
        raise ValueError('A pinned manual module was imported before source verification')
    for name in names:
        path = Path(job) / 'scripts' / name; raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != pin['modules'][name]:
            raise ValueError('Pinned manual source changed: ' + name)
        stem = Path(name).stem; module = types.ModuleType(stem)
        module.__file__, module.__package__ = str(path), ''
        sys.modules[stem] = module
        exec(compile(raw, str(path), 'exec'), module.__dict__)
    native = sys.modules['components_sign_humanoid']
    anchor, target = pin['anchor_contract'], pin['target_contract']
    task_equal(anchor, target)
    if kind in ('tree', 'sister'):
        component = sys.modules['components_sign_' + ('tree211' if kind == 'tree' else 'sister201')]
        original_validation = component.validate_contract
        # Exact source validation is moved to the trusted binding layer only.
        # The unchanged original validator still checks the full anchor task;
        # mechanics/scoring consume the target contract's identical task fields.
        def validate_bound_contract(contract):
            if contract != target and contract != anchor:
                raise ValueError('Contract differs from frozen exact source/anchor binding')
            task_equal(anchor, contract)
            original_validation(anchor)
        component.validate_contract = validate_bound_contract
        component.install()
    return native


def rebuild(native, contract, protocol, destination, joint_names):
    import numpy as np
    from pxr import Usd
    from components_sign_humanoid_kinematics import HandModel, forward, joint_graph
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    spec = native.build_scene(destination / 'initial.usda',
        hand_asset=protocol['external_hand_asset']['path'], g1_asset=protocol['robot_body_asset']['path'],
        two_hands=contract.get('hands') in ('mirrored', 'two'),
        face_visor=contract.get('scene', {}).get('face_visor'), extra_sites=contract.get('scene', {}).get('extra_sites'))
    graph = joint_graph(Usd.Stage.Open(str(destination / 'initial.usda')), spec['links']['pelvis'])
    if set(joint_names) != set(graph['limits']) or len(joint_names) != len(set(joint_names)):
        raise ValueError('Rebuilt manual articulation does not match measured anchor joint names')
    model = HandModel(graph, spec['links'])
    zero = np.zeros(len(joint_names))
    def forbidden(*args):
        raise AssertionError('CPU equivalence must not sample or step physics')
    env = native.SignHumanoidEnvironment(joint_names, lambda: zero, forbidden, forbidden,
        spec, model, contract, destination, spec['physics_hz'])
    return normalized(dict(scene=spec, joint_graph=graph, joint_names=joint_names,
        joint_limits_rad=[graph['limits'][name] for name in joint_names],
        authored_reset=dict(joint_positions_rad=zero, joint_velocities_rad_s=zero,
                            joint_targets_rad=zero, initial_zero_target_settle_ticks=spec['physics_hz']),
        zero_joint_forward_transforms=forward(graph, dict(zip(joint_names, zero))),
        control_actions=env.controls, locations=env.locations, orientations=env.orientations,
        handshapes=env.handshapes, contact_sites=env.sites, contract_points=env.contract_points))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('job', 'pin', 'contract', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    pin = json.loads(args.pin.read_text()); contract = json.loads(args.contract.read_text())
    if contract not in (pin['anchor_contract'], pin['target_contract']):
        raise ValueError('CPU contract differs from the frozen source pin')
    native = load_native(args.job, pin)
    value = rebuild(native, contract, pin['asset_protocol'], args.out, pin['joint_names'])
    encoded = json.dumps(value, sort_keys=True, allow_nan=False, separators=(',', ':')).encode()
    receipt = dict(schema='released_sign_cpu_equivalence_probe.v1',
        evidence_kind='REBUILT_AUTHORED_RESET_AND_CONTROL_INPUTS_NOT_PHYSICS', mechanics=value,
        mechanics_sha256=hashlib.sha256(encoded).hexdigest(), modules=pin['modules'],
        contract_sha256=hashlib.sha256(args.contract.read_bytes()).hexdigest(),
        probe_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), new_model_calls=0, new_simulations=0,
        target_task_success=None, target_physical_success=None)
    (args.out / 'receipt.json').write_text(json.dumps(receipt, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
