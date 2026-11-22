"""Rebuild CRY scene/reset/control tables on CPU; never step physics or score a target.

The native modules are compiled from their verified source bytes without pyc. The
output describes authored scene/reset inputs, not measured physical success.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import types

MODULES = ('components_sign_humanoid_kinematics.py', 'components_sign_humanoid_scene.py',
           'components_sign_humanoid_metrics.py', 'components_sign_humanoid.py')


def load_native(job, modules):
    """Execute only the four qualification-pinned mechanics modules, from source."""
    if set(modules) != set(MODULES):
        raise ValueError('Incomplete CRY native mechanics pin')
    for name in MODULES:
        stem = Path(name).stem
        if stem in sys.modules:
            raise ValueError('Pinned native module was imported before verification: ' + stem)
        path = Path(job) / 'scripts' / name
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != modules[name]:
            raise ValueError('Changed CRY native source: ' + name)
        module = types.ModuleType(stem)
        module.__file__, module.__package__ = str(path), ''
        sys.modules[stem] = module
        exec(compile(raw, str(path), 'exec'), module.__dict__)
    return sys.modules['components_sign_humanoid']


def normalized(value):
    if isinstance(value, dict):
        return {str(key): normalized(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [normalized(item) for item in value]
    if hasattr(value, 'tolist'):
        return value.tolist()
    return value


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
    if set(joint_names) != set(graph['limits']) or len(joint_names) != 51:
        raise ValueError('Rebuilt CRY articulation does not match measured anchor joint names')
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
    parser.add_argument('--job', type=Path, required=True)
    parser.add_argument('--pin', type=Path, required=True)
    parser.add_argument('--contract', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    pin = json.loads(args.pin.read_text())
    native = load_native(args.job, pin['modules'])
    value = rebuild(native, json.loads(args.contract.read_text()), pin['asset_protocol'], args.out,
                    pin['joint_names'])
    encoded = json.dumps(value, sort_keys=True, allow_nan=False, separators=(',', ':')).encode()
    report = dict(schema='cry_native_cpu_mechanical_equivalence.v1', evidence_kind='REBUILT_AUTHORED_RESET_AND_CONTROL_INPUTS_NOT_PHYSICS',
        mechanics=value, mechanics_sha256=hashlib.sha256(encoded).hexdigest(), modules=pin['modules'],
        contract_sha256=hashlib.sha256(args.contract.read_bytes()).hexdigest(),
        probe_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), new_model_calls=0, new_simulations=0,
        target_task_success=None, target_physical_success=None)
    (args.out / 'receipt.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
