"""Model-only exact389 worker; each requested place_hand uses the qualified repair."""
import hashlib
import json
from pathlib import Path
import sys
import types


def load(job):
    job = Path(job)
    manifest = json.loads((job / 'prepared.json').read_text())
    pin = json.loads((job / 'bed389_native_pin.json').read_text())
    if (manifest['clip_id'] != 389 or manifest['mode'] != 'astra'
            or manifest['max_model_requests'] != 6 or manifest['broker_command'] is None
            or manifest['runtime'] != pin['runtime'] or pin['clip_id'] != 389):
        raise ValueError('Only exact389 six-call Astra mode is admitted')
    for name, h in manifest['frozen_source_hashes'].items():
        if hashlib.sha256((job / name).read_bytes()).hexdigest() != h:
            raise ValueError('Frozen BED input changed: ' + name)
    for name,h in pin['files'].items():
        if hashlib.sha256((job / 'scripts' / name).read_bytes()).hexdigest() != h:
            raise ValueError('Qualified BED executed source changed')
    def compiled(name):
        path = job / 'scripts' / name
        module = types.ModuleType('_bed_model_' + path.stem); module.__file__ = str(path)
        exec(compile(path.read_bytes(), str(path), 'exec'), module.__dict__)
        return module
    loader = compiled('sign_cry_equivalence_probe.py')
    native = loader.load_native(job, pin['modules'])
    placement = compiled('sign_bed_placement_adapter.py')
    placement.validate_contract(pin['placement_contract'])
    permitted={'source_condition','user_history','calibration','evaluation_scope','source_persona_applicability'}
    if {k for k in pin['placement_contract'].keys()|pin['original_contract'].keys()
            if pin['placement_contract'].get(k)!=pin['original_contract'].get(k)}-permitted:
        raise ValueError('Own389 differs from qualified BED physical contract')
    def validate_target(contract):
        if contract!=pin['original_contract']:raise ValueError('Own389 placement source/contract changed')
    # Private verified module only: retain own source metadata while accepting
    # the independently proven identical manual/physical fields.
    placement.validate_contract=validate_target
    if {k:v for k,v in pin['contract'].items() if k != 'native_adapter'} != pin['original_contract']:
        raise ValueError('Model contract differs from qualified manual task')
    repaired = placement.environment_class(native)
    class Environment(repaired):
        def __init__(self, *args, **kwargs):
            args = list(args)
            c = args[6] if len(args) > 6 else kwargs['contract']
            if c not in (pin['contract'], pin['original_contract']):
                raise ValueError('Unexpected BED source or criteria')
            if len(args) > 6: args[6] = pin['original_contract']
            else: kwargs['contract'] = pin['original_contract']
            super().__init__(*args, **kwargs)
    native.SignHumanoidEnvironment = Environment
    request = native.task_request
    def task_request(args, contract, skills, spec=None, profile=None):
        value = request(args, contract, skills, spec, profile)
        value['source_persona_evaluation'] = 'N/A'
        value['mechanics_qualification_scope'] = pin['contract']['native_adapter']['scope']
        return value
    native.task_request = task_request
    return native, loader, pin


def main():
    job = Path(__file__).resolve().parents[1]
    native, loader, pin = load(job)
    if '--preflight' in sys.argv:
        out = Path(sys.argv[sys.argv.index('--cpu-out') + 1])
        value = loader.rebuild(native, pin['contract'], pin['assets'], out, pin['joint_names'])
        if value['scene'] != pin['scene'] or value['control_actions'] != pin['original_control_actions']:
            raise ValueError('Fresh BED scene/reset/control rebuild differs from native qualification')
        report = dict(status='FRESH_BED_NATIVE_MECHANICS_AND_PLACEMENT_INTERFACE_VERIFIED',
            mechanics=value, modules=pin['modules'], files=pin['files'],
            new_model_calls=0, new_simulations=0, target_task_success=None, target_physical_success=None)
        (out / 'receipt.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        print(json.dumps(dict(status=report['status'], new_model_calls=0, new_simulations=0)))
        return 0
    if '--help' in sys.argv:
        return native.main()
    for flag, expected in (('--number', '389'), ('--mode', 'astra')):
        if sys.argv[sys.argv.index(flag) + 1] != expected: raise ValueError('BED model argv substitution')
    contract = Path(sys.argv[sys.argv.index('--contract') + 1])
    if json.loads(contract.read_text()) != pin['contract']: raise ValueError('BED contract substitution')
    return native.main()


if __name__ == '__main__': raise SystemExit(main())
