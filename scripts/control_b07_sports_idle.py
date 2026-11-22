"""Duration-matched sports idle diagnostic using the actual480Hz runtime.

No inference, recorded model actions, root commands, or external forces. Holds
the reset joint target for the same task duration as the selected model budget.
"""
import argparse
import importlib.util
from pathlib import Path
import sys


def main():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument('--task-hold-seconds', type=float, required=True)
    args, rest = p.parse_known_args()
    if not 0 < args.task_hold_seconds <= 12:
        raise ValueError('Explicit bounded task hold at most12seconds required')
    if '--mode' not in rest or rest[rest.index('--mode')+1] != 'idle':
        raise ValueError('This control only permits idle mode')
    file = Path(__file__).with_name('v2d_b07_sports_rate_episode.py')
    spec = importlib.util.spec_from_file_location('b07_sports_idle_base', file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    original_load = module.load
    def load(name, file):
        loaded = original_load(name, file)
        if name == 'v2d_laptop_episode':
            original_advance, original_publish = loaded.advance, loaded.atomic_json
            def advance(c, seconds, target):
                if c.get('initial_gate_passed') and not c.get('matched_idle_started'):
                    c['matched_idle_started'] = True
                    seconds = args.task_hold_seconds
                return original_advance(c, seconds, target)
            def publish(path, payload):
                if Path(path).name == 'episode.json':
                    payload = dict(payload)
                    payload.update(mode='duration_matched_idle_engineering_control',
                        control_task_hold_seconds=args.task_hold_seconds,
                        control_driver_sha256=loaded.sha(Path(__file__)),
                        fresh_astra_inference=False, model_calls=0, completed_model_turns=0,
                        auxiliary_control=True,
                        scope='Same480Hz scene/runtime,reset targets held;not a model or source-human evaluation')
                    snapshot = Path(path).parent/'control_driver_snapshot.py'
                    if not snapshot.exists():
                        snapshot.write_bytes(Path(__file__).read_bytes())
                return original_publish(path, payload)
            loaded.advance, loaded.atomic_json = advance, publish
        return loaded
    module.load = load
    sys.argv[1:] = rest
    return module.main()


if __name__ == '__main__':
    raise SystemExit(main())
