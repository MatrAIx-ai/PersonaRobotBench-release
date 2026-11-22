"""Re-score recorded completion episodes; this does not run a simulator."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.transfer_benchmark import TransferBenchmark


def score(path):
    with np.load(path, allow_pickle=False) as data:
        header = json.loads(str(data['__header__']))
        arrays = {key.replace('__', '/'): data[key]
                  for key in data.files if key != '__header__'}
    if header['format'] != 'persona_robot_bench.episode/1':
        raise ValueError('Unknown episode format')
    meta = header['meta']
    name = meta['native_evidence']['array'].split('/')[1]
    if name not in ('lifted_transfer', 'cup_grasp'):
        raise ValueError('Expected a Task 68 or 69 episode')
    bridge = TransferBenchmark(ROOT / 'tasks' / name)
    episode = SimpleNamespace(meta=meta, arrays=arrays, time=arrays['time'])
    pose = arrays['objects/container/pose'][-1].tolist()
    state = bridge.with_evidence({'container': {
        'position': pose[:3], 'orientation_wxyz': pose[3:7]}}, episode)
    persona = meta['persona']
    own = bridge.evaluate(state, persona)
    other = bridge.evaluate(state, 'B' if persona == 'A' else 'A')
    audit = bridge.execution_audit(episode)
    runtime = meta.get('physics') is True and meta.get('scope') == 'runtime'
    ok = runtime and own['success'] and not other['success'] and all(audit['checks'].values())
    return {'episode': path.name, 'runtime': runtime, 'success': own['success'],
            'opposite_persona_success': other['success'], 'checks': own['checks'],
            'metrics': own['metrics'], 'audit': audit, 'ok': ok}


if __name__ == '__main__':
    paths = [Path(p) for p in sys.argv[1:]] or sorted(Path(__file__).parent.glob('*.npz'))
    if not paths:
        raise SystemExit('No recorded episodes found')
    results = [score(p) for p in paths]
    print(json.dumps(results, indent=2, allow_nan=False))
    raise SystemExit(0 if all(r['ok'] for r in results) else 1)
