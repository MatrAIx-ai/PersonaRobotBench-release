"""Read-only progress publication after each archived WLASL20 terminal attempt."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import types

ROOT = Path('/home/haichao/code/PersonaRobotBench-source-adapter-repair-20261113')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(base, out):
    base = Path(base).resolve()
    out = Path(out).resolve()
    out.mkdir(exist_ok=False)
    source = ROOT / 'scripts/wlasl_persona20_collect.py'
    raw = source.read_bytes()
    pins = {str(source): hashlib.sha256(raw).hexdigest(), str(Path(__file__).resolve()): sha(__file__)}
    collector = types.ModuleType('_w20_progress_collector')
    collector.__file__ = str(source)
    exec(compile(raw, str(source), 'exec'), collector.__dict__)
    report = ROOT / 'reports/v2d_persona20_20261114/wlasl'
    versions = report / 'progress_versions'
    versions.mkdir(exist_ok=True)
    canonical = report / 'sample_results.json'
    previous = None
    count = len(list(versions.glob('summary_*.json')))
    while True:
        for path, expected in pins.items():
            if sha(path) != expected:
                raise ValueError('Read-only progress source changed: ' + path)
        live = json.loads((base / 'suite01/live.json').read_text())
        state = (len(live['actuals']), live['status'] == 'ALL20_ORIGINAL_ATTEMPTS_RETAINED')
        if state != previous:
            count += 1
            version = versions / f'summary_{count:04d}.json'
            summary = collector.collect(base, version)
            temp = canonical.with_suffix('.tmp')
            temp.write_bytes(version.read_bytes())
            temp.replace(canonical)
            receipt = dict(status='FINAL' if state[1] else 'PUBLISHED',
                           terminal_attempts=state[0], source_pins=pins,
                           version={'path': str(version), 'sha256': sha(version)},
                           canonical={'path': str(canonical), 'sha256': sha(canonical)},
                           new_models=0, new_simulations=0, summary=summary)
            temp = out / 'state.tmp'
            temp.write_text(json.dumps(receipt, indent=2) + '\n')
            temp.replace(out / 'state.json')
            print(json.dumps({k: receipt[k] for k in ('status', 'terminal_attempts', 'canonical')}), flush=True)
            previous = state
        if state[1]:
            return
        time.sleep(15)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    run(args.base, args.out)
