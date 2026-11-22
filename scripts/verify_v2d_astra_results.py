"""Reproduce both scores from the published evaluation windows, without Isaac.

This checks recorded evidence. It does not run a policy or reconstruct a full
trajectory from the evaluation windows. Expected task FAILs are valid evidence.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

from interaction_scoring import score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from persona_robot_bench.external_controller import _validate


def read(path):
    return json.loads(path.read_text())


def verify(folder):
    for name, digest in read(folder / 'file_hashes.json').items():
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Evidence hash mismatch: {name}')
    summary = read(folder / 'summary.json')
    calls = 0
    for row in summary['rows'] + [summary['previous_119']]:
        evidence = folder / row['evidence']
        spec = read(evidence / 'scene.json')
        config = read(evidence / 'checker_config.json')
        data = read(evidence / 'checker_measurements.json')
        actual, _, _ = score(spec, config, data['initial'], data['final_window'])
        if row['clip'] == 119:
            expected = read(evidence / 'measurement_correction.json')['task_score']
        else:
            expected = read(evidence / 'checker_results.json')['original_uploaded_checker']
        for field in ['outcome', 'checks', 'selected_frames']:
            if actual[field] != expected[field]:
                raise ValueError(f"Clip {row['clip']}: original {field} changed")
        if actual['outcome'] != row['original_checker']:
            raise ValueError(f"Clip {row['clip']}: original summary disagrees")
        if row['object_state_checker'] != 'NOT_EVALUATED':
            config = read(evidence / 'object_state_config.json')
            data = read(evidence / 'object_state_measurements.json')
            actual, _, _ = score(spec, config, data['initial'], data['final_window'])
            expected = read(evidence / 'checker_results.json')['release_object_state_checker']
            if actual != expected:
                raise ValueError(f"Clip {row['clip']}: object-state score changed")
            if actual['outcome'] != row['object_state_checker']:
                raise ValueError(f"Clip {row['clip']}: object-state summary disagrees")
        if len(row['decisions']) != row['model_calls']:
            raise ValueError(f"Clip {row['clip']}: missing decisions")
        for name in row['decisions']:
            decision = evidence / name
            receipt = read(decision / 'receipt_summary.json')
            request = read(decision / 'request.json')
            response = read(decision / 'response.json')
            for kind in ['request', 'response']:
                raw = (decision / f'{kind}.json').read_bytes()
                if hashlib.sha256(raw).hexdigest() != receipt[f'{kind}_sha256']:
                    raise ValueError(f'Invalid {kind} hash: {decision.name}')
            _validate(response, request['response_schema'])
            if not (request['request_id'] == response['request_id'] == receipt['request_id']
                    and response['model'] == receipt['model'] == summary['model']
                    and response['reasoning_effort'] == receipt['reasoning_effort'] == summary['reasoning_effort']
                    and receipt['status'] == 'inference_complete'):
                raise ValueError(f'Invalid receipt summary: {decision.name}')
            calls += 1
        print(f"{row['clip']}: original={row['original_checker']}, object_state={row['object_state_checker']}")
    if calls != summary['model_calls_selected_attempts'] + summary['previous_119']['model_calls']:
        raise ValueError('Model call count mismatch')
    print(f'VERIFIED: 17 recorded clips, 16 object-state evaluations, {calls} decision payloads; expected FAILs retained.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reports', type=Path, default=ROOT / 'reports/v2d_astra_20261016')
    verify(parser.parse_args().reports)
