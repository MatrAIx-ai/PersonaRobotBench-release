"""WLASL source-history quantile calibration on authenticated measured actions.

The quantile choice used saved development outcomes. It must not be reported as
held-out validation. Original evidence and the preceding half-policy stay intact.
"""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path

from v2d_persona_distance_half import apply_score as half_score, load_policy as half_policy, require, number

ROOT = Path(__file__).resolve().parents[1]
VERSION = 'v2d_wlasl_source_quantile_v1'
POLICY_PATH = ROOT / 'configs/evaluation' / (VERSION + '.json')


def load_policy():
    raw = POLICY_PATH.read_bytes()
    p = json.loads(raw)
    require(p.get('version') == VERSION and p.get('scope') == 'wlasl'
            and p.get('source_quantiles') == [0.125, 0.875]
            and p.get('interpolation') == 'linear_n_minus_1'
            and p.get('minimum_evidence_count') == 2
            and p.get('parameter_search') is True
            and p.get('selected_on_saved_cohort') is True
            and p.get('per_sample_tuning') is False
            and p.get('held_out_validation') is False,
            'Changed WLASL calibration requires a new version')
    _, base_sha = half_policy()
    require(p.get('base_policy', {}).get('sha256') == base_sha,
            'WLASL calibration base policy changed')
    return p, hashlib.sha256(raw).hexdigest()


def quantile(values, q):
    require(0 <= q <= 1 and len(values) >= 2, 'Quantile needs at least two observations')
    values = sorted(number(v, 'source-history ratio') for v in values)
    require(values[0] >= 0, 'Negative source-history ratio')
    index = (len(values) - 1) * q
    low = int(index)
    return values[low] + (values[min(low + 1, len(values) - 1)] - values[low]) * (index - low)


def apply_score(score, criterion, *, read_artifact=None):
    """Apply one frozen dataset-wide rule; never edit/re-execute the action."""
    policy, sha = load_policy()
    require(score.get('persona_policy_version') != VERSION and score.get('schema') != VERSION,
            'WLASL calibration cannot be applied twice')
    base = half_score('wlasl', score, criterion, read_artifact=read_artifact)
    clauses = {c['feature']: c for c in criterion['constraints']}
    checks = []
    for measured in base['checks']:
        c = clauses[measured['feature']]
        evidence = c.get('evidence')
        require(isinstance(evidence, list) and len(evidence) >= policy['minimum_evidence_count'],
                'Missing source-history quantile evidence')
        values = [number(e.get('ratio'), 'source-history ratio') for e in evidence]
        require(all(e.get('sample_id') and e.get('action') for e in evidence),
                'Source-history sample/action provenance required')
        low, high = (quantile(values, q) for q in policy['source_quantiles'])
        old_low, old_high = measured['previous_bounds_inclusive']
        # A versioned P10/P90 source contract is required, not invented bounds.
        require(math.isclose(old_low, quantile(values, .1), rel_tol=1e-9, abs_tol=1e-12)
                and math.isclose(old_high, quantile(values, .9), rel_tol=1e-9, abs_tol=1e-12),
                'Original source interval is not its authenticated P10/P90 history')
        require(old_low <= low <= high <= old_high, 'Quantile interval exceeds original history interval')
        observed = measured['observed']
        checks.append(dict(feature=measured['feature'], observed=observed,
            units=measured['units'], original_bounds_inclusive=[old_low, old_high],
            previous_bounds_inclusive=measured['bounds_inclusive'], bounds_inclusive=[low, high],
            previous_predicate_pass=measured['passed'], passed=low <= observed <= high,
            source_quantiles=policy['source_quantiles'], source_evidence_count=len(values),
            source_history_in_bounds=sum(low <= v <= high for v in values),
            transformation='linear interpolated source-history P12.5/P87.5; no midpoint shrink'))
    value = base['persona_constraints_pass_original'] and all(c['passed'] for c in checks)
    return dict(schema=VERSION, persona_policy_version=VERSION, persona_policy_sha256=sha,
        dataset='wlasl', clip_id=base['clip_id'], source_run_sha256=base['source_run_sha256'],
        status='SCORED', persona_constraints_pass_original=base['persona_constraints_pass_original'],
        persona_constraints_pass_previous=base['persona_constraints_pass'],
        persona_constraints_pass=value, checks=checks,
        source_quantiles=policy['source_quantiles'], base_policy_version=base['persona_policy_version'],
        parameter_search=True, per_sample_tuning=False, selected_on_saved_cohort=True,
        held_out_validation=False, new_model_calls=0, new_simulations=0, new_actions=0,
        task_score_unchanged=True, original_scores_modified=False,
        scope='Source-history consistency with frozen neutral-control transfer; post-hoc development calibration, not held-out performance.')
