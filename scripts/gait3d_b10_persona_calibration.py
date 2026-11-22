"""Calibrate the frozen Gait3D source-persona step-length check on human data only.

For each B10 query recording, the band comes from the same user's other
recording (gait3d_support). The query's own measured median then tests
whether the band accepts the same person (own-user acceptance) and how often
the 24 other users' bands also accept it (wrong-persona acceptance). The query
only evaluates the frozen rule; it never sets a threshold. No robot is involved.
"""
import argparse
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
from gait3d_support import B10, NORMALIZATION, data_root, step_ratios, support_profile, _manifest, _index  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gait3d-root', type=Path)
    p.add_argument('--out', type=Path, default=ROOT/'reports/gait3d_b10_persona_calibration.json')
    a = p.parse_args()
    from persona_robot_bench.datasets.gait3d import Gait3DDataset
    index, manifest, root = _index(), _manifest(), data_root(a.gait3d_root)
    rows = []
    for n in B10:
        sample = index[n]
        support = support_profile(n, root)
        path = root/manifest[sample['sample_id']]['files']['smpl_sequence_index']
        ratios = step_ratios(Gait3DDataset.read_smpl_sequence(path)['joints'])[0] if path.is_file() else []
        rows.append({'video_id': n, 'sample_id': sample['sample_id'], 'user_id': sample['user_id'],
                     'support_available': support['available'], 'band': support.get('band'),
                     'support_reason': support.get('reason'), 'query_steps': len(ratios),
                     'query_median_step_length_leg_ratio': statistics.median(ratios) if ratios else None})
    evaluable = [r for r in rows if r['support_available'] and r['query_median_step_length_leg_ratio'] is not None]
    for r in evaluable:
        value = r['query_median_step_length_leg_ratio']
        r['own_band_accepts'] = r['band'][0] <= value <= r['band'][1]
        others = [o for o in evaluable if o['user_id'] != r['user_id']]
        r['other_user_bands_accepting'] = sum(o['band'][0] <= value <= o['band'][1] for o in others)
        r['other_user_bands'] = len(others)
    own = [r['own_band_accepts'] for r in evaluable]
    wrong = [r['other_user_bands_accepting']/r['other_user_bands'] for r in evaluable if r['other_user_bands']]
    report = {'batch': 'B10', 'measurement': NORMALIZATION, 'checker': 'gait_source_step_length_v1',
              'support_rule': 'same anonymous user, other recording; recording groups and frame hashes disjoint; query motion never used to set the band',
              'evaluable_queries': len(evaluable), 'unavailable': [r['video_id'] for r in rows if r not in evaluable],
              'own_user_acceptance_rate': sum(own)/len(own) if own else None,
              'mean_wrong_user_acceptance_rate': sum(wrong)/len(wrong) if wrong else None,
              'interpretation': ('A source-persona PASS is informative only to the extent own-user acceptance exceeds wrong-user '
                                 'acceptance. ROMP-predicted joints and unknown capture FPS limit this measurement; cadence is not evaluated.'),
              'rows': rows}
    a.out.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({k: report[k] for k in ('evaluable_queries', 'own_user_acceptance_rate', 'mean_wrong_user_acceptance_rate')}))


if __name__ == '__main__':
    main()
