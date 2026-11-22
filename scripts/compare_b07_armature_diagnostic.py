"""Compare one retained action under an explicit fourteen-hand-armature change.

The comparison covers this engineering segment only, not a fresh model episode,
hardware validation, or acceptance of any other ID or a whole task trajectory.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from audit_b07_astra_evidence import read, sha
from compare_b07_first_action_diagnostic import summarize


def compare(baseline, candidate):
    a, b = summarize(baseline), summarize(candidate)
    ea, eb = read(baseline/'episode.json'), read(candidate/'episode.json')
    keys = ['physics_hz', 'contract_sha256', 'source_model_episode_sha256', 'source_action_sha256',
            'velocity_caps', 'effort_caps', 'joint_limits', 'solver', 'frames', 'start_index']
    equal = {key:a[key] == b[key] for key in keys}
    if (not all(equal.values()) or ea['actions'] != eb['actions']
            or ea['dependency_sha256'] != eb['dependency_sha256']
            or ea['source_handoff_sha256'] != eb['source_handoff_sha256']):
        raise ValueError('Uncontrolled action/clock/contract/caps/configuration difference')
    variant = eb.get('explicit_armature_variant')
    if (not variant or not variant['authored_layer_edit_revert_equal']
            or variant['parent_scene_sha256'] != ea['source_scene_sha256']
            or variant['candidate_scene_sha256'] != eb['source_scene_sha256']):
        raise ValueError('No independently verified armature-only scene delta')
    if not all(a['historical_reproduction_exact_arrays'].values()):
        raise ValueError('Baseline does not reproduce retained model measurements exactly')
    names = ea['joint_names']
    old = np.asarray(ea['provenance']['joint_armatures_kg_m2'])
    new = np.asarray(eb['provenance']['joint_armatures_kg_m2'])
    hand = np.array(['_hand_' in n for n in names])
    if (eb['joint_names'] != names or hand.sum() != 14 or (old[hand] != 0).any()
            or (new[hand] != float(np.float32(.1))).any() or not np.array_equal(old[~hand], new[~hand])):
        raise ValueError('Loaded runtime armatures differ from the declared experiment')
    for row in (a, b):
        for key in ('velocity_caps', 'effort_caps', 'joint_limits'):
            row.pop(key)
    # Candidate dynamics intentionally differ: do not present its measurements
    # as reproduction of the old model run, even though summarize exposes them.
    b.pop('historical_reproduction_exact_arrays')
    b.pop('historical_reproduction_frames')
    return dict(schema='b07_retained_action_armature_comparison.v1', fixed_inputs_equal=equal,
        baseline=a, candidate=b, explicit_armature_variant=variant,
        historical_baseline_reproduced_exactly=True, changed_loaded_hand_armatures=14,
        primary_comparison_frames=a['historical_reproduction_frames'],
        model_inference_reused=True, new_model_calls=0,
        new_engineering_physics_frames=a['frames']+b['frames'],
        no_task_or_hardware_acceptance_claim=True, thresholds_modified=False,
        limitation='Armature changes initialization and later dynamics;this segment cannot certify a whole task or other scenes.',
        auditor_sha256=sha(Path(__file__)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('baseline', 'candidate', 'output'):
        p.add_argument('--'+name, type=Path, required=True)
    args = p.parse_args()
    result = compare(args.baseline, args.candidate)
    with args.output.open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(json.dumps({key:result[key] for key in ['historical_baseline_reproduced_exactly',
        'changed_loaded_hand_armatures', 'primary_comparison_frames', 'new_model_calls']}))


if __name__ == '__main__':
    main()
