"""Source-only admission for complete amplitude rules, including conjunctions."""
from collections import defaultdict


def aggregate_gate(case, feature_names, gates):
    rules = [next(rule for rule in case['candidate_features'] if rule['feature'] == name) for name in feature_names]
    folds = [dict((fold['heldout_id'], fold) for fold in rule['folds']) for rule in rules]
    ids = set(folds[0]) if folds else set()
    if any(set(group) != ids for group in folds):
        raise ValueError('Aggregate calibration requires matching complete held-out folds')
    accepted, negative_rejections = [], []
    for sid in sorted(ids):
        group = [fold[sid] for fold in folds]
        if any(fold['training_ids'] != group[0]['training_ids'] for fold in group):
            raise ValueError('Aggregate calibration folds use different support')
        accepted.append(all(fold['accepted'] for fold in group))
        negatives = [{item['sample_id']: item for item in fold['same_action_wrong_user']} for fold in group]
        negative_ids = set(negatives[0])
        if any(set(items) != negative_ids for items in negatives):
            raise ValueError('Aggregate calibration requires the same negative examples')
        negative_rejections.extend(any(items[key]['rejected'] for items in negatives) for key in sorted(negative_ids))
    coverage = sum(accepted) / len(accepted) if accepted else None
    rejection = sum(negative_rejections) / len(negative_rejections) if negative_rejections else None
    return dict(features=list(feature_names), aggregation='all_constraints', support_count=len(case['support_ids']),
        heldout_same_user_coverage=coverage, same_action_wrong_user_rejection=rejection,
        heldout_count=len(accepted), wrong_user_comparisons=len(negative_rejections),
        eligible=bool(rules and len(case['support_ids']) >= gates['minimum_support']
            and len(ids) == len(case['support_ids']) and coverage is not None
            and coverage >= gates['minimum_same_user_coverage'] and rejection is not None
            and rejection >= gates['minimum_other_user_rejection']
            and all(rule['meets_historical_feasibility_gates'] for rule in rules)))


def admission(cases, feature_names, gates):
    checks = [aggregate_gate(case, feature_names, gates) for case in cases]
    return dict(eligible=bool(checks) and all(row['eligible'] for row in checks), cohorts=checks)


def source_only_single_feature(cases, gates):
    """Prefer the stable amplitude with largest worst-cohort coverage, then rejection."""
    choices = []
    for name in ('active_lateral_range', 'active_vertical_range', 'active_frontal_path'):
        result = admission(cases, [name], gates)
        if result['eligible']:
            choices.append((min(row['heldout_same_user_coverage'] for row in result['cohorts']),
                            min(row['same_action_wrong_user_rejection'] for row in result['cohorts']), name))
    return sorted(choices, key=lambda row: (-row[0], -row[1], row[2]))[0][2] if choices else None
