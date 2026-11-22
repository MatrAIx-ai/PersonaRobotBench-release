"""Same-action retrieval using held-out, recording-disjoint user histories."""
import math
import json
from statistics import fmean
from persona_robot_bench.persona.history import support_history
from persona_robot_bench.evaluation.goal_state import unevaluated_result


def validate_features(features):
    dimensions = set()
    for record in features.values():
        vector = record["vector"]
        if not vector or any(not math.isfinite(v) for v in vector):
            raise ValueError("Features must be nonempty finite numeric vectors")
        dimensions.add(len(vector))
    if len(dimensions) > 1:
        raise ValueError("Feature dimensions do not match")


def rank_candidates(history, candidates, features):
    if not history:
        raise ValueError("Cannot estimate user representation without support history")
    validate_features(features)
    vectors = [features[s.sample_id]["vector"] for s in history]
    centroid = [fmean(dimension) for dimension in zip(*vectors)]
    return sorted(candidates, key=lambda s: (
        sum((a-b)**2 for a,b in zip(centroid, features[s.sample_id]["vector"])), s.sample_id))


def ranking_metrics(ranking, relevant):
    if not relevant:
        raise ValueError("Retrieval episode must contain at least one positive")
    ids = [s.sample_id for s in ranking]
    hits, precision_sum = 0, 0.0
    for rank, sample_id in enumerate(ids, 1):
        if sample_id in relevant:
            hits += 1
            precision_sum += hits / rank
    return {"Recall@1": len(set(ids[:1]) & relevant) / len(relevant),
            "Recall@5": len(set(ids[:5]) & relevant) / len(relevant),
            "AP": precision_sum / len(relevant)}


def evaluate(samples, features, *, cross_action=True, allow_same_recording=False):
    validate_features(features)
    datasets = {s.source_dataset for s in samples}
    if len(datasets) > 1:
        raise ValueError("Evaluate datasets separately; anonymous user IDs are dataset-scoped")
    available = [s for s in samples if s.sample_id in features]
    episodes, skipped = [], []
    def condition_key(sample):
        condition = sample.metadata.get("condition", {})
        # Released dialect/semantic variants cannot serve as a pure signer-style contrast.
        # Whole-session workload remains a documented observational confound, not a trial label.
        return json.dumps({"variation_id": condition.get("variation_id")}, sort_keys=True)
    groups = sorted({(s.semantic_action, condition_key(s)) for s in available})
    for action, condition in groups:
        candidates = [s for s in available if s.semantic_action == action and condition_key(s) == condition]
        users = sorted({s.user_id for s in candidates})
        if len(users) < 2:
            skipped.append({"action": action, "condition": json.loads(condition),
                            "reason": "fewer_than_two_candidate_users_with_matching_condition"})
            continue
        for user in users:
            history = support_history(available, user, candidates, action if cross_action else None,
                                      allow_same_recording=allow_same_recording)
            if not history:
                skipped.append({"action": action, "user_id": user, "reason": "no_disjoint_support"})
                continue
            ranking = rank_candidates(history, candidates, features)
            relevant = {s.sample_id for s in candidates if s.user_id == user}
            episodes.append({"user_id": user, "semantic_action": action, "condition": json.loads(condition),
                "support_ids": [s.sample_id for s in history], "candidate_ids": sorted(s.sample_id for s in candidates),
                "ranking": [s.sample_id for s in ranking], "relevant_ids": sorted(relevant),
                "metrics": ranking_metrics(ranking, relevant)})
    metrics = ({"Recall@1": fmean(e["metrics"]["Recall@1"] for e in episodes),
                "Recall@5": fmean(e["metrics"]["Recall@5"] for e in episodes),
                "mAP": fmean(e["metrics"]["AP"] for e in episodes)} if episodes else None)
    result = {"status": "PASS" if episodes else "NOT_APPLICABLE", "metrics": metrics,
            "protocol": "leave_action_out" if cross_action else "recording_disjoint_support",
            "support_recording_policy": "same_recording_disjoint_intervals" if allow_same_recording else "different_recording",
            "indexed_samples": len(samples), "samples_with_features": len(available),
            "episode_count": len(episodes), "episodes": episodes, "skipped": skipped,
            "limitations": ["Pilot validation only; no population-level research claim",
                "Recall@5 is trivial when candidate count is at most five",
                "Raw visual motion statistics may encode camera, background and source-site confounds"]}
    result.update(unevaluated_result(
        "Identity retrieval does not observe a task end-state or verify persona execution constraints",
        auxiliary_metrics={"retrieval": metrics}, scope="offline_identity_retrieval",
        provenance={"episode_origin": "offline_identity_retrieval"}))
    result["metric_roles"] = {"metrics": "auxiliary_compatibility_alias",
                              "episode_metrics": "auxiliary_retrieval"}
    return result
