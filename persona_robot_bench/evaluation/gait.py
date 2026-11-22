"""Small, recording-disjoint Gait3D identity retrieval; no task-success claim.

Only released SMPL joints and original frame numbers enter the descriptor.
There is no learned model, fitted standardization, assumed FPS, or shape input.
"""
from collections import defaultdict
from statistics import fmean

from .goal_state import unevaluated_result
from .persona_consistency import counterfactual_pairs
from .retrieval import rank_candidates, ranking_metrics, validate_features
from persona_robot_bench.persona.history import same_recording, support_history


FEATURE_METHOD = "gait3d_root_relative_leg_scaled_distances_per_source_frame_v1"
_DISTANCES = (
    ("left_knee_to_pelvis", 4, 0), ("right_knee_to_pelvis", 5, 0),
    ("left_ankle_to_pelvis", 7, 0), ("right_ankle_to_pelvis", 8, 0),
    ("left_foot_to_pelvis", 10, 0), ("right_foot_to_pelvis", 11, 0),
    ("left_wrist_to_pelvis", 20, 0), ("right_wrist_to_pelvis", 21, 0),
    ("left_hand_to_pelvis", 22, 0), ("right_hand_to_pelvis", 23, 0),
    ("knee_separation", 4, 5), ("ankle_separation", 7, 8),
    ("foot_separation", 10, 11), ("wrist_separation", 20, 21),
    ("hand_separation", 22, 23),
)
_MOVING_JOINTS = (("left_knee", 4), ("right_knee", 5),
                  ("left_ankle", 7), ("right_ankle", 8),
                  ("left_foot", 10), ("right_foot", 11),
                  ("left_elbow", 18), ("right_elbow", 19),
                  ("left_wrist", 20), ("right_wrist", 21),
                  ("left_hand", 22), ("right_hand", 23))


def gait_features(sequence):
    """Rigid-transform/scale invariant distances and displacement per source frame.

    A fixed rigid transform of the whole sequence leaves these values unchanged.
    A changing camera orientation does not: this is still an observational pilot.
    Displacements across gaps are chords divided by the original frame-number
    difference, not reconstructed intermediate motion or physical speed.
    """
    import numpy as np

    joints = np.asarray(sequence["joints"], dtype=np.float64)
    raw_frames = np.asarray(sequence["frame_indices"])
    if joints.ndim != 3 or joints.shape[1:] != (24, 3) or len(joints) < 2:
        raise ValueError("Require at least two frames of SMPL24 joints [T,24,3]")
    if not np.isfinite(joints).all():
        raise ValueError("SMPL joints must be finite")
    if (raw_frames.shape != (len(joints),) or raw_frames.dtype.kind not in "iu"
            or np.any(raw_frames < 0)):
        raise ValueError("Original frame_indices must be nonnegative integers, one per frame")
    frames = raw_frames.astype(np.float64)
    gaps = np.diff(frames)
    if np.any(gaps <= 0):
        raise ValueError("Original frame_indices must be strictly increasing")
    norm = lambda values: np.linalg.norm(values, axis=-1)
    left_leg = norm(joints[:, 1] - joints[:, 4]) + norm(joints[:, 4] - joints[:, 7])
    right_leg = norm(joints[:, 2] - joints[:, 5]) + norm(joints[:, 5] - joints[:, 8])
    scale = float(np.median((left_leg + right_leg) / 2))
    if not np.isfinite(scale) or scale <= 1e-12:
        raise ValueError("Cannot normalize degenerate SMPL leg lengths")
    relative = (joints - joints[:, :1]) / scale
    names, vector = [], []

    def append_stats(label, values, quantiles):
        statistics = [("mean", np.mean(values)), ("std", np.std(values))]
        statistics.extend((f"p{q}", np.percentile(values, q)) for q in quantiles)
        for statistic, value in statistics:
            names.append(f"{label}.{statistic}")
            vector.append(float(value))

    for name, a, b in _DISTANCES:
        append_stats(f"distance_body_scale.{name}", norm(relative[:, a] - relative[:, b]), (10, 50, 90))
    for name, joint in _MOVING_JOINTS:
        displacement = norm(np.diff(relative[:, joint], axis=0)) / gaps
        append_stats(f"displacement_body_scale_per_source_frame.{name}", displacement, (50, 90))
    result = {
        "method": FEATURE_METHOD, "vector": vector, "feature_names": names,
        "normalization": "pelvis-relative joints divided by median mean bilateral hip-knee-ankle chain length",
        "timing": {"capture_fps": None, "observed_frames": len(joints),
                   "first_source_frame": int(raw_frames[0]), "last_source_frame": int(raw_frames[-1]),
                   "min_source_frame_gap": int(gaps.min()), "max_source_frame_gap": int(gaps.max()),
                   "displacement_unit": "body_scale_per_source_frame",
                   "intermediate_frames_reconstructed": False},
        "numeric_inputs": ["joints", "frame_indices"],
    }
    # Provenance remains outside the numeric vector; no identity/shape/camera is used.
    result["provenance"] = {key: sequence[key] for key in
                            ("sequence_index_sha256", "source_frame_sha256", "source_kind")
                            if key in sequence}
    validate_features({"sequence": result})
    return result


def _protocol_role(sample):
    role = sample.metadata.get("condition", {}).get("protocol_role")
    partition = sample.metadata.get("provenance", {}).get("source_partition")
    official_role = {"PROBE_SET": "probe", "GALLERY_SET": "gallery"}.get(partition)
    if role is not None and official_role is not None and role != official_role:
        raise ValueError(f"Conflicting probe/gallery provenance: {sample.sample_id}")
    role = role or official_role
    if role not in ("probe", "gallery"):
        raise ValueError(f"Explicit probe/gallery role required: {sample.sample_id}")
    return role


def evaluate_gait3d(samples, features):
    """Two folds, one support and one same-action candidate per identity.

    Candidate pools stay fixed across users within each fold. Every support is
    checked against every candidate for shared recording aliases/trajectory hashes.
    No support replacement, chronological claim, or cross-action inference occurs.
    """
    samples = list(samples)
    if not samples or {s.source_dataset for s in samples} != {"gait3d"}:
        raise ValueError("Require nonempty Gait3D-only samples")
    if {s.semantic_action for s in samples} != {"walking"}:
        raise ValueError("This protocol requires the common documented walking action")
    if len({s.sample_id for s in samples}) != len(samples):
        raise ValueError("Duplicate sample IDs")
    validate_features(features)
    by_user = defaultdict(dict)
    for sample in samples:
        if sample.sample_id not in features:
            raise ValueError(f"Missing gait features: {sample.sample_id}")
        context = sample.metadata.get("source_context", {})
        for field in ("recording_groups", "trajectory_hashes"):
            values = context.get(field)
            if not isinstance(values, list) or not values or not all(isinstance(v, str) and v.strip() for v in values):
                raise ValueError(f"Original {field} required: {sample.sample_id}")
        role = _protocol_role(sample)
        if role in by_user[sample.user_id]:
            raise ValueError("Require exactly one probe and one gallery per user")
        by_user[sample.user_id][role] = sample
    if len(by_user) < 2 or any(set(pair) != {"probe", "gallery"} for pair in by_user.values()):
        raise ValueError("Require at least two users, each with one probe and one gallery")

    episodes, skipped, folds = [], [], []
    for support_role, candidate_role in (("probe", "gallery"), ("gallery", "probe")):
        fold_id = f"{support_role}_support_{candidate_role}_candidates"
        supports = [by_user[user][support_role] for user in sorted(by_user)]
        candidates = [by_user[user][candidate_role] for user in sorted(by_user)]
        candidate_ids = sorted(s.sample_id for s in candidates)
        folds.append({"fold_id": fold_id, "support_role": support_role, "candidate_role": candidate_role,
                      "support_ids": sorted(s.sample_id for s in supports), "candidate_ids": candidate_ids,
                      "candidate_count": len(candidates), "recall_at_5_trivial": len(candidates) <= 5})
        for user in sorted(by_user):
            history = support_history(supports, user, candidates)
            if not history:
                support = by_user[user][support_role]
                skipped.append({"fold_id": fold_id, "user_id": user, "support_id": support.sample_id,
                                "reason": "support_shares_recording_or_trajectory_with_candidate_pool",
                                "conflicting_candidate_ids": sorted(c.sample_id for c in candidates if same_recording(support, c))})
                continue
            ranking = rank_candidates(history, candidates, features)
            relevant = {s.sample_id for s in candidates if s.user_id == user}
            episodes.append({"fold_id": fold_id, "user_id": user, "semantic_action": "walking",
                             "condition": {"candidate_role": candidate_role},
                             "support_ids": [s.sample_id for s in history], "candidate_ids": candidate_ids,
                             "ranking": [s.sample_id for s in ranking], "relevant_ids": sorted(relevant),
                             "metrics": ranking_metrics(ranking, relevant)})
    metrics = ({"Recall@1": fmean(e["metrics"]["Recall@1"] for e in episodes),
                "Recall@5": fmean(e["metrics"]["Recall@5"] for e in episodes),
                "mAP": fmean(e["metrics"]["AP"] for e in episodes)} if episodes else None)
    result = {
        "status": ("PARTIAL" if skipped else "PASS") if episodes else "NOT_APPLICABLE",
        "status_scope": "offline retrieval execution coverage, not task success",
        "dataset": "gait3d", "feature_method": FEATURE_METHOD,
        "protocol": "two_fold_probe_gallery_recording_disjoint_identity_retrieval",
        "support_recording_policy": "different_from_every_candidate_recording_and_trajectory",
        "indexed_samples": len(samples), "samples_with_features": len(samples), "user_count": len(by_user),
        "expected_episode_count": 2 * len(by_user), "episode_count": len(episodes),
        "complete_episode_coverage": len(episodes) == 2 * len(by_user),
        "folds": folds, "episodes": episodes, "skipped": skipped, "metrics": metrics,
        "cross_action": {"status": "NOT_APPLICABLE", "reason": "All selected observations have the walking action"},
        "metric_roles": {"metrics": "auxiliary_compatibility_alias", "episode_metrics": "auxiliary_retrieval"},
        "limitations": [
            "Small selected identity-retrieval smoke test; no population-level or robot-personalization claim",
            "Recall@5 is trivial with five or fewer candidates; each pool has one positive per user",
            "Released joints are ROMP estimates, not measured motion capture",
            "Shape/body-proportion, view, pose-estimator and recording/session effects can confound identity retrieval",
            "Uniform scale and fixed rigid transforms are removed; changing viewpoint is not eliminated",
            "Frame indices do not provide capture FPS: chord displacement per source frame is not physical speed",
            "Sparse-frame gaps hide intermediate motion and make temporal summaries sampling-dependent",
            "Different recordings do not establish different sessions or chronological ordering",
            "Identity, camera, beta/shape parameters and labels do not enter descriptor vectors",
        ],
    }
    result.update(unevaluated_result(
        "Offline identity retrieval supplies no robot execution or independently verified goal-state evidence",
        auxiliary_metrics={"retrieval": metrics}, scope="offline_identity_retrieval",
        provenance={"kind": "offline_identity_retrieval", "episode_origin": "released_gait3d_observations"}))
    result["counterfactual"] = counterfactual_pairs(result)
    result["auxiliary_metrics"]["counterfactual_retrieval"] = result["counterfactual"]
    return result
