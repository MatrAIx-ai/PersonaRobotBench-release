"""Leakage-aware support histories."""
import math


def recording_keys(sample):
    """Dataset-scoped original recording aliases, never local re-encode names."""
    context = sample.metadata.get('source_context', {})
    keys = set(context.get('recording_groups', []))
    for key in ('source_video_id', 'source_file'):
        value = sample.metadata.get(key)
        if value:
            keys.add(str(value))
    return {(sample.source_dataset, str(k)) for k in keys}


def same_recording(a, b):
    if a.source_dataset != b.source_dataset:
        return False
    if a.sample_id == b.sample_id:
        return True
    if recording_keys(a) & recording_keys(b):
        return True
    ah = set(a.metadata.get('source_context', {}).get('trajectory_hashes', []))
    bh = set(b.metadata.get('source_context', {}).get('trajectory_hashes', []))
    return bool(ah & bh)


def overlaps_or_unverifiable(a, b):
    """Within-recording split allowed only with known nonoverlapping source times."""
    if not same_recording(a, b):
        return False
    if a.sample_id == b.sample_id:
        return True
    times = [s.metadata.get("source_" + k, s.metadata.get("provenance", {}).get("source_" + k))
             for s in (a,b) for k in ("start_time", "end_time")]
    if any(not isinstance(t, (int,float)) or not math.isfinite(t) or t < 0 for t in times):
        return True
    a0, a1, b0, b1 = times
    if a1 <= a0 or b1 <= b0:
        return True
    return max(a0, b0) < min(a1, b1)


def support_history(samples, user_id, candidates=(), exclude_action=None, allow_same_recording=False):
    datasets = {s.source_dataset for s in [*samples, *candidates]}
    if len(datasets) > 1:
        raise ValueError('Support histories must be dataset scoped')
    conflicts = overlaps_or_unverifiable if allow_same_recording else same_recording
    return [s for s in samples if s.user_id == user_id
            and (exclude_action is None or s.semantic_action != exclude_action)
            and not any(conflicts(s, candidate) for candidate in candidates)]
