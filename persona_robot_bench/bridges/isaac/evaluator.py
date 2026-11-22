"""Explicit artifact checks; a dry-run command is never a successful replay."""
from pathlib import Path
import hashlib
import json
import math
from persona_robot_bench.evaluation.goal_state import unevaluated_result


def _visible_motion(evidence: dict) -> bool:
    """Check the actors declared by the replay, with the original route default.

    Signing has no manipulated object, while a skeleton replay can contain a
    single humanoid. Do not accept empty/incomplete actor lists or let unrelated
    visible geometry make up for a missing expected actor.
    """
    actors = evidence.get("expected_actors", ["left", "right", "object"])
    visible = evidence.get("maximum_rendered_actor_pixels", {})
    spans = evidence.get("rendered_actor_centroid_span_pixels", {})
    if (not isinstance(actors, list) or not actors
            or not all(isinstance(actor, str) and actor for actor in actors)
            or len(set(actors)) != len(actors)
            or not isinstance(visible, dict) or not isinstance(spans, dict)
            or set(visible) != set(actors) or set(spans) != set(actors)):
        return False
    for value in [*visible.values(), *spans.values()]:
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or value < 0):
            return False
    return all(visible[actor] >= 10 for actor in actors) and max(spans.values()) >= 0.5


def inspect_replay(output: str | Path) -> dict:
    output = Path(output)
    videos = [str(p) for p in output.rglob("*.mp4") if p.stat().st_size > 0]
    marker = (output / "replay.success").is_file()
    evidence_path = output / "replay_evidence.json"
    evidence = json.loads(evidence_path.read_text()) if evidence_path.is_file() else {}
    video = output / "replay.mp4"
    checksum = hashlib.sha256(video.read_bytes()).hexdigest() if video.is_file() else None
    review_file = output / "visual_review.json"
    review = json.loads(review_file.read_text()) if review_file.is_file() else {}
    verified = bool(
        marker and videos and evidence.get("status") == "PASS"
        and evidence.get("frames_written", 0) >= 2
        and evidence.get("frames_written") == evidence.get("requested_frames")
        and _visible_motion(evidence)
        and checksum == evidence.get("video_sha256")
    )
    result = {"completion_marker": marker, "videos": videos,
            "replay_verified": verified,
            "full_sequence_replayed": verified and evidence.get("full_sequence_replayed", False),
            "rendered_visibility_verified": verified,
            "visual_review_complete": verified and review.get("status") == "PASS"
            and review.get("video_sha256") == checksum,
            "research_metrics": None}
    result.update(unevaluated_result(
        "Kinematic replay QC does not demonstrate a task end-state caused by the robot or persona execution constraints",
        auxiliary_metrics={"replay_qc": {
            key: result[key] for key in ("replay_verified", "full_sequence_replayed",
                                        "rendered_visibility_verified", "visual_review_complete")}},
        scope="kinematic_replay_qc", provenance={"episode_origin": "kinematic_replay"}))
    return result
