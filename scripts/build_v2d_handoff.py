#!/usr/bin/env python3
"""Build real source-bound V2D profile handoffs locally; no model/simulator calls."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from persona_bridge.v2d import compile_v2d_handoff
from persona_bridge.v2d_criteria import freeze_support_criteria, score_v2d_episode


def write(path, value, *, private=False):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    if private:
        path.chmod(0o600)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-root", type=Path, required=True)
    parser.add_argument("--staging-root", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, help="Optional root for manifest-relative media/motion files; defaults to the pilot checkout")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--selection", type=Path, help="Existing frozen sample selection; never resampled")
    parser.add_argument("--clip-ids", type=int, nargs="*", default=[])
    parser.add_argument("--past-only", action="store_true", help="Require proven source chronology; may yield no history")
    parser.add_argument("--profile-fields", nargs="*", help="Exact source JSON pointers; default all source-verified fields")
    args = parser.parse_args(argv)
    if not args.selection and not args.clip_ids:
        parser.error("Provide --selection and/or --clip-ids")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("Use a fresh output directory to preserve earlier artifacts")
    pilot = args.pilot_root.resolve()
    sys.path.insert(0, str(pilot))
    from persona_robot_bench.datasets.registry import get_dataset
    from persona_robot_bench.persona.conditioning import EpisodeSpec, ConditioningChannels

    index_path = pilot / "motion_player/index.json"
    index_bytes = index_path.read_bytes()
    index = {x["number"]: x for x in json.loads(index_bytes)["samples"]}
    selected = []
    if args.selection:
        frozen = json.loads(args.selection.read_text())
        if frozen["index_sha256"] != hashlib.sha256(index_bytes).hexdigest():
            raise ValueError("Frozen selection no longer matches the source index")
        selected.extend(frozen["selected_ids"])
        for row in frozen["samples"]:
            if any(index[row["number"]].get(k) != v for k, v in row.items()):
                raise ValueError("Frozen selected source row changed")
    selected.extend(args.clip_ids)
    selected = list(dict.fromkeys(selected))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    result = {"schema_version": "persona_bridge.v2d_handoff_batch.v1",
              "scope": "Fresh source validation and offline public handoff; no model/simulator trials.",
              "model_calls": 0, "simulator_calls": 0, "samples": []}
    for number in selected:
        row = index[number]
        dataset, sid = row["dataset"], row["sample_id"]
        adapter = get_dataset(dataset, pilot / "manifests" / (dataset + ".json"), (args.source_root or pilot).resolve()).prepare()
        query = adapter.get_sample(sid)
        enrichment = args.staging_root.resolve() / "data/enrichment100" / (dataset + ".json")
        ep = EpisodeSpec(dataset, query.user_id, sid,
                         heldout_actions=() if dataset == "gait3d" else (query.semantic_action,),
                         history_mode="past_only" if args.past_only else "support_set",
                         allow_same_recording=True)
        channels = ConditioningChannels(explicit_fields=None if args.profile_fields is None else tuple(args.profile_fields))
        bundle = adapter.get_episode_conditioning(ep, channels, enrichment)
        handoff = compile_v2d_handoff(bundle)
        contract = freeze_support_criteria(handoff)
        score = score_v2d_episode(contract, handoff, None, task_success=None, task_checker_evidence=None)
        out = args.output_dir / ("clip_" + str(number))
        out.mkdir()
        write(out / "policy_input.json", handoff.payload)
        write(out / "criteria.private.json", contract.payload, private=True)
        write(out / "source_validation.private.json", bundle.to_dict(), private=True)
        write(out / "offline_score.json", score)
        result["samples"].append({"clip_id": number, **handoff.payload["binding"],
                                  "semantic_action": handoff.payload["semantic_action"],
                                  "profile_fact_count": len(handoff.payload["user_evidence"]["profile"]),
                                  "support_count": len(handoff.payload["support"]),
                                  "calibrated_criterion_evidence_count": 0,
                                  "history_protocol": handoff.payload["history_protocol"],
                                  "handoff_status": "CONTEXT_READY", "persona_status": "NOT_EVALUATED",
                                  "task_success": None, "personalized_goal_state_success": None,
                                  "policy_input": str(out.relative_to(args.output_dir) / "policy_input.json"),
                                  "handoff_sha256": handoff.sha256,
                                  "policy_file_sha256": hashlib.sha256((out / "policy_input.json").read_bytes()).hexdigest(),
                                  "reason": "Source facts/support preserved; no verified support-motion extractor/calibration or fresh task trial supplied."})
    write(args.output_dir / "summary.json", result)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
