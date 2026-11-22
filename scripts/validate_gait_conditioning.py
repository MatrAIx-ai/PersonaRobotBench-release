#!/usr/bin/env python3
"""Check same-action Gait histories using the actual recording-disjoint retrieval folds."""
import _bootstrap
import argparse
from dataclasses import replace
import json
from pathlib import Path
from persona_robot_bench.datasets.gait3d import Gait3DDataset
from persona_robot_bench.persona.conditioning import EpisodeSpec, ConditioningBundle, file_sha256


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--offline", type=Path, required=True)
    p.add_argument("--enrichment", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    dataset = Gait3DDataset(args.manifest, root).prepare()
    offline = json.loads(args.offline.read_text())
    if offline["manifest_sha256"] != dataset.manifest_sha256:
        raise ValueError("Retrieval protocol belongs to a different manifest")
    results = []
    for row in offline["episodes"]:
        assert len(row["relevant_ids"]) == 1
        episode = EpisodeSpec("gait3d", row["user_id"], row["relevant_ids"][0],
                              tuple(row["candidate_ids"]), heldout_actions=())
        bundle = dataset.get_episode_conditioning(episode, enrichment=args.enrichment)
        assert bundle.audit["support_ids"] == sorted(row["support_ids"])
        assert len(bundle.audit["support_ids"]) == 1
        assert ConditioningBundle.from_dict(bundle.to_dict()).model_input() == bundle.model_input()
        payload = json.dumps(bundle.model_input())
        for sid in row["candidate_ids"]:
            for path in dataset.samples[sid].observation["files"].values():
                assert path not in payload, "A target file leaked into history"
        past = dataset.get_episode_conditioning(replace(episode, history_mode="past_only"), enrichment=args.enrichment)
        assert past.audit["support_ids"] == [], "No Gait capture chronology is released here"
        results.append({"fold": row["fold_id"], "user_id": row["user_id"],
                        "support_ids": bundle.audit["support_ids"], "candidate_count": len(row["candidate_ids"]),
                        "past_only_support_count": 0})
    report = {"status": "PASS", "samples": len(dataset.samples), "episodes": len(results),
              "manifest_sha256": dataset.manifest_sha256, "offline_sha256": file_sha256(args.offline),
              "enrichment_sha256": file_sha256(args.enrichment), "results": results,
              "cross_action": False, "chronological_history_available": False,
              "scope": "Verified one other-recording walking support per identity; target artifacts excluded",
              "primary_personalized_goal_state_success": "NOT_EVALUATED"}
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "results"}, indent=2))


if __name__ == "__main__":
    main()
