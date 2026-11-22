#!/usr/bin/env python3
"""Export episode-safe persona inputs, separately from evaluator artifact bindings."""
import _bootstrap
import argparse
import json
from pathlib import Path

from persona_robot_bench.datasets.registry import ADAPTERS, get_dataset
from persona_robot_bench.persona.conditioning import EpisodeSpec, ConditioningChannels
from persona_robot_bench.bridges.conditioning import export_conditioning_sidecar, read_conditioning_sidecar


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=ADAPTERS)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--sample-id", required=True)
    parser.add_argument("--candidate-id", action="append", default=[])
    parser.add_argument("--heldout-action", action="append", default=[])
    parser.add_argument("--history-mode", choices=("support_set", "past_only"), default="support_set",
                        help="past_only requires verified comparable source clocks and preceding support")
    parser.add_argument("--allow-same-recording", action="store_true",
                        help="Allow only verified nonoverlapping support intervals from the same recording")
    parser.add_argument("--include-static-representations", action="store_true")
    parser.add_argument("--include-history-representations", action="store_true")
    parser.add_argument("--without-identity", action="store_true")
    parser.add_argument("--without-explicit-persona", action="store_true")
    parser.add_argument("--without-history", action="store_true")
    parser.add_argument("--explicit-field", action="append",
                        help="Optional released persona leaf allowlist, using the conditioning API's field paths")
    parser.add_argument("--enrichment", type=Path,
                        help="Source-bound enrichment JSON; defaults to data/enrichment/DATASET.json when present")
    parser.add_argument("--artifact", action="append", default=[], metavar="NAME=PATH")
    parser.add_argument("--evidence", type=Path,
                        help="Optional artifact JSON that must identify the same query sample and user")
    parser.add_argument("--evidence-pointer", default="", help="JSON pointer to the query row in a legacy batch report")
    parser.add_argument("--evidence-artifact-hash", action="append", default=[], metavar="NAME=JSON_POINTER",
                        help="Bind an artifact to its recorded hash within the selected evidence row")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    manifest = args.manifest or root / "manifests" / (args.dataset + ".json")
    dataset = get_dataset(args.dataset, manifest, root).prepare()
    query = dataset.get_sample(args.sample_id)
    episode = EpisodeSpec(source_dataset=args.dataset, user_id=query.user_id, query_id=query.sample_id,
                          candidate_ids=tuple(args.candidate_id),
                          heldout_actions=tuple(args.heldout_action or [query.semantic_action]),
                          history_mode=args.history_mode, allow_same_recording=args.allow_same_recording)
    channels = ConditioningChannels(
        identity=not args.without_identity, explicit_persona=not args.without_explicit_persona,
        explicit_fields=args.explicit_field, static_representations=args.include_static_representations,
        history=not args.without_history, history_representations=args.include_history_representations)
    enrichment_dir = "data/enrichment100" if dataset.manifest.get("pilot_phase") == "expanded_100" else "data/enrichment"
    enrichment_path = args.enrichment or root / enrichment_dir / (args.dataset + ".json")
    enrichment = enrichment_path if enrichment_path.is_file() else None
    if args.enrichment and enrichment is None:
        parser.error("The explicitly requested enrichment file does not exist")
    bundle = dataset.get_episode_conditioning(episode, channels=channels, enrichment=enrichment)
    artifacts = {}
    for item in args.artifact:
        if "=" not in item:
            parser.error("--artifact must have NAME=PATH form")
        name, path = item.split("=", 1)
        if not name or not path or name in artifacts:
            parser.error("Artifact names must be nonempty and unique")
        artifacts[name] = Path(path)
    hash_pointers = {}
    for item in args.evidence_artifact_hash:
        if "=" not in item:
            parser.error("--evidence-artifact-hash must have NAME=JSON_POINTER form")
        name, pointer = item.split("=", 1)
        if name in hash_pointers or name not in artifacts:
            parser.error("Evidence hash references must name unique provided artifacts")
        hash_pointers[name] = pointer
    output = export_conditioning_sidecar(bundle, args.output, manifest=manifest, root=root,
                                         artifacts=artifacts, evidence=args.evidence,
                                         evidence_pointer=args.evidence_pointer, evidence_artifact_hashes=hash_pointers)
    checked = read_conditioning_sidecar(output)
    print(json.dumps({"sidecar": str(output),
                      "model_input": str(output.parent / checked["sidecar"]["model_input_file"]),
                      "sample_id": query.sample_id, "user_id": query.user_id,
                      "primary_task_success": "NOT_EVALUATED"}, indent=2))


if __name__ == "__main__":
    main()
