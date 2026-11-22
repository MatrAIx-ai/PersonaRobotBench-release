#!/usr/bin/env python3
"""Run up to ten selected videos per dataset through V2D, sharing the local VLM.

Accepts a canonical manifest or provenance-rich source index. Source identity and
semantic action are copied only from the supplied annotations. Model predictions
are stored separately. Run with the V2D environment's Python executable.
"""
import argparse
import json
import logging
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from persona_robot_bench.bridges.video_to_data.adapter import V2DAdapter, inspect_ingestion, valid_segment_bounds, sample_directory_name


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index", type=Path, required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--data-root", type=Path, default=Path.cwd())
    p.add_argument("--v2d-root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--limit", type=int, default=10)
    p.add_argument("--sample-id", help="Retry exactly one selected sample into a new output directory")
    p.add_argument("--vlm-fps", type=int, default=2)
    p.add_argument("--embedding-fps", type=float, default=1.0)
    p.add_argument("--debug-vlm", action="store_true", help="Save raw segmentation response in the log")
    p.add_argument("--backend", choices=["local", "vllm"], default="local")
    args = p.parse_args()
    if not 1 <= args.limit <= 10:
        p.error("Pilot limit must be between one and ten")
    index = json.loads(args.index.read_text())
    samples = index["samples"] if isinstance(index, dict) else index
    if args.sample_id:
        samples = [sample for sample in samples if str(sample["sample_id"]) == args.sample_id]
    samples = samples[:args.limit]
    if args.vlm_fps < 1 or args.embedding_fps <= 0:
        p.error("Sampling rates must be positive")
    if not samples:
        p.error("No accessible selected samples")
    adapter = V2DAdapter(args.v2d_root)
    sys.path.insert(0, str(adapter.checkout / "video_ingestion_agent/src"))
    from video_ingestion_agent.ingestion import load_config, run_pipeline
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.debug_vlm:
        logging.getLogger("video_ingestion_agent.ingestion.segmentation.segmenter").setLevel(logging.DEBUG)
    results = []
    for sample in samples:
        sid = str(sample["sample_id"])
        user = sample.get("user_id") or sample.get("user", {}).get("user_id")
        action = sample.get("action") or sample.get("task", {}).get("semantic_action")
        if user is None or not action:
            p.error("Every video requires released identity and action annotations")
        files = sample.get("observation", {}).get("files") or sample.get("files", {})
        # Motion-first datasets retain their skeleton/MANO source_file. Prefer
        # the explicitly indexed video when a later authorized download adds it.
        source = files.get("video") or files.get("rgb") or sample.get("source_file")
        if isinstance(source, dict):
            source = source.get("path")
        if not source:
            p.error(f"No local video for {sid}")
        video = (args.data_root / source).resolve()
        run = (args.output / sample_directory_name(sid)).resolve()
        if run.exists() and any(run.iterdir()):
            p.error(f"Use a new output directory; preserving {run}")
        run.mkdir(parents=True)
        handler = logging.FileHandler(run / "pipeline.log")
        logging.getLogger().addHandler(handler)
        result = {"sample_id": sid, "dataset": args.dataset, "user_id": str(user),
                  "semantic_action": action, "video": str(video), "source_index": str(args.index),
                  "upstream_revision": adapter.revision(), "backend": args.backend,
                  "model": "Qwen/Qwen3-VL-8B-Instruct", "annotations_are_model_predictions": True,
                  "reconstruction_status": "NOT_APPLICABLE"}
        try:
            metadata = adapter.verify_video(video)
            (run / "video_probe.json").write_text(json.dumps(metadata, indent=2))
            config_path = adapter.write_ingestion_config(run, args.backend)
            config_data = json.loads(config_path.read_text())
            config_data["models"]["vlm_fps"] = args.vlm_fps
            config_data["processing"]["fps"] = args.embedding_fps
            config_path.write_text(json.dumps(config_data, indent=2) + "\n")
            config = load_config(config_path)
            state = run_pipeline(video_path=str(video), run_dir=run, config=config)
            segments = [clip.model_dump(mode="json") for clip in state["clips"]]
            result.update(status="PASS" if segments else "FAIL", segments=segments,
                          final_status=state["status"], db_paths=state.get("db_paths", {}))
            result.update(inspect_ingestion(run))
            result["boundaries_valid"] = valid_segment_bounds(segments, metadata)
            if not result["boundaries_valid"]:
                result["status"] = "FAIL"
            if result["status"] == "PASS" and not result["pipeline_artifacts_complete"]:
                result["status"] = "PARTIAL"
        except Exception as exc:
            result.update(status="FAIL", segments=[], error=f"{type(exc).__name__}: {exc}")
            logging.error(traceback.format_exc())
        finally:
            logging.getLogger().removeHandler(handler)
            handler.close()
        (run / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        results.append(result)
        (args.output / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
        print(f"{args.dataset} {sid}: {result['status']}", flush=True)
    return int(any(row["status"] != "PASS" for row in results))


if __name__ == "__main__":
    raise SystemExit(main())
