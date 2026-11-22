"""CPU-only source preparation against the archived eight walking controls.

This does not run a model or a simulator and never manufactures per-clip task
success. It binds shared measured controls to each source's actual files.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from persona_bridge.v2d_native_run import WALKING_IDS
from persona_bridge.v2d_registry import load_inventory


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def validate_source_sequence(index_path, user_id):
    """Return verified file hashes; checks remain active under Python -O."""
    index_path = Path(index_path)
    index = read(index_path)
    if index.get("source_dataset") != "Gait3D" or str(index.get("user_id")) != str(user_id):
        raise ValueError("Source dataset/user does not match the frozen identity: " + str(index_path))
    frames = index.get("frames")
    if not isinstance(frames, list) or not frames or len(frames) != index.get("expected_frames"):
        raise ValueError("Source frame inventory is empty or incomplete: " + str(index_path))
    hashes = {str(index_path): sha(index_path)}
    for frame in frames:
        member = Path(frame["file"])
        if member.is_absolute() or ".." in member.parts:
            raise ValueError("Source frame path must stay within its sequence: " + str(member))
        path = index_path.parent / member
        if path.stat().st_size != frame["bytes"] or sha(path) != frame["sha256"]:
            raise ValueError("Source frame bytes/SHA differ from the released inventory: " + str(path))
        if str(path) in hashes:
            raise ValueError("Duplicate source frame path: " + str(path))
        hashes[str(path)] = frame["sha256"]
    return hashes, len(frames)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--staging-root", type=Path, required=True)
    parser.add_argument("--runtime-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "reports/v2d_release_20261112")
    args = parser.parse_args()
    staging, runtime, output = (p.resolve() for p in (args.staging_root, args.runtime_root, args.output))
    attempt = ROOT / "outputs/v2d_release_20261112" / ("walking_prepare_" + uuid.uuid4().hex[:8])
    attempt.mkdir(parents=True)
    env = dict(os.environ, PRB_RUNTIME_ROOT=str(runtime), PRB_DATA_ROOT=str(staging))
    inventory = {x["clip_id"]: x for x in load_inventory(ROOT, staging_root=staging)}
    manifests = {s["sample_id"]: s for s in read(ROOT / "manifests/gait3d.json")["samples"]}
    results = []
    for clip in WALKING_IDS:
        item = inventory[clip]
        folder = attempt / f"clip_{clip}"
        command = [sys.executable, "-m", "persona_bridge.run", "--subtask", "v2d", "--clip-id", str(clip),
                   "--staging-root", str(staging), "--runtime-root", str(runtime), "--prepare-only",
                   "--no-render", "--output", str(folder)]
        result = dict(clip_id=clip, checks={}, input_sha256={}, external_input_sha256={},
            scope="Source-bound preparation and shared eight-control free-base G1 walking qualification; no per-clip model execution, source-style or source-persona claim",
            source_persona_status="NOT_EVALUATED", new_api_calls=0, new_physics_runs=0,
            shared_physical_control_episodes=8, task_success=None, persona_success=None, valid_executions=0)
        try:
            completed = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True, timeout=60)
            (attempt / f"clip_{clip}.log").write_text(completed.stdout + completed.stderr)
            report = read(folder / "run.json")
            result["preparation"] = dict(path=str(folder.relative_to(ROOT)), command=command, status=report["status"])
            result["checks"]["fresh_source_preparation"] = completed.returncode == 0 and report["status"] == "PREPARED"
            result["checks"]["native_registry_resolved"] = not item["unresolved_reasons"]
            prepared = read(folder / "native/prepared.json")
            controls = read(prepared["controls"])
            result["checks"]["eight_measured_controls_pass"] = controls["status"] == "PASS_CONTROLS" and len(controls["controls"]) == 8 and all(r["matches_expectation"] for r in controls["controls"])
            for filename in ("run.json", "native/prepared.json", "native/public_context.json", "native/public_handoff.json"):
                receipt = output / "preparation" / f"clip_{clip}" / filename
                receipt.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(folder / filename, receipt)
                result["input_sha256"][str(receipt.relative_to(ROOT))] = sha(receipt)
            for path, digest in prepared["input_sha256"].items():
                path = Path(path)
                if path.is_relative_to(folder):
                    continue  # Frozen preparation receipts are retained above.
                if path.is_relative_to(ROOT) and not path.is_relative_to(ROOT / "outputs"):
                    result["input_sha256"][str(path.relative_to(ROOT))] = digest
                else:
                    result["external_input_sha256"][str(path)] = digest
            for relative in ("persona_bridge/run.py", "persona_bridge/v2d_run.py", "persona_bridge/v2d_native_run.py",
                             "scripts/v2d_profile_handoff.py", "scripts/validate_v2d_walking_release.py"):
                result["input_sha256"][relative] = sha(ROOT / relative)
            enrichment = staging / "data/enrichment100/gait3d.json"
            result["external_input_sha256"][str(enrichment)] = sha(enrichment)
            public = read(folder / "native/public_handoff.json")
            source = manifests[item["sample_id"]]
            query_and_support = [source["source_file"]]
            query_and_support += [manifests[s["support_id"]]["source_file"] for s in public["support"]]
            frame_count = 0
            for relative in dict.fromkeys(query_and_support):
                index_path = staging / relative
                verified, count = validate_source_sequence(index_path, source["user_id"])
                result["external_input_sha256"].update(verified)
                frame_count += count
            result["checks"]["query_and_same_user_support_motion_files_verified"] = True
            result["source_motion_files_verified"] = frame_count
            result["source_binding"] = {key: item[key] for key in ("dataset", "sample_id", "user_id", "source_record_sha256", "source_manifest", "source_file")}
            result["source_binding"]["support_ids"] = [s["support_id"] for s in public["support"]]
            result["source_binding"]["source_clock_available"] = False
            result["checks"]["source_persona_not_promoted_to_success"] = report["persona_success"] is None and report["metrics"]["source_persona"] == "NOT_EVALUATED"
        except Exception as exc:
            result["checks"]["validation_completed"] = False
            result["error"] = f"{type(exc).__name__}: {exc}"
        result["eligible"] = bool(result["checks"]) and all(v is True for v in result["checks"].values())
        result["validated_at"] = datetime.now(timezone.utc).isoformat()
        dump(output / "validation" / f"clip_{clip}.json", result)
        results.append(result)
        print(clip, result["eligible"], result.get("error", ""), flush=True)
    dump(attempt / "summary.json", dict(samples=len(results), eligible=sum(r["eligible"] for r in results),
                                       new_api_calls=0, new_physics_runs=0))
    return 0 if all(r["eligible"] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
