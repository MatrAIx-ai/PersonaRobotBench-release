#!/usr/bin/env python3
"""Package existing two-case evidence without calling a model or simulator.

Raw receipts and compressed traces preserve exact original bytes. Large replay
videos and inference inputs remain external, with their original paths and hashes.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import re


SMALL_FILES = (
    "run.json", "metrics.json", "public_context.json", "native/controls.json",
    "native/prepared.json", "native/public_context.json", "native/public_handoff.json",
    "native/persona/binding.json", "native/persona/criteria.private.json",
    "native/run/protocol.json", "native/run/execution.json",
    "native/run/provider_audit.json", "native/run/final_evidence_audit.json",
    "native/run/task_score.json", "native/run/source_persona_score.json",
    "native/run/physical_quality.json", "native/run/replay_review/contact_sheet.jpg",
    "native/run/replay_review/render_verification.json",
)
COMPRESS_FILES = (
    "native/run/job/evidence/trace.json", "native/run/job/evidence/events.json",
    "native/run/job/evidence/verification.json", "native/run/job/evidence/scene.json",
    "native/run/job/evidence/initial.usda",
)
SECRET_PATTERNS = (
    rb"\bsk-[A-Za-z0-9_-]{20,}", rb"\bgh[pousr]_[A-Za-z0-9]{20,}",
    rb"\bhf_[A-Za-z0-9]{20,}", rb"(?i)bearer\s+[A-Za-z0-9._-]{20,}",
    rb"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----",
    rb'(?i)"(?:api_key|password|access_token|refresh_token|authorization)"\s*:\s*"[^"\s]+"',
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def source_file(root, relative):
    path = root / relative
    if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(root):
        raise ValueError("Expected an original regular evidence file within the run")
    return path


def secret_hits(data):
    return sum(len(re.findall(pattern, data)) for pattern in SECRET_PATTERNS)


def put_exact(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError("Refusing to replace different previously packaged evidence: " + str(path))
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def model_events(path):
    events = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    allowed = {"thread.started", "turn.started", "item.completed", "turn.completed"}
    if not events or not any(e.get("type") == "turn.completed" for e in events):
        raise ValueError("No completed model receipt")
    for event in events:
        if event.get("type") not in allowed:
            raise ValueError("Unexpected event type; inspect manually before packaging")
        if event.get("type") == "item.completed" and event.get("item", {}).get("type") != "agent_message":
            raise ValueError("Only final agent-message receipt events may be packaged")
    return sorted({event["type"] for event in events})


def plan_case(raw_root, number):
    root = (raw_root / f"clip{number}_run01").resolve()
    run = load(source_file(root, "run.json"))
    protocol = load(source_file(root, "native/run/protocol.json"))
    audit = load(source_file(root, "native/run/provider_audit.json"))
    if (run.get("clip_id") != number or run.get("status") != "COMPLETED"
            or run.get("valid_executions") != 1 or protocol.get("clip") != number
            or audit.get("backend") != "codex" or audit.get("status") != "PASS_PROVIDER_AND_SOURCE_BINDING"
            or (protocol.get("model"), protocol.get("reasoning_effort")) != ("gpt-6-astra", "medium")):
        raise ValueError("Run does not match the completed one-episode Codex Astra Medium protocol")
    files = [(relative, False) for relative in SMALL_FILES]
    files += [(relative, True) for relative in COMPRESS_FILES]
    optional = root / "instruction_acceptance.json"
    if optional.is_file():
        files.append(("instruction_acceptance.json", False))
    receipts = []
    external = ["native/run/replay_review/replay.mp4"]
    for folder in sorted((root / "native/run/job/inference").iterdir()):
        if not folder.is_dir():
            continue
        relative = str(folder.relative_to(root))
        invocation = load(source_file(root, relative + "/invocation.json"))
        response = source_file(root, relative + "/response.json")
        if (invocation.get("backend") != "codex"
                or (invocation.get("model"), invocation.get("reasoning_effort")) != ("gpt-6-astra", "medium")
                or invocation.get("response_sha256") != digest(response.read_bytes())):
            raise ValueError("Inference identity or response checksum mismatch")
        event_types = model_events(source_file(root, relative + "/events.jsonl"))
        for name in ("invocation.json", "response.json", "events.jsonl"):
            files.append((relative + "/" + name, False))
        for name, hash_key in (("request.json", "request_sha256"), ("prompt.txt", "prompt_sha256")):
            path = source_file(root, relative + "/" + name)
            if digest(path.read_bytes()) != invocation[hash_key]:
                raise ValueError("Original inference input checksum mismatch")
            external.append(relative + "/" + name)
        receipts.append({"request_id": invocation["request_id"], "receipt": relative + "/invocation.json",
                         "event_types": event_types, "usage": invocation.get("usage"),
                         "status": invocation.get("status")})
    if len(receipts) != audit.get("model_calls") or len(receipts) != run["metrics"]["model_calls"]:
        raise ValueError("Model-call count differs between receipts and scored run")
    for receipt in sorted((root / "native/run/job/spool").glob("*/responses/*.receipt.json")):
        relative = str(receipt.relative_to(root))
        files.append((relative, False))
    packed = []
    hits = 0
    for relative, compressed in files:
        path = source_file(root, relative)
        original = path.read_bytes()
        if path.suffix != ".jpg":
            hits += secret_hits(original)
        encoded = gzip.compress(original, compresslevel=9, mtime=0) if compressed else original
        if compressed and gzip.decompress(encoded) != original:
            raise ValueError("Compression did not preserve original bytes")
        packed.append((relative + (".gz" if compressed else ""), encoded,
                       {"source_path": str(path), "source_relative_path": relative,
                        "source_bytes": len(original), "source_sha256": digest(original),
                        "encoding": "gzip" if compressed else "identity",
                        "stored_bytes": len(encoded), "stored_sha256": digest(encoded),
                        **({"uncompressed_sha256": digest(original)} if compressed else {})}))
    external_records = []
    for relative in external:
        path = source_file(root, relative)
        data = path.read_bytes()
        external_records.append({"source_path": str(path), "source_relative_path": relative,
                                 "bytes": len(data), "sha256": digest(data),
                                 "reason_not_copied": "Large replay retained externally" if path.suffix == ".mp4"
                                     else "Original model input retained externally; only model receipts copied"})
    return {"clip_id": number, "raw_root": str(root), "model_calls": len(receipts), "api_calls": 0,
            "requested_model": protocol["model"], "requested_reasoning_effort": protocol["reasoning_effort"],
            "served_version_independently_reported": False, "code_commit": protocol["commit"],
            "valid_executions": run["valid_executions"], "task_success": run["task_success"],
            "persona_success": run["persona_success"], "physical_quality": run["physical_quality"],
            "model_receipts": receipts, "external_artifacts": external_records}, packed, hits


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-bytes", type=int, default=5 * 1024 * 1024)
    args = parser.parse_args(argv)
    if args.max_bytes <= 0:
        parser.error("--max-bytes must be positive")
    plans = [plan_case(args.raw_root.resolve(), number) for number in (658, 651)]
    hits = sum(plan[2] for plan in plans)
    if hits:
        raise ValueError(f"Secret-pattern scan hit count: {hits}; no evidence copied")
    size = sum(len(data) for _, packed, _ in plans for _, data, _ in packed)
    if size > args.max_bytes:
        raise ValueError("Evidence exceeds configured compact-package limit")
    manifest = {"schema": "v2d_persona_smoke_evidence.v1", "packager_sha256": digest(Path(__file__).read_bytes()),
                "source_root": str(args.raw_root.resolve()), "model_calls": sum(p[0]["model_calls"] for p in plans),
                "api_calls": 0, "packaging_model_calls": 0, "packaging_simulation_runs": 0,
                "secret_scan_hit_count": hits, "payload_bytes": size,
                "scope": "Exact recorded two-episode evidence. Source persona is a frozen same-user support-consistency proxy, not identity validation or complete physical-scene certification.",
                "verification": "For each copied artifact compare stored_sha256, then gzip-decompress when encoded and compare source_sha256/uncompressed_sha256. Original paths inside evidence are preserved, not rewritten.",
                "cases": []}
    for case, packed, _ in plans:
        case["artifacts"] = []
        for relative, data, record in packed:
            destination = Path(f"clip{case['clip_id']}") / relative
            put_exact(args.output / destination, data)
            case["artifacts"].append({"path": destination.as_posix(), **record})
        manifest["cases"].append(case)
    manifest_data = (json.dumps(manifest, indent=2, allow_nan=False) + "\n").encode()
    put_exact(args.output / "evidence_manifest.json", manifest_data)
    print(json.dumps({"packaged_payload_bytes": size, "artifact_count": sum(len(p[1]) for p in plans),
                      "model_calls_recorded": manifest["model_calls"], "api_calls_recorded": 0,
                      "secret_scan_hit_count": hits, "manifest": str(args.output / "evidence_manifest.json")}, indent=2))


if __name__ == "__main__":
    main()
