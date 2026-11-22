"""Bind permitted persona inputs to existing V2D/Isaac artifacts without copying them.

Only the separate model-input document is a policy input. The sidecar is an
evaluator/audit record and can refer to held-out trajectories and outcomes.
Neither successful export nor matching hashes establishes task success.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from persona_robot_bench.datasets.registry import get_dataset
from persona_robot_bench.persona.conditioning import ConditioningBundle, record_sha256
from persona_robot_bench.persona.schema import PersonaSample


def _json_bytes(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _pointer(value, pointer):
    if not pointer:
        return value
    if not isinstance(pointer, str) or not pointer.startswith("/"):
        raise ValueError("Evidence selector must be a JSON pointer")
    for part in pointer[1:].split("/"):
        part = part.replace("~1", "/").replace("~0", "~")
        if isinstance(value, list):
            if not part.isdigit() or str(int(part)) != part:
                raise ValueError("Invalid evidence array index")
            value = value[int(part)]
        else:
            value = value[part]
    return value


def _check_evidence(record, sample, dataset, bound, hash_pointers):
    if record.get("sample_id") != sample.sample_id:
        raise ValueError("Artifact evidence does not identify the conditioning query")
    if "user_id" in record:
        same_user = record["user_id"] == sample.user_id
    else:
        same_user = str(record.get("source_subject_id")) == str(sample.metadata.get("source_subject_id"))
    if not same_user:
        raise ValueError("Artifact evidence does not identify the conditioning participant")
    declared_dataset = record.get("source_dataset")
    allowed_datasets = {sample.source_dataset, *getattr(dataset, "display_names", ())}
    if declared_dataset and declared_dataset.casefold() not in {name.casefold() for name in allowed_datasets}:
        raise ValueError("Artifact evidence belongs to a different source dataset")
    pointers = dict(hash_pointers or {})
    if "replay_video" in bound and "video_sha256" in record:
        pointers.setdefault("replay_video", "/video_sha256")
    for name, selector in pointers.items():
        if name not in bound or _pointer(record, selector) != bound[name]["sha256"]:
            raise ValueError(f"Artifact differs from selected source evidence: {name}")
    return pointers


def _check_record_bindings(bundle, source):
    """A current manifest digest must not bless stale cached sample semantics."""
    dataset = bundle["episode"]["source_dataset"]
    current = {}
    for row in source["samples"]:
        sample = PersonaSample.from_index(dataset, row, source.get("license"))
        if sample.sample_id in current:
            raise ValueError("Duplicate source sample IDs")
        current[sample.sample_id] = sample.metadata.get("source_index_record", sample.to_dict())
    expected = bundle.get("provenance", {}).get("source_sample_hashes", {})
    required = {bundle["episode"]["query_id"], *bundle["episode"].get("candidate_ids", ()),
                *bundle.get("audit", {}).get("support_ids", ())}
    if not required <= expected.keys():
        raise ValueError("Conditioning lacks required source-sample hashes")
    for sid, digest in expected.items():
        if sid not in current or record_sha256(current[sid]) != digest:
            raise ValueError(f"Conditioning source sample changed: {sid}")


def _input_bindings(bundle, dataset, root):
    """Bind history/morphology bytes, including changes between build and export."""
    root = Path(root).resolve()
    result = {}

    def path_for(path):
        path = Path(path)
        return (path if path.is_absolute() else root / path).resolve()

    def bind(path, expected, prefix):
        path = path_for(path)
        if not expected or _sha(path) != expected:
            raise ValueError(f"Persona input source bytes do not match their provenance: {path.name}")
        name = prefix + hashlib.sha256(str(path).encode()).hexdigest()
        result[name] = {"path": str(path), "sha256": expected, "bytes": path.stat().st_size}

    def source_hashes(sample):
        mapping = {}
        files = sample.observation.get("files", {})
        provenance = sample.metadata.get("provenance", {})
        for key, digest in (("video", provenance.get("video_sha256", provenance.get("sha256"))),
                            ("skeleton", provenance.get("skeleton_sha256")),
                            ("motion", provenance.get("xsens", {}).get("sha256"))):
            if files.get(key) and digest:
                mapping[path_for(files[key])] = digest
        def walk(value):
            if isinstance(value, dict):
                if value.get("local_path") and value.get("sha256"):
                    mapping[path_for(value["local_path"])] = value["sha256"]
                for child in value.values():
                    walk(child)
            elif isinstance(value, list):
                for child in value:
                    walk(child)
        walk(provenance)
        return mapping

    persona = bundle["persona"]
    episode = bundle["episode"]
    excluded_targets = {episode["query_id"], *episode.get("candidate_ids", ())}
    permitted = set(bundle["audit"]["support_ids"])
    representations = list(persona.get("static_representations", []))
    for history in persona.get("history", []):
        sid = history["support_id"]
        if sid in excluded_targets or sid not in permitted:
            raise ValueError("Model-input history contains an excluded target")
        sample = dataset.get_sample(sid)
        if sample.user_id != episode["user_id"] or sample.semantic_action != history["semantic_action"]:
            raise ValueError("Model-input history identity/action differs from source")
        hashes = source_hashes(sample)
        for name, file in history.get("observation", {}).get("files", {}).items():
            if file != sample.observation.get("files", {}).get(name):
                raise ValueError("Model-input observation differs from permitted source history")
            bind(file, hashes.get(path_for(file)), "persona_input:")
        representations.extend(history.get("representations", []))
    for representation in representations:
        asset = representation["asset"]
        bind(asset["file"], asset["sha256"], "persona_input:")
    for item in bundle.get("audit", {}).get("explicit_leaf_evidence", {}).values():
        bind(item["source_file"], item["source_sha256"], "persona_source:")
    return result


def export_conditioning_sidecar(bundle, output, *, manifest, root=".", artifacts=None, evidence=None,
                                evidence_pointer="", evidence_artifact_hashes=None):
    """Write a fresh audit sidecar and a separate, target-free policy input.

    ``bundle`` is produced by ``build_conditioning``. Artifact paths are audit
    references only; they never enter ``bundle.model_input()``. Optional source
    evidence must identify the exact query participant and sample.
    """
    output, manifest = Path(output).resolve(), Path(manifest).resolve()
    input_path = output.with_name(output.stem + ".model_input.json")
    if output.exists() or input_path.exists():
        raise FileExistsError("Use fresh conditioning sidecar and model-input paths")
    record = bundle.to_dict()
    episode = record["episode"]
    dataset = get_dataset(episode["source_dataset"], manifest, root).prepare()
    _check_record_bindings(record, dataset.manifest)
    sample = dataset.get_sample(episode["query_id"])
    if sample.user_id != episode["user_id"]:
        raise ValueError("Conditioning query participant differs from the source manifest")
    manifest_sha = _sha(manifest)
    declared_sha = record.get("manifest_sha256", record.get("provenance", {}).get("source_manifest_sha256"))
    if declared_sha not in (None, manifest_sha):
        raise ValueError("Conditioning was built from a different source manifest")
    references = dict(artifacts or {})
    if any(name in ("source_manifest", "source_evidence") or name.startswith(("persona_input:", "persona_source:"))
           for name in references):
        raise ValueError("Source and persona-input artifact names are reserved")
    references["source_manifest"] = manifest
    original = None
    if evidence is not None:
        evidence = Path(evidence).resolve()
        original = _pointer(json.loads(evidence.read_text()), evidence_pointer)
        references["source_evidence"] = evidence
    elif evidence_pointer or evidence_artifact_hashes:
        raise ValueError("Evidence selectors require a source evidence file")
    bound = _input_bindings(record, dataset, root)
    for name, value in references.items():
        path = Path(value).resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        bound[name] = {"path": str(path), "sha256": _sha(path), "bytes": path.stat().st_size}
    hash_pointers = _check_evidence(original, sample, dataset, bound, evidence_artifact_hashes) if original is not None else {}
    model_input = bundle.model_input()
    input_bytes = _json_bytes(model_input)
    payload = {
        "format": "persona_robot_bench.conditioning_artifact_sidecar.v1",
        "scope": "audit_only; only model_input_file is a policy input",
        "episode": episode,
        "source_manifest_sha256": manifest_sha,
        "data_root": str(Path(root).resolve()),
        "conditioning_bundle": record,
        "conditioning_bundle_sha256": hashlib.sha256(_json_bytes(record)).hexdigest(),
        "model_input_file": input_path.name,
        "model_input_sha256": hashlib.sha256(input_bytes).hexdigest(),
        "artifacts": bound,
        "source_evidence_pointer": evidence_pointer,
        "evidence_artifact_hash_pointers": hash_pointers,
        "primary_task_success": "NOT_EVALUATED",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with input_path.open("xb") as stream:
        stream.write(input_bytes)
    with output.open("xb") as stream:
        stream.write(_json_bytes(payload))
    return output


def read_conditioning_sidecar(path, *, verify_artifacts=True):
    """Reimport a bound sidecar, rejecting changed persona inputs or artifacts."""
    path = Path(path).resolve()
    payload = json.loads(path.read_text())
    if payload.get("format") != "persona_robot_bench.conditioning_artifact_sidecar.v1":
        raise ValueError("Unsupported conditioning sidecar format")
    input_name = payload["model_input_file"]
    if Path(input_name).name != input_name:
        raise ValueError("Model input must be adjacent to its audit sidecar")
    input_path = path.parent / input_name
    if _sha(input_path) != payload["model_input_sha256"]:
        raise ValueError("Conditioning model input changed")
    actual = hashlib.sha256(_json_bytes(payload["conditioning_bundle"])).hexdigest()
    if actual != payload["conditioning_bundle_sha256"]:
        raise ValueError("Conditioning audit bundle changed")
    if payload["episode"] != payload["conditioning_bundle"]["episode"]:
        raise ValueError("Conditioning episode binding changed")
    expected_input = ConditioningBundle.from_dict(payload["conditioning_bundle"]).model_input()
    if hashlib.sha256(_json_bytes(expected_input)).hexdigest() != payload["model_input_sha256"]:
        raise ValueError("Model input does not match the audited conditioning bundle")
    if verify_artifacts:
        for name, item in payload["artifacts"].items():
            if _sha(item["path"]) != item["sha256"]:
                raise ValueError(f"Bound artifact changed: {name}")
        if payload["artifacts"]["source_manifest"]["sha256"] != payload["source_manifest_sha256"]:
            raise ValueError("Source manifest binding changed")
        manifest_path = Path(payload["artifacts"]["source_manifest"]["path"])
        source = json.loads(manifest_path.read_text())
        _check_record_bindings(payload["conditioning_bundle"], source)
        episode = payload["episode"]
        dataset = get_dataset(episode["source_dataset"], manifest_path, payload["data_root"]).prepare()
        allowed_names = {dataset.name, *getattr(dataset, "display_names", ())}
        if source["dataset"].casefold() not in {name.casefold() for name in allowed_names}:
            raise ValueError("Reimported source manifest belongs to another dataset")
        selected = [row for row in source["samples"] if row["sample_id"] == episode["query_id"]]
        if len(selected) != 1:
            raise ValueError("Reimported query is missing or ambiguous")
        sample = PersonaSample.from_index(episode["source_dataset"], selected[0], source.get("license"))
        if sample.user_id != episode["user_id"]:
            raise ValueError("Reimported query participant differs from the source manifest")
        expected_bindings = _input_bindings(payload["conditioning_bundle"], dataset, payload["data_root"])
        for name, value in expected_bindings.items():
            if payload["artifacts"].get(name) != value:
                raise ValueError("Persona input asset is missing or differs from its audit binding")
        if "source_evidence" in payload["artifacts"]:
            evidence = json.loads(Path(payload["artifacts"]["source_evidence"]["path"]).read_text())
            _check_evidence(_pointer(evidence, payload.get("source_evidence_pointer", "")), sample, dataset,
                            payload["artifacts"], payload.get("evidence_artifact_hash_pointers", {}))
    return {"sidecar": payload, "model_input": json.loads(input_path.read_text())}
