"""Prepare a research cohort from released MatrAIx synthetic persona outputs.

Only the downloader, decoder and audit code belong in the benchmark release.
Dataset rows and derived user records must remain in a local research output
directory under the upstream dataset terms. No language model or GPU is used.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import sys
import urllib.request

from .general_profiles import load_feature_subset
from .memory import validate_user_evidence


DATASET = "MatrAIx2026/MatrAIx_Persona_1M"
REVISION = "8b1073ab23d0c0ba0928386a041bac55e5365ddc"
SHARD = "data/persona-1m-0006.parquet"
SHARD_SHA256 = "602cfb8baf198ca9cef778f5508340695e963dfcdb5e97fd2f0fc277cff39b83"
CODEBOOK_SHA256 = "a02221ff32c2bc135c5e4290e1383081188712ee88f5c341f5fdb56d3d7b1c5c"
MANIFEST_SHA256 = "b8582f8fcc6f7023bc46a7d675854c8ce8e44ad886095de9d66005866fdb63a3"
CARD_SHA256 = "979506a40a74d29bbd08d88047fa9952246b52548c571c022fbf3b3b63ba21f6"
BASE_URL = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/"
CARD_URL = f"https://huggingface.co/datasets/{DATASET}/blob/{REVISION}/README.md"
FILES = {
    SHARD: (37_785_027, SHARD_SHA256),
    "persona_codes.schema.json": (325_757, CODEBOOK_SHA256),
    "manifest.json": (2692, MANIFEST_SHA256),
    "README.md": (8758, CARD_SHA256),
}


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download_source(source_dir):
    """Fetch four pinned files, verifying sizes and SHA-256 before use.

    Total source download is 38,122,234 bytes. Existing matching files are
    reused; differing files are rejected rather than silently overwritten.
    """
    source_dir = Path(source_dir)
    source_dir.mkdir(parents=True, exist_ok=True)
    for remote_path, (expected_size, digest) in FILES.items():
        target = source_dir / Path(remote_path).name
        if target.exists():
            if target.stat().st_size != expected_size or file_sha256(target) != digest:
                raise ValueError("Existing source file differs from pinned release: " + str(target))
            continue
        temporary = target.with_suffix(target.suffix + ".partial")
        if temporary.exists():
            raise ValueError("Interrupted download exists; inspect/remove it before retrying: " + str(temporary))
        try:
            with urllib.request.urlopen(BASE_URL + remote_path, timeout=60) as response:
                with temporary.open("xb") as output:
                    size = 0
                    while block := response.read(1024 * 1024):
                        size += len(block)
                        if size > expected_size:
                            raise ValueError("Download exceeds pinned source size")
                        output.write(block)
            if temporary.stat().st_size != expected_size or file_sha256(temporary) != digest:
                raise ValueError("Source download failed its size/hash check: " + remote_path)
            temporary.rename(target)
        except Exception:
            temporary.unlink(missing_ok=True)
            raise
    return {"dataset": DATASET, "revision": REVISION,
            "source_dir": str(source_dir), "download_bytes": sum(v[0] for v in FILES.values()),
            "files": {name: {"bytes": size, "sha256": sha} for name, (size, sha) in FILES.items()}}


def validate_codebook(codebook, subset):
    columns = codebook.get("columns") if isinstance(codebook, dict) else None
    if not isinstance(columns, list) or len(columns) != 1290:
        raise ValueError("MatrAIx codebook must contain 1290 categorical columns")
    identifiers = [d.get("id") for d in columns]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("Duplicate codebook identifiers")
    indices = {identifier: i for i, identifier in enumerate(identifiers)}
    for definition in subset["dimensions"]:
        index = indices.get(definition["id"])
        if index is None or columns[index].get("values") != definition["values"]:
            raise ValueError("Selected feature differs from the pinned schema: " + definition["id"])
    return indices


def decode_selected(attributes, null_bitmap, overrides, codebook, subset=None):
    """Decode selected native values; missing bits and exact overrides win.

    Packed codes use the low nibble first. A set null-bitmap bit means missing.
    This decoder does not replace unknowns with source-schema defaults.
    """
    subset = load_feature_subset() if subset is None else subset
    indices = validate_codebook(codebook, subset)
    if not isinstance(attributes, (bytes, bytearray)) or len(attributes) != 645:
        raise ValueError("Packed MatrAIx attributes must contain 645 bytes")
    if null_bitmap is not None and (not isinstance(null_bitmap, (bytes, bytearray)) or len(null_bitmap) != 162):
        raise ValueError("MatrAIx null bitmap must contain 162 bytes or be null")
    exact = {}
    for entry in overrides or []:
        if (not isinstance(entry, dict) or type(entry.get("field_index")) is not int
                or not 0 <= entry["field_index"] < 1290 or not isinstance(entry.get("value"), str)):
            raise ValueError("Malformed attribute override")
        if entry["field_index"] in exact:
            raise ValueError("Duplicate attribute override")
        exact[entry["field_index"]] = entry["value"]
    result = {}
    for definition in subset["dimensions"]:
        identifier = definition["id"]
        index = indices[identifier]
        if index in exact:
            value = exact[index]
        elif null_bitmap is not None and (null_bitmap[index // 8] >> (index % 8)) & 1:
            value = None
        else:
            code = (attributes[index // 2] >> (4 if index % 2 else 0)) & 0x0F
            categories = codebook["columns"][index]["values"]
            if code >= len(categories):
                raise ValueError("Packed category code is out of range for " + identifier)
            value = categories[code]
        if value is not None and value not in definition["values"]:
            # Out-of-schema overrides are preserved in source but cannot enter
            # this frozen categorical study unnoticed.
            raise ValueError("Selected source override is outside the frozen domain: " + identifier)
        result[identifier] = value
    return result


def _summary(name, dims, subset):
    """Render only known selected facts, without inferring robot requirements."""
    labels = {d["id"]: d["label"] for d in subset["dimensions"]}
    groups = [list(dims)[:9], list(dims)[9:17], list(dims)[17:]]
    text = [f"{name} is a fictional persona from the released MatrAIx synthetic outputs."]
    for keys in groups:
        clauses = [labels[key] + ": " + str(dims[key]) for key in keys if dims[key] is not None]
        if clauses:
            text.append("; ".join(clauses) + ".")
    return "\n\n".join(text)


def user_from_row(row, shard_row, codebook, subset=None):
    """Project one explicitly synthetic official row into mapper-visible facts."""
    subset = load_feature_subset() if subset is None else subset
    if row.get("source") != "synthetic":
        raise ValueError("This research cohort accepts only explicitly synthetic source records")
    original_index = row.get("source_row_index")
    if type(original_index) is not int or original_index < 0 or type(shard_row) is not int or shard_row < 0:
        raise ValueError("Source and shard row indices must be nonnegative integers")
    dims = decode_selected(row.get("attributes"), row.get("null_bitmap"),
                           row.get("attribute_overrides"), codebook, subset)
    user_id = "synthetic:matraix-1m-" + str(original_index)
    row_url = f"{DATASET}@{REVISION}/{SHARD}#row={shard_row}"
    facts = [{"evidence_id": "p-" + key, "key": key, "value": value,
              "source_kind": "matraix_sampled", "source_ref": row_url + "; native dimension=" + key}
             for key, value in dims.items() if value is not None]
    evidence = validate_user_evidence({"schema_version": "1.0", "user_id": user_id,
        "synthetic": True, "history_mode": "support_set", "profile": facts, "memories": []})
    name = "MatrAIx user " + str(original_index)
    return {"user_id": user_id, "display_name": name, "dimensions": dims,
            "extensions": {"robot.dominant_hand": None},
            "unknown_dimensions": [key for key, value in dims.items() if value is None],
            "summary": _summary(name, dims, subset), "evidence": evidence,
            "source_record": {"dataset": DATASET, "revision": REVISION, "shard": SHARD,
                "shard_row_index": shard_row, "source": "synthetic",
                "source_row_index": original_index, "source_record_id": row.get("source_record_id"),
                "populated_attribute_count": row.get("populated_attribute_count"),
                "license_name": "matraix-research-only", "terms_url": CARD_URL}}


def cohort_statistics(users, subset=None):
    """Count observed categories without inferring task or population coverage."""
    subset = load_feature_subset() if subset is None else subset
    features = {}
    for definition in subset["dimensions"]:
        key = definition["id"]
        counts = Counter(user["dimensions"].get(key) for user in users)
        features[key] = {"known": len(users) - counts[None], "missing": counts[None],
            "observed_categories": sum(counts[value] > 0 for value in definition["values"]),
            "allowed_categories": len(definition["values"]),
            "category_counts": {value: counts[value] for value in definition["values"]}}
    return features


def build_cohort(source_dir, output_dir, count=1000, seed=42):
    """Read a bounded, seeded sample from the pinned 100k synthetic shard.

    pyarrow is an optional dependency loaded only here. Iterating small record
    batches avoids loading the release or the entire 100k shard into RAM.
    """
    if type(count) is not int or not 1 <= count <= 100000:
        raise ValueError("count must be an integer in 1..100000")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    source_dir, output_dir = Path(source_dir), Path(output_dir)
    hashes = {}
    for remote, (size, digest) in FILES.items():
        file = source_dir / Path(remote).name
        if not file.is_file() or file.stat().st_size != size or file_sha256(file) != digest:
            raise ValueError("Pinned source is missing or failed verification: " + str(file))
        hashes[remote] = digest
    try:
        import pyarrow
        import pyarrow.parquet as pq
    except ImportError as error:
        raise RuntimeError("Install optional pyarrow to read the source Parquet shard") from error
    codebook = json.loads((source_dir / "persona_codes.schema.json").read_text())
    subset = load_feature_subset()
    validate_codebook(codebook, subset)
    parquet = pq.ParquetFile(source_dir / Path(SHARD).name)
    if parquet.metadata.num_rows != 100000:
        raise ValueError("Unexpected row count in pinned synthetic shard")
    selected = set(random.Random(seed).sample(range(100000), count))
    users, seen, source_counts = [], set(), Counter()
    offset = 0
    columns = ["source", "source_row_index", "source_record_id", "attributes", "null_bitmap",
               "attribute_overrides", "populated_attribute_count"]
    for batch in parquet.iter_batches(batch_size=2048, columns=columns):
        for within, row in enumerate(batch.to_pylist()):
            if offset + within not in selected:
                continue
            user = user_from_row(row, offset + within, codebook, subset)
            if user["user_id"] in seen:
                raise ValueError("Duplicate source user identity")
            users.append(user)
            seen.add(user["user_id"])
            source_counts[row["source"]] += 1
        offset += batch.num_rows
    if len(users) != count:
        raise ValueError("Did not collect the requested number of source users")
    corpus = {"schema_version": "1.0", "synthetic": True,
        "generation": {"method": "seeded_subset_of_published_MatrAIx_synthetic_outputs",
            "count": count, "seed": seed, "dataset": DATASET, "revision": REVISION,
            "shard": SHARD, "shard_rows": 100000, "selected_shard_rows": sorted(selected),
            "source_sha256": hashes, "source_counts": dict(source_counts),
            "selected_native_dimensions": 20, "authored_hand_values": 0,
            "distribution": "research_subset_not_population_representative",
            "license_name": "matraix-research-only", "terms_url": CARD_URL,
            "task_preferences": "not_imported_or_inferred", "interaction_memories": "none",
            "pyarrow_version": pyarrow.__version__}, "users": users}
    vectors = {json.dumps(user["dimensions"], sort_keys=True) for user in users}
    audit = {"schema_version": "1.0", "dataset": DATASET, "revision": REVISION,
        "cohort_users": len(users), "unique_source_ids": len(seen),
        "unique_projected_20_feature_vectors": len(vectors), "source_counts": dict(source_counts),
        "missing_selected_values": sum(len(user["unknown_dimensions"]) for user in users),
        "feature_coverage": cohort_statistics(users, subset),
        "source_download_bytes": sum(value[0] for value in FILES.values()),
        "new_language_model_calls": 0, "new_simulator_runs": 0,
        "license_name": "matraix-research-only", "terms_url": CARD_URL,
        "redistribution": "local_research_artifact_only; do not commit official rows"}
    audit["cohort_sha256"] = hashlib.sha256(
        (json.dumps(corpus, ensure_ascii=False, indent=2) + "\n").encode()).hexdigest()
    output_dir.mkdir(parents=True, exist_ok=True)
    contents = {"cohort.json": corpus, "source_audit.json": audit}
    # Preflight all managed output files before writing any one of them.
    texts = {name: json.dumps(value, ensure_ascii=False, indent=2) + "\n" for name, value in contents.items()}
    for name, text in texts.items():
        dest = output_dir / name
        if dest.is_symlink() or (dest.exists() and json.loads(dest.read_text()) != contents[name]):
            raise ValueError("Output differs from existing research data; use a fresh directory: " + str(dest))
    for name, text in texts.items():
        dest = output_dir / name
        if not dest.exists():
            with dest.open("x", encoding="utf-8") as stream:
                stream.write(text)
    return audit


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    download = sub.add_parser("download", help="Fetch the pinned research source (38.1 MB)")
    download.add_argument("--source-dir", required=True)
    build = sub.add_parser("build", help="Project a seeded sample of genuine source outputs")
    build.add_argument("--source-dir", required=True)
    build.add_argument("--output-dir", required=True)
    build.add_argument("--count", type=int, default=1000)
    build.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    try:
        result = download_source(args.source_dir) if args.command == "download" else build_cohort(
            args.source_dir, args.output_dir, args.count, args.seed)
    except (OSError, ValueError, RuntimeError) as error:
        print(str(error), file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
