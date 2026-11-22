#!/usr/bin/env python3
"""Build a portable V2D collaborator handoff from a pinned committed Git tree.

The offline source snapshot deliberately excludes raw datasets, binary assets,
model weights, outputs and the simulator. bootstrap_repo.sh restores a real
checkout; external runtime/source requirements remain in ASSET_REQUIREMENTS.md.
No model, simulator, network request, or working-tree mutation occurs here.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import gzip
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import zipfile

SOURCE_REPO = "https://github.com/HHD000EXE/PersonaRobotBench"
HANDOFF_PREFIX = "handoff/v2d/"
REPORT_PREFIX = "reports/v2d_handoff_20261111/"
RELEASE_PREFIX = "reports/v2d_release_20261112/"
COMPLETENESS_PREFIX = "reports/v2d_data_completeness_20261112/"
RETENTION_PREFIX = "reports/v2d_criterion_retention_20261112/"
TASK_PRECISION_PREFIX = "reports/v2d_task_precision16_20261114/"
TASK_PRECISION_VERSION = "v2d_task_precision16_v1"
TASK_PRECISION_POLICY = "configs/evaluation/" + TASK_PRECISION_VERSION + ".json"
TASK_POLICY_FACTORS = {TASK_PRECISION_VERSION: 1 / 16, 'v2d_task_precision32_v1': 1 / 32,
                       'v2d_task_precision32_v2': 1 / 32,
                       'v2d_task_precision512_v1': 1 / 512}
DISTANCE_HALF_PREFIX = 'reports/v2d_distance_half_20261114/'
WLASL_QUANTILE_PREFIX = 'reports/v2d_wlasl_quantile_20261114/'
TASK_PRECISION_REQUIRED = {
    TASK_PRECISION_POLICY,
    "scripts/v2d_task_precision.py",
    "scripts/rescore_v2d_task.py",
}
OFFICIAL_MANIFEST = "manifests/v2d_release/official_v2d_20261114.json"
DISTANCE_HALF_MANIFEST = 'manifests/v2d_release/official_v2d_distancehalf_20261114.json'
WLASL_QUANTILE_MANIFEST = 'manifests/v2d_release/official_v2d_wlaslq_20261114.json'
OFFICIAL_MANIFEST_VERSIONS = {
    OFFICIAL_MANIFEST: 'v2d_official_170_20261114',
    DISTANCE_HALF_MANIFEST: 'v2d_official_170_distancehalf_20261114',
    WLASL_QUANTILE_MANIFEST: 'v2d_official_170_wlaslq_20261114',
}
PERSONA_DISTANCE_POLICY = 'configs/evaluation/v2d_persona_distance_half_v1.json'
WLASL_QUANTILE_POLICY = 'configs/evaluation/v2d_wlasl_source_quantile_v1.json'
WLASL_QUANTILE_REQUIRED = {
    WLASL_QUANTILE_POLICY, DISTANCE_HALF_MANIFEST,
    'scripts/v2d_wlasl_persona_policy.py',
}
DISTANCE_HALF_REQUIRED = {
    PERSONA_DISTANCE_POLICY, 'scripts/v2d_persona_distance_half.py',
    'scripts/build_v2d_distance_half_release.py', 'scripts/v2d_official_provider.py',
    'scripts/arctic_official_api_run.py',
}
OFFICIAL_CONFIG = "configs/persona_run/v2d_official.json"
OFFICIAL_REQUIRED = {
    OFFICIAL_MANIFEST, OFFICIAL_CONFIG, "scripts/v2d_official.py",
    "scripts/build_v2d_official_release.py", "scripts/v2d_official_persona_score.py",
    "scripts/persona_pilot_future_score.py", "scripts/calibrate_v2d_persona_release.py",
    "scripts/arctic_official_run.py", "scripts/arctic_official_run_v2.py",
    "scripts/arctic_persona20_laptop_complete.py",
    "scripts/arctic_persona20_laptop_retention.py",
    "scripts/arctic_persona20_laptop_storage.py",
    "scripts/arctic_persona20_laptop_episode_audit_v2.py",
}
OFFICIAL_METADATA_LIMIT = 32 * 1024 * 1024
ACTIVE_SELECTION = "manifests/v2d_release/active_evaluation_ids.json"
ACTIVE_REQUIRED = {
    ACTIVE_SELECTION, "manifests/v2d_release/criterion_retention.json",
    "configs/datasets/v2d_human_review_filter.json",
    RETENTION_PREFIX + "summary.json", "scripts/v2d_action_archive.py",
    "scripts/v2d_rescore_archive.py",
    "scripts/persona_run/batch.py", "scripts/persona_run/rescore.sh",
    "scripts/persona_run/common.sh", "persona_bridge/v2d_backend.py",
}
ARCHIVE_PREFIX = "results/v2d/"
MAX_ARCHIVE_STORED_BYTES = 20 * 1024 * 1024
MAX_ARCHIVE_DECODED_BYTES = 128 * 1024 * 1024
TEXT_SUFFIXES = {".py", ".sh", ".json", ".csv", ".yaml", ".yml", ".md", ".txt", ".toml", ".ini", ".cfg", ".sha256"}
GZIP_TEXT_SUFFIXES = {".json", ".jsonl", ".csv", ".log", ".usda"}
KEY_DIRS = {"persona_bridge", "scripts", "tests", "configs", "docs", "manifests", "motion_player",
            "persona_robot_bench", "success_check", "supply_rack", "v2d_b02", "reports"}
EXCLUDED_PARTS = {"data", "outputs", "experiments", "media", "meshes", "weights", "checkpoints",
                  "model_weights", "node_modules", ".git", ".venv", "__pycache__", "website",
                  "site-packages", "backgrounds", "videos"}
PRIVATE_PARTS = {"auth.json", "credentials.json", ".codex", ".ssh", ".aws", "id_rsa", "id_ed25519"}
MAX_FILE_BYTES = 2 * 1024 * 1024
TOKEN = re.compile(rb"\b(?:sk-(?:proj-)?[A-Za-z0-9_-]{24,}|gh[pousr]_[A-Za-z0-9_]{24,}|hf_[A-Za-z0-9]{24,})\b")
ENV_SECRET = re.compile(rb"(?m)^\s*(?:export\s+)?(?:OPENAI_API_KEY|ANTHROPIC_API_KEY|GOOGLE_API_KEY|DEEPSEEK_API_KEY|GITHUB_TOKEN|GH_TOKEN|HF_TOKEN|HUGGINGFACE_TOKEN)\s*=\s*['\"]?([^\s'\"#]+)")
JSON_SECRET = re.compile(rb'(?i)"(?:api[_-]?key|access_token|refresh_token|client_secret|password)"\s*:\s*"([^"\s]{16,})"')
PLACEHOLDERS = {b"YOUR_API_KEY", b"YOUR_KEY", b"REPLACE_ME", b"REDACTED", b"EXAMPLE", b"PLACEHOLDER", b"...",
                b"PRIVATE-VALUE-NOT-FOR-OUTPUT"}  # Main's explicit redaction-test sentinel.
REQUIRED_HANDOFF = {"START_HERE.md", "README_zh.md", "run.py", "bootstrap_repo.sh", "VALIDATION.json",
                    "API_INTERFACES.md", "REPORT_TEMPLATE.md",
                    "configs/astra_cli.example.json", "configs/astra_api.example.json"}


@dataclass(frozen=True)
class Entry:
    path: str
    mode: str
    kind: str
    oid: str
    size: int | None


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], stderr=subprocess.PIPE)


def pinned_commit(repo, ref):
    commit = git(repo, "rev-parse", "--verify", ref + "^{commit}").decode().strip()
    if not re.fullmatch(r"[a-f0-9]{40}", commit):
        raise ValueError("Expected a full SHA-1 commit identity")
    return commit


def tree_entries(repo, commit):
    raw = git(repo, "ls-tree", "-r", "-l", "-z", commit)
    entries = []
    for record in raw.split(b"\0"):
        if not record:
            continue
        meta, filename = record.split(b"\t", 1)
        mode, kind, oid, size = meta.decode().split()
        path = filename.decode("utf-8")
        p = PurePosixPath(path)
        if p.is_absolute() or ".." in p.parts or "\\" in path:
            raise ValueError("Unsafe path in committed Git tree")
        entries.append(Entry(path, mode, kind, oid, None if size == "-" else int(size)))
    return entries


def omission_reason(entry):
    p = PurePosixPath(entry.path)
    parts = p.parts
    if parts and parts[0]=='results':
        # gather() admits verified manifest members explicitly. The broad source
        # .py/.sh allowance must never sweep undeclared generated archive files.
        return "not_declared_by_action_archive_manifest"
    if entry.kind != "blob":
        return "external_gitlink_or_non_blob"
    if entry.mode == "120000":
        return "symlink_not_followed"
    if any(part in PRIVATE_PARTS or part.startswith(".env") or part.endswith(".local.json") for part in parts):
        return "private_or_local_configuration"
    if any(part in EXCLUDED_PARTS or part.startswith(".venv-") for part in parts):
        return "dataset_runtime_or_generated_artifact"
    size_limit = OFFICIAL_METADATA_LIMIT if entry.path in {*OFFICIAL_MANIFEST_VERSIONS, OFFICIAL_CONFIG} else MAX_FILE_BYTES
    if entry.size is None or entry.size >= size_limit:
        if size_limit == OFFICIAL_METADATA_LIMIT:
            return "official_metadata_at_least_32MiB"
        return "at_least_2MiB"
    compressed_report = (entry.path.startswith("reports/") and p.suffix.lower() == ".gz"
                         and p.with_suffix("").suffix.lower() in GZIP_TEXT_SUFFIXES)
    if p.suffix.lower() not in TEXT_SUFFIXES and not compressed_report:
        return "non_allowlisted_or_binary_format"
    relevant = (len(parts) == 1 or parts[0] in KEY_DIRS or entry.path.startswith(HANDOFF_PREFIX)
                or entry.path.startswith("shared_desk/config/") or p.suffix.lower() in {".py", ".sh"})
    if not relevant:
        return "outside_source_snapshot_scope"
    return None


def secret_present(data):
    if TOKEN.search(data):
        return True
    for pattern in (ENV_SECRET, JSON_SECRET):
        for found in pattern.finditer(data):
            value = found.group(1)
            if (value.upper() in PLACEHOLDERS or value.startswith((b"$", b"<"))
                    or b"example" in value.lower() or b"placeholder" in value.lower()):
                continue
            return True
    return False


def decoded_text_evidence(path, data):
    """Bounded single-stream snapshot decode; archive/tar/binary gzip excluded."""
    p = PurePosixPath(path)
    if p.suffix.lower() != ".gz":
        return data
    if p.with_suffix("").suffix.lower() not in GZIP_TEXT_SUFFIXES:
        raise ValueError("Non-allowlisted compressed evidence: " + path)
    try:
        with gzip.GzipFile(fileobj=io.BytesIO(data)) as stream:
            checked = stream.read(MAX_ARCHIVE_DECODED_BYTES + 1)
    except (OSError, EOFError) as exc:
        raise ValueError("Invalid compressed evidence: " + path) from exc
    if len(checked) > MAX_ARCHIVE_DECODED_BYTES:
        raise ValueError("Decoded action archive exceeds handoff limit: " + path)
    return checked


class BlobReader:
    """One git cat-file process for every selected blob (no process per file)."""
    def __init__(self, repo):
        self.process = subprocess.Popen(["git", "-C", str(repo), "cat-file", "--batch"],
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    def read(self, entry):
        self.process.stdin.write(entry.oid.encode() + b"\n")
        self.process.stdin.flush()
        header = self.process.stdout.readline().split()
        if len(header) != 3 or header[1] != b"blob" or header[0].decode() != entry.oid:
            raise ValueError("Cannot read a committed source blob: " + entry.path)
        size = int(header[2])
        data = self.process.stdout.read(size)
        ending = self.process.stdout.read(1)
        if len(data) != size or ending != b"\n" or size != entry.size:
            raise ValueError("Committed source blob length mismatch: " + entry.path)
        return data

    def close(self):
        if self.process.stdin:
            self.process.stdin.close()
        if self.process.stdout:
            self.process.stdout.close()
        if self.process.stderr:
            self.process.stderr.close()
        self.process.wait(timeout=10)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def json_bytes(value):
    return (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()


def omission_csv(entries):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=["path", "git_blob_sha", "mode", "bytes", "reason"], lineterminator="\n")
    writer.writeheader()
    for entry, reason in entries:
        writer.writerow(dict(path=entry.path, git_blob_sha=entry.oid, mode=entry.mode,
                             bytes=entry.size, reason=reason))
    return stream.getvalue().encode()


def selected_official_manifest(config):
    path = config.get('manifest', OFFICIAL_MANIFEST)
    if path not in OFFICIAL_MANIFEST_VERSIONS:
        raise ValueError('Unsupported official manifest path in dispatch config')
    return path


def selected_task_policy(files):
    config = json.loads(files.get('repo/' + OFFICIAL_CONFIG, b'{}'))
    manifest_path = selected_official_manifest(config)
    release = json.loads(files.get('repo/' + manifest_path, b'{}'))
    version = release.get('task_policy', TASK_PRECISION_VERSION)
    if version not in TASK_POLICY_FACTORS:
        raise ValueError('Unknown task policy version in official release')
    return version, 'configs/evaluation/' + version + '.json'


def task_evaluation_metadata(files):
    """Bind the callable policy to committed bytes, without running its scorer."""
    version, policy_path = selected_task_policy(files)
    required = (TASK_PRECISION_REQUIRED - {TASK_PRECISION_POLICY}) | {policy_path}
    missing = sorted(path for path in required if "repo/" + path not in files)
    if missing:
        raise ValueError("Commit is missing required task precision files: " + ", ".join(missing))
    policy_raw = files["repo/" + policy_path]
    policy = json.loads(policy_raw)
    if (policy.get("version") != version
            or policy.get("default_scope") != "full_v2d"
            or policy.get("distance_multiplier") != TASK_POLICY_FACTORS[version]
            or policy.get("native_termination_version") != "original"):
        raise ValueError("Task precision policy version, scope, multiplier or termination differs")

    dependencies = {}
    for path_key, hash_key in (("helper_path", "helper_sha256"),
                               ("calibration_manifest", "calibration_manifest_sha256")):
        path, expected = policy.get(path_key), policy.get(hash_key)
        if (not isinstance(path, str) or PurePosixPath(path).is_absolute()
                or ".." in PurePosixPath(path).parts or "\\" in path
                or not isinstance(expected, str) or not re.fullmatch(r"[a-f0-9]{64}", expected)):
            raise ValueError("Invalid task precision dependency: " + path_key)
        data = files.get("repo/" + path)
        if data is None or sha(data) != expected:
            raise ValueError("Task precision dependency missing or hash mismatch: " + path)
        dependencies["repo/" + path] = expected
    if version != TASK_PRECISION_VERSION:
        old = files.get('repo/' + TASK_PRECISION_POLICY)
        if (old is None or policy.get('previous_version') != TASK_PRECISION_VERSION
                or policy.get('previous_policy_sha256') != sha(old)
                or policy.get('relative_to_previous_distance_multiplier') != policy['distance_multiplier'] / (1 / 16)):
            raise ValueError('Half-distance task policy does not bind the previous policy')
        dependencies['repo/' + TASK_PRECISION_POLICY] = sha(old)
        for binding in policy.get('extra_helpers', []):
            path = binding.get('path', '')
            if (not isinstance(path, str) or PurePosixPath(path).is_absolute()
                    or '..' in PurePosixPath(path).parts or '\\' in path
                    or binding.get('distance_multiplier') != policy['relative_to_previous_distance_multiplier']
                    or not binding.get('adapters')):
                raise ValueError('Invalid additional upper-distance task adapter binding')
            data = files.get('repo/' + path)
            if data is None or sha(data) != binding.get('sha256'):
                raise ValueError('Extra task distance helper missing or hash mismatch: ' + path)
            dependencies['repo/' + path] = sha(data)
    if version == 'v2d_task_precision512_v1':
        selection = policy.get('selection_manifest')
        selected = files.get('repo/' + str(selection))
        if (selected is None or sha(selected) != policy.get('selection_manifest_sha256')
                or policy.get('parameter_search') is not True):
            raise ValueError('Post-hoc task search is not bound or disclosed')
        curve = json.loads(selected)
        if (curve.get('selected_factor') != policy['relative_to_previous_distance_multiplier']
                or curve.get('parameter_search') is not True or curve.get('held_out_performance') is not False):
            raise ValueError('Selected task factor disagrees with its measured search')
        dependencies['repo/' + selection] = sha(selected)
    report_directory = ('distance_half/task_selected01/' if version == 'v2d_task_precision512_v1' else
                        'distance_half/task_half_final01/' if version == 'v2d_task_precision32_v2' else
                        'distance_half/task01/' if version == 'v2d_task_precision32_v1' else 'task_precision16/')
    return {
        "version": version,
        "default_scope": "full_v2d",
        "distance_multiplier": policy["distance_multiplier"],
        "additional_upper_distance_adapters": policy.get('extra_helpers', []),
        "factor_scope": "The main multiplier applies to the original four adapters. Newly reviewed, previously unchanged contracts use the separately bound relative-to-previous helper factors.",
        "policy_path": "repo/" + policy_path,
        "policy_sha256": sha(policy_raw),
        "implementation_sha256": {"repo/" + path: sha(files["repo/" + path])
                                  for path in sorted(required - {policy_path})},
        "pinned_dependencies_sha256": dependencies,
        "report_directory": report_directory,
        "report_files_sha256": {path: sha(data) for path, data in sorted(files.items())
                                if path.startswith(report_directory)},
        "native_termination_version": "original",
        "scope": "Versioned saved-measurement task scoring. Four declared adapters use the bound fixed "
                 "maximum-distance tolerances; non-applicable tasks retain original criteria in full_v2d. "
                 "Required evidence failures stay unknown. Persona and physical scores are separate. "
                 "The policy was selected retrospectively on development episodes; packaging does not "
                 "validate scene acceptance, requalify controls or guarantee a success rate.",
    }


def official_evaluation_metadata(files, repo):
    """Require the source-bound official entrypoint and frozen score releases."""
    config = json.loads(files.get('repo/' + OFFICIAL_CONFIG, b'{}'))
    manifest_path = selected_official_manifest(config)
    is_wlasl = manifest_path == WLASL_QUANTILE_MANIFEST
    is_half = manifest_path in (DISTANCE_HALF_MANIFEST, WLASL_QUANTILE_MANIFEST)
    required = (OFFICIAL_REQUIRED - {OFFICIAL_MANIFEST}) | {manifest_path}
    if is_half:
        required |= DISTANCE_HALF_REQUIRED
    if is_wlasl:
        required |= WLASL_QUANTILE_REQUIRED
    missing = sorted(p for p in required if "repo/" + p not in files)
    if missing:
        raise ValueError("Commit is missing required official release files: " + ", ".join(missing))
    raw = files["repo/" + manifest_path]
    release = json.loads(raw)
    task_version, task_path = selected_task_policy(files)
    ids = release.get("clip_ids", [])
    expected_counts = {"gait3d": 50, "autsl": 44, "ntu120": 36, "wlasl": 10,
                       "actionsense": 10, "arctic": 10, "epic_kitchens": 10}
    if (release.get("schema") != "v2d.official_release/1"
            or release.get('version') != OFFICIAL_MANIFEST_VERSIONS[manifest_path]
            or release.get("status") != "RELEASED_DEVELOPMENT_COHORT"
            or release.get("sample_count") != 170 or len(ids) != 170
            or len(set(ids)) != 170 or any(type(n) is not int or not 1 <= n <= 700 for n in ids)
            or [r.get("clip_id") for r in release.get("rows", [])] != ids
            or release.get("dataset_counts") != expected_counts):
        raise ValueError("Official release is not the closed exact 170-source cohort")
    actual_counts = {name: sum(r.get("dataset") == name for r in release["rows"]) for name in expected_counts}
    if actual_counts != expected_counts:
        raise ValueError("Official per-row dataset counts differ")
    if (config.get("schema") != "v2d.official_dispatch/1" or config.get("version") != release.get("version")
            or config.get("manifest") != manifest_path or config.get("manifest_sha256") != sha(raw)
            or config.get("default_backend") != "codex" or config.get("default_model") != "gpt-6-astra"
            or config.get("reasoning_effort") != "medium"
            or release.get("task_policy") != task_version
            or release.get("task_policy_sha256") != sha(files["repo/" + task_path])):
        raise ValueError("Official dispatch/task binding differs from committed bytes")
    score_releases = {}
    refs = [release["persona_calibration"]]
    refs.extend(r["persona_calibration"]["release"] for r in release["rows"] if r.get("persona_calibration"))
    if is_half:
        persona_ref = release.get('persona_distance_policy')
        if not isinstance(persona_ref, dict) or persona_ref.get('path') != PERSONA_DISTANCE_POLICY:
            raise ValueError('Official half-distance persona policy is missing')
        if task_version not in ('v2d_task_precision32_v1', 'v2d_task_precision32_v2', 'v2d_task_precision512_v1'):
            raise ValueError('Official half-distance task version differs')
        refs.append(persona_ref)
        for row in release['rows']:
            evaluation = row.get('evaluation_policy', {})
            task_ref = evaluation.get('task_policy')
            if (evaluation.get('task_version') != task_version
                    or task_ref != dict(path=task_path, sha256=release['task_policy_sha256'])
                    or evaluation.get('persona_distance_policy') != persona_ref):
                raise ValueError('Official per-row distance policy differs')
            metric = row.get('metrics', {})
            if (metric.get('clip_id') != row['clip_id'] or metric.get('dataset') != row['dataset']
                    or metric.get('task_version') != task_version
                    or any(type(metric.get(key)) is not bool for key in
                           ('task_success', 'persona_constraints_pass', 'joint_success'))
                    or metric['joint_success'] != (metric['task_success'] and metric['persona_constraints_pass'])):
                raise ValueError('Official per-row metric identity, version or joint result differs')
            refs.append(task_ref)
    for ref in refs:
        path = Path(ref["path"])
        if path.is_absolute():
            try:
                path = path.relative_to(Path(repo).resolve())
            except ValueError:
                raise ValueError("Official scoring release must be in the committed repository") from None
        if ".." in path.parts or "\\" in str(path):
            raise ValueError("Unsafe official score-release path")
        name = "repo/" + path.as_posix()
        if name not in files or sha(files[name]) != ref["sha256"]:
            raise ValueError("Official score release missing or hash mismatch: " + name)
        score_releases[name] = ref["sha256"]
    calibration = json.loads(files[next(iter(score_releases))])
    if calibration.get("status") != "CALIBRATED_DEVELOPMENT_ONLY":
        raise ValueError("Persona calibration is not closed")
    persona_policy = None
    if is_half:
        persona_policy = json.loads(files['repo/' + PERSONA_DISTANCE_POLICY])
        previous = files.get('repo/' + OFFICIAL_MANIFEST)
        if (persona_policy.get('version') != 'v2d_persona_distance_half_v1'
                or persona_policy.get('factor') != .5
                or persona_policy.get('previous_manifest') != OFFICIAL_MANIFEST
                or previous is None or persona_policy.get('previous_manifest_sha256') != sha(previous)
                or persona_policy.get('parameter_search') is not False
                or persona_policy.get('per_sample_tuning') is not False):
            raise ValueError('Half-distance persona policy or previous release binding differs')
        score_releases['repo/' + OFFICIAL_MANIFEST] = sha(previous)
    result = dict(version=release["version"], sample_count=170, dataset_counts=expected_counts,
        manifest_path="repo/" + manifest_path, manifest_sha256=sha(raw),
        config_path="repo/" + OFFICIAL_CONFIG, config_sha256=sha(files["repo/" + OFFICIAL_CONFIG]),
        implementation_sha256={"repo/"+p:sha(files["repo/"+p]) for p in sorted(required - {manifest_path, OFFICIAL_CONFIG, PERSONA_DISTANCE_POLICY})},
        score_releases_sha256=score_releases, reference_backend="codex", reference_model="gpt-6-astra",
        reasoning_effort="medium", original_catalog_count=700, legacy_selection_retained=True,
        held_out_claim=False, packaging_is_not_new_execution=True)
    if persona_policy:
        result.update(persona_policy_version=persona_policy['version'], persona_distance_factor=.5,
                      metrics={key: dict(passed=sum(row['metrics'][key] for row in release['rows']), evaluated=170)
                               for key in ('task_success', 'persona_constraints_pass', 'joint_success')})
    if is_wlasl:
        result.update(wlasl_quantile_metadata(files, release))
        result['score_releases_sha256'].update(result['wlasl_persona_policy']['dependencies_sha256'])
    return result


def wlasl_quantile_metadata(files, release):
    """Bind the WLASL-only post-hoc override and its unchanged predecessor."""
    dependencies = {}

    def checked(ref, expected_path=None):
        if not isinstance(ref, dict):
            raise ValueError('Missing WLASL policy evidence reference')
        path, expected = ref.get('path'), ref.get('sha256')
        if (not isinstance(path, str) or PurePosixPath(path).is_absolute()
                or '..' in PurePosixPath(path).parts or '\\' in path
                or not isinstance(expected, str) or not re.fullmatch(r'[a-f0-9]{64}', expected)
                or (expected_path is not None and path != expected_path)):
            raise ValueError('Invalid WLASL policy evidence reference')
        data = files.get('repo/' + path)
        if data is None or sha(data) != expected:
            raise ValueError('WLASL policy evidence missing or hash mismatch: ' + path)
        dependencies['repo/' + path] = expected
        return json.loads(data)

    policy_ref = release.get('wlasl_persona_policy')
    policy = checked(policy_ref, WLASL_QUANTILE_POLICY)
    if (policy.get('version') != 'v2d_wlasl_source_quantile_v1'
            or policy.get('scope') != 'wlasl'
            or policy.get('source_quantiles') != [.125, .875]
            or policy.get('interpolation') != 'linear_n_minus_1'
            or policy.get('parameter_search') is not True
            or policy.get('per_sample_tuning') is not False
            or policy.get('held_out_validation') is not False
            or policy.get('selected_on_saved_cohort') is not True
            or policy.get('target_development_rate_percent') != 30
            or policy.get('minimum_evidence_count') != 2):
        raise ValueError('WLASL quantile policy or post-hoc disclosure differs')
    checked(policy.get('base_policy'), PERSONA_DISTANCE_POLICY)
    if policy.get('base_policy') != release.get('persona_distance_policy'):
        raise ValueError('WLASL quantile policy base differs from retained persona policy')
    checked(policy.get('sensitivity_report'), WLASL_QUANTILE_PREFIX + 'sensitivity01/results.json')
    checked(release.get('wlasl_revision_evidence'), WLASL_QUANTILE_PREFIX + 'release01/results.json')
    predecessor = checked(release.get('previous_release'), DISTANCE_HALF_MANIFEST)
    revision = release.get('evaluation_revision', {})
    if (revision.get('wlasl_persona_policy') != policy_ref
            or revision.get('parameter_search') is not True
            or revision.get('success_rate_guaranteed') is not False):
        raise ValueError('WLASL release revision does not disclose its policy search')
    if (predecessor.get('version') != OFFICIAL_MANIFEST_VERSIONS[DISTANCE_HALF_MANIFEST]
            or any(release.get(key) != predecessor.get(key) for key in
                   ('clip_ids', 'sample_count', 'dataset_counts', 'task_policy',
                    'task_policy_sha256', 'persona_distance_policy', 'persona_calibration'))):
        raise ValueError('WLASL revision changed predecessor membership or retained policies')
    old_rows = predecessor.get('rows', [])
    if len(old_rows) != len(release['rows']):
        raise ValueError('WLASL revision changed predecessor rows')
    changed_fields = {'metrics', 'evaluation_policy', 'previous_release_metrics', 'wlasl_revision_evidence'}
    changed_metrics = {'persona_constraints_pass', 'persona_constraints_pass_previous',
                       'persona_policy_version', 'joint_success', 'joint_success_official',
                       'joint_success_previous', 'wlasl_revision_evidence', 'wlasl_persona_policy'}
    for row, previous in zip(release['rows'], old_rows):
        evaluation = row.get('evaluation_policy', {})
        if row.get('dataset') != 'wlasl':
            if row != previous or 'wlasl_persona_policy' in evaluation:
                raise ValueError('WLASL revision changed a non-WLASL row')
            continue
        if (evaluation.get('wlasl_persona_policy') != policy_ref
                or row['metrics'].get('persona_policy_version') != policy['version']):
            raise ValueError('WLASL per-row quantile policy differs')
        if any(row.get(key) != previous.get(key) for key in (row.keys() | previous.keys()) - changed_fields):
            raise ValueError('WLASL revision changed source or execution provenance')
        old_metrics = previous.get('metrics', {})
        if any(row['metrics'].get(key) != old_metrics.get(key)
               for key in (row['metrics'].keys() | old_metrics.keys()) - changed_metrics):
            raise ValueError('WLASL revision changed retained task or physical metrics')
    return dict(
        persona_policy_versions_by_dataset={dataset: policy['version'] if dataset == 'wlasl'
                                           else 'v2d_persona_distance_half_v1'
                                           for dataset in release['dataset_counts']},
        persona_distance_factor_scope='Base half-distance policy for non-WLASL datasets; WLASL uses its separately bound source-quantile override.',
        parameter_search=True, held_out_claim=False, success_rate_guaranteed=False,
        wlasl_persona_policy=dict(
            version=policy['version'], policy_path='repo/' + WLASL_QUANTILE_POLICY,
            policy_sha256=policy_ref['sha256'], source_quantiles=policy['source_quantiles'],
            target_development_rate_percent=30, selected_on_saved_cohort=True,
            parameter_search=True, per_sample_tuning=False, held_out_validation=False,
            dependencies_sha256=dependencies, report_directory='wlasl_persona/',
            report_files_sha256={path: sha(data) for path, data in sorted(files.items())
                                 if path.startswith('wlasl_persona/')}))


def archive_allowlist(entries, blobs, reference_run_hashes=None, excluded_prefixes=None):
    """Package declared reference episodes; unrelated history stays in Git."""
    by_path = {entry.path: entry for entry in entries}
    allowed = {}

    def read(path):
        entry = by_path.get(path)
        if entry is None or entry.kind != "blob" or entry.mode == "120000":
            raise ValueError("Committed action archive is incomplete: " + path)
        if entry.size is None or entry.size > MAX_ARCHIVE_STORED_BYTES:
            raise ValueError("Action archive file exceeds compact handoff size: " + path)
        return blobs.read(entry)

    for path in sorted(by_path):
        p = PurePosixPath(path)
        if not path.startswith(ARCHIVE_PREFIX) or p.name != "manifest.json":
            continue
        if (len(p.parts) != 9 or not re.fullmatch(r"clip[0-9]{4}", p.parts[-4])
                or not re.fullmatch(r"attempt[0-9]{4}", p.parts[-2])):
            continue
        parent = str(p.parent) + "/"
        manifest_data = read(path)
        checksum = read(parent + "manifest.sha256")
        if not checksum.split() or sha(manifest_data).encode() != checksum.split()[0]:
            raise ValueError("Action archive manifest checksum mismatch: " + path)
        manifest = json.loads(manifest_data)
        if reference_run_hashes is not None:
            run_hashes={r.get('source_sha256') for r in manifest['files']
                        if r.get('source_relative')=='run.json'}
            if not run_hashes.intersection(reference_run_hashes):
                if excluded_prefixes is not None:
                    excluded_prefixes[parent]='not_reference_episode_of_official_cohort'
                continue
        declared = {"manifest.json": sha(manifest_data), "manifest.sha256": sha(checksum),
                    "actions.jsonl": manifest["actions_index"]["sha256"]}
        for record in manifest["files"]:
            relative = PurePosixPath(record["archive_relative"])
            if (relative.is_absolute() or ".." in relative.parts or "\\" in str(relative)
                    or not str(relative).startswith("files/")):
                raise ValueError("Unsafe action archive member: " + path)
            if str(relative) in declared:
                raise ValueError("Duplicate action archive member: " + path)
            declared[str(relative)] = record["stored_sha256"]
        for relative, expected in declared.items():
            full = parent + relative
            raw = read(full)
            if sha(raw) != expected:
                raise ValueError("Action archive evidence checksum mismatch: " + full)
            if relative not in {"manifest.json", "manifest.sha256", "actions.jsonl"}:
                suffix = PurePosixPath(relative).suffix
                if suffix not in TEXT_SUFFIXES | {".jsonl", ".log", ".usda", ".gz"}:
                    raise ValueError("Action archive contains nonportable evidence: " + full)
            allowed[full] = expected
    return allowed


def write_zip(path, files, modes=None):
    with zipfile.ZipFile(path, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name, data in sorted(files.items()):
            info = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = ((modes or {}).get(name, 0o100644) & 0xFFFF) << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)


def gather(repo, commit):
    entries = tree_entries(repo, commit)
    blobs = BlobReader(repo)
    files, modes, source_map = {}, {}, {}
    try:
        config_entry = next((e for e in entries if e.path == OFFICIAL_CONFIG), None)
        config = json.loads(blobs.read(config_entry)) if config_entry else {}
        manifest_path = selected_official_manifest(config)
        release_entry=next((e for e in entries if e.path==manifest_path),None)
        reference_hashes=set()
        if release_entry is not None:
            release=json.loads(blobs.read(release_entry))
            reference_hashes={r['reference']['source_run']['sha256'] for r in release.get('rows',[])
                              if (r.get('reference') or {}).get('source_run')}
        excluded_archives={}
        archive_files = archive_allowlist(entries, blobs, reference_hashes or None, excluded_archives)
        selected, omitted = [], []
        for entry in entries:
            archive_prefix='/'.join(entry.path.split('/')[:8])+'/'
            reason = (None if entry.path in archive_files else
                      excluded_archives.get(archive_prefix) or omission_reason(entry))
            (omitted if reason else selected).append((entry, reason) if reason else entry)
        for entry in selected:
            data = blobs.read(entry)
            checked = data
            if entry.path.endswith(".gz"):
                checked = decoded_text_evidence(entry.path, data)
            try:
                checked.decode("utf-8")
            except UnicodeDecodeError:
                if entry.path in archive_files or entry.path.endswith(".gz"):
                    raise ValueError("Non-text action evidence cannot be packaged: " + entry.path) from None
                omitted.append((entry, "non_utf8_or_binary_contents"))
                continue
            if b"\0" in checked:
                if entry.path in archive_files or entry.path.endswith(".gz"):
                    raise ValueError("Binary action evidence cannot be packaged: " + entry.path)
                omitted.append((entry, "binary_nul_contents"))
                continue
            if data.startswith(b"version https://git-lfs.github.com/spec/v1\n"):
                omitted.append((entry, "git_lfs_pointer_requires_materialization"))
                continue
            if secret_present(checked):
                raise ValueError("Possible credential in committed source; contents not logged: " + entry.path)
            destinations = ["repo/" + entry.path]
            if entry.path.startswith(HANDOFF_PREFIX):
                destinations.append(entry.path[len(HANDOFF_PREFIX):])
            if entry.path.startswith(REPORT_PREFIX):
                destinations.append("reports/" + entry.path[len(REPORT_PREFIX):])
            if entry.path.startswith(RELEASE_PREFIX):
                destinations.append("release/" + entry.path[len(RELEASE_PREFIX):])
            if entry.path.startswith(COMPLETENESS_PREFIX):
                destinations.append("data_audit/" + entry.path[len(COMPLETENESS_PREFIX):])
            if entry.path.startswith(RETENTION_PREFIX):
                destinations.append("selection/" + entry.path[len(RETENTION_PREFIX):])
            if entry.path.startswith(TASK_PRECISION_PREFIX):
                destinations.append("task_precision16/" + entry.path[len(TASK_PRECISION_PREFIX):])
            if entry.path.startswith(DISTANCE_HALF_PREFIX):
                destinations.append('distance_half/' + entry.path[len(DISTANCE_HALF_PREFIX):])
            if entry.path.startswith(WLASL_QUANTILE_PREFIX):
                destinations.append('wlasl_persona/' + entry.path[len(WLASL_QUANTILE_PREFIX):])
            for destination in destinations:
                if destination in files:
                    raise ValueError("Duplicate generated handoff destination: " + destination)
                files[destination] = data
                modes[destination] = int(entry.mode, 8)
                source_map[destination] = dict(path=entry.path, git_blob_sha=entry.oid)
    finally:
        blobs.close()
    missing = sorted(REQUIRED_HANDOFF - files.keys())
    if missing:
        raise ValueError("Commit is missing required handoff documents: " + ", ".join(missing))
    if "reports/reconciliation.json" not in files:
        raise ValueError("Commit is missing the reconciled 700-sample status")
    for path in ("repo/motion_player/index.json", "repo/persona_bridge/run.py", "repo/scripts/persona_run/batch.sh",
                 "repo/scripts/persona_run/doctor.sh", "repo/scripts/persona_run/summarize.sh"):
        if path not in files:
            raise ValueError("Commit is missing required offline snapshot file: " + path)
    rows = json.loads(files["repo/motion_player/index.json"])["samples"]
    ids = [r["number"] for r in rows]
    if len(ids) != 700 or set(ids) != set(range(1, 701)) or any(type(n) is not int for n in ids):
        raise ValueError("Committed source catalog must contain 700 unique IDs 1–700")
    files["CURRENT_STATUS.json"] = files.get("data_audit/audit.json",
        files.get("release/release.json", files["reports/reconciliation.json"]))
    if "repo/" + ACTIVE_SELECTION in files:
        missing_active = sorted(path for path in ACTIVE_REQUIRED if "repo/" + path not in files)
        if missing_active:
            raise ValueError("Current active-selection export is incomplete: " + ", ".join(missing_active))
        selection = json.loads(files["repo/" + ACTIVE_SELECTION])
        active_ids = selection.get("clip_ids", [])
        if (any(type(n) is not int or n not in set(ids) for n in active_ids)
                or len(active_ids) != len(set(active_ids))
                or selection.get("sample_count") != len(active_ids)):
            raise ValueError("Active selection must have unique catalog IDs and a matching sample_count")
        summary = json.loads(files["selection/summary.json"])
        if summary.get("retained_count") != len(active_ids):
            raise ValueError("Active selection and criterion retention summary disagree")
        files["ACTIVE_SELECTION.json"] = files["repo/" + ACTIVE_SELECTION]
        # This inventory describes selection, not runtime certification. Historic
        # physical-package audits remain available under data_audit/ and release/.
        files["CURRENT_STATUS.json"] = files["selection/summary.json"]
    files["OMITTED_TRACKED_FILES.csv"] = omission_csv(sorted(omitted, key=lambda pair: pair[0].path))
    return files, modes, source_map, omitted


def build(repo, ref, output_dir, date="20261111"):
    repo, output = Path(repo).expanduser().resolve(), Path(output_dir).expanduser().resolve()
    if not re.fullmatch(r"[0-9]{8}", date):
        raise ValueError("Date must use YYYYMMDD")
    datetime.strptime(date, "%Y%m%d")
    if output.exists():
        raise ValueError("Output directory already exists; use a fresh directory")
    commit = pinned_commit(repo, ref)
    files, modes, source_map, omitted = gather(repo, commit)
    task_evaluation = task_evaluation_metadata(files)
    official_evaluation = official_evaluation_metadata(files, repo)
    files["OFFICIAL_SELECTION.json"] = files[official_evaluation['manifest_path']]
    files["CURRENT_STATUS.json"] = json_bytes(dict(version=official_evaluation["version"],
        sample_count=official_evaluation["sample_count"], dataset_counts=official_evaluation["dataset_counts"],
        status="CLOSED_DEVELOPMENT_COHORT", source_catalog_count=700,
        scope="Packaging is not runtime certification; model success and scene readiness are separate"))
    manifest = dict(schema_version="v2d_collaborator_handoff.v1", source_commit=commit, source_repo=SOURCE_REPO,
        source_timestamp_utc=datetime.fromtimestamp(int(git(repo, "show", "-s", "--format=%ct", commit)), timezone.utc).isoformat(),
        files_sha256={name: sha(data) for name, data in sorted(files.items())}, source_files=source_map,
        source_catalog_count=700, omitted_tracked_files=len(omitted), new_model_calls=0, new_simulator_runs=0,
        task_evaluation=task_evaluation,
        official_evaluation=official_evaluation,
        compressed_evidence_policy=dict(
            report_stored_limit_bytes=MAX_FILE_BYTES, decoded_limit_bytes=MAX_ARCHIVE_DECODED_BYTES,
            gzip_inner_suffix_allowlist=sorted(GZIP_TEXT_SUFFIXES),
            decoded_utf8_nul_and_credential_checks=True, original_compressed_bytes_retained=True,
            oversized_or_nonallowlisted_evidence="Omitted with inventory; recover exact bytes from pinned Git checkout"),
        packaging_scope="Committed UTF-8 source/configuration/documentation/status snapshot and explicitly "
            "manifest-indexed compact results/v2d reference-episode action archives (including lossless gzip traces). "
            "Other historical episodes are excluded explicitly in the omission inventory; repository history is unchanged. "
            "No raw datasets, binary scene assets, simulator, checkpoints or authentication files. "
            "Use bootstrap_repo.sh or an existing Git checkout for execution; see ASSET_REQUIREMENTS.md. "
            "VALIDATION.json records scoped tests and control evidence; packaging itself executes no API or physics trial.")
    if "ACTIVE_SELECTION.json" in files:
        manifest["active_selection"] = {
            "path": ACTIVE_SELECTION,
            "sha256": sha(files["ACTIVE_SELECTION.json"]),
            "sample_count": json.loads(files["ACTIVE_SELECTION.json"])["sample_count"],
            "scope": "Selected evaluation candidates; not a claim that every package is runtime-ready.",
        }
    files["HANDOFF_MANIFEST.json"] = json_bytes(manifest)
    inner_name = f"PersonaRobotBench_V2D_Handoff_{date}.zip"
    outer_name = f"PersonaRobotBench_V2D_Handoff_{date}_outer.zip"
    output.mkdir(parents=True, exist_ok=False)
    try:
        folder = output / "handoff_v2d"
        folder.mkdir()
        inner = folder / inner_name
        write_zip(inner, {"v2d_handoff/" + name: data for name, data in files.items()},
                  {"v2d_handoff/" + name: mode for name, mode in modes.items()})
        (folder / "START_HERE_V2D.md").write_bytes(files["START_HERE.md"])
        (folder / "README_V2D_zh.md").write_bytes(files["README_zh.md"])
        inner_digest = sha(inner.read_bytes())
        (folder / "SHA256SUMS.txt").write_text(f"{inner_digest}  {inner_name}\n")
        outer = output / outer_name
        outer_files = {"handoff_v2d/" + path.name: path.read_bytes() for path in folder.iterdir()}
        write_zip(outer, outer_files)
        outer_digest = sha(outer.read_bytes())
        (output / "SHA256SUMS.txt").write_text(f"{outer_digest}  {outer_name}\n{inner_digest}  handoff_v2d/{inner_name}\n")
        result = dict(source_commit=commit, source_repo=SOURCE_REPO, output_dir=str(output),
                      inner_archive=str(inner), inner_sha256=inner_digest, inner_bytes=inner.stat().st_size,
                      outer_archive=str(outer), outer_sha256=outer_digest, outer_bytes=outer.stat().st_size,
                      packaged_files=len(files), omitted_tracked_files=len(omitted),
                      task_evaluation_version=task_evaluation["version"],
                      task_evaluation_policy_sha256=task_evaluation["policy_sha256"],
                      official_version=official_evaluation["version"],
                      official_manifest_sha256=official_evaluation["manifest_sha256"],
                      new_model_calls=0, new_simulator_runs=0)
        if official_evaluation.get('persona_policy_version'):
            result['persona_policy_version'] = official_evaluation['persona_policy_version']
            result['persona_distance_factor'] = official_evaluation['persona_distance_factor']
        if official_evaluation.get('wlasl_persona_policy'):
            result.update(
                wlasl_persona_policy_version=official_evaluation['wlasl_persona_policy']['version'],
                wlasl_persona_policy_sha256=official_evaluation['wlasl_persona_policy']['policy_sha256'],
                persona_policy_versions_by_dataset=official_evaluation['persona_policy_versions_by_dataset'],
                persona_distance_factor_scope=official_evaluation['persona_distance_factor_scope'],
                parameter_search=True, held_out_claim=False, success_rate_guaranteed=False)
        (output / "BUILD_REPORT.json").write_bytes(json_bytes(result))
        return result
    except Exception:
        # Only this builder's fresh directory is removed after a failed build.
        shutil.rmtree(output)
        raise


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--ref", default="HEAD", help="Committed revision; uncommitted files are never packaged")
    p.add_argument("--output-dir", type=Path, required=True, help="Must not already exist")
    p.add_argument("--date", default="20261111")
    args = p.parse_args(argv)
    try:
        result = build(args.repo, args.ref, args.output_dir, args.date)
    except subprocess.CalledProcessError:
        p.exit(2, "handoff: Git could not resolve/read the requested committed source (raw Git errors withheld)\n")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        p.exit(2, "handoff: " + str(exc) + "\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
