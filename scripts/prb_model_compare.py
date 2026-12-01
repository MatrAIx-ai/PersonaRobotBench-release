#!/usr/bin/env python3
"""Run the deterministic persona-decision comparison across bench models.

    python3 scripts/prb_model_compare.py --tasks 1,2,9,11,18 --personas A,B \
        --models gpt-6.2-sol gpt-6.2-astra claude-opus-5-5 zai/glm-5.3 zai/glm-5.3-flash

CPU only: prompt construction, gateway calls and scoring. No Isaac Sim and no
robot execution, so every simulator-dependent item is "not run". Results land in
``runs/model_compare/<stamp>/``: ``results.jsonl`` (one row per call),
``summary.md`` (the table) and ``manifest.json`` (inputs, prompt hashes, models
attempted). ``--plan-only`` writes the prompt matrix without calling anything.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from persona_bridge.fleet import DEFAULT_MODELS, REGISTRY, FleetError, GatewayClient  # noqa: E402
from persona_bridge.fleet_compare import (  # noqa: E402
    DEFAULT_PERSONAS, DEFAULT_TASKS, EQUIVALENCE_VERSION, SCORING_VERSION,
    failure_record, load_cases, markdown_table, run_case, score_case,
)


def _tasks(value):
    try:
        return tuple(int(part) for part in value.split(",") if part.strip())
    except ValueError:
        raise argparse.ArgumentTypeError("--tasks takes comma-separated task numbers")


def _personas(value):
    parts = tuple(part.strip() for part in value.split(",") if part.strip())
    if not parts:
        raise argparse.ArgumentTypeError("--personas needs at least one case id")
    return parts


def _git_rev():
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _write(path, text):
    path.write_text(text, encoding="utf-8")


def _rescore(path):
    """Re-score recorded replies with the current matcher (no model calls).

    The reply bytes come from the file, so only the scoring contract changes;
    every verdict that moves is reported with the rule that moved it, in either
    direction. Rows without decisions (UNAVAILABLE, ERROR) are not scored and
    are counted separately.
    """
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    changed, scored = [], 0
    for row in rows:
        expected = row.get("expected")
        decisions = row.get("decisions")
        if not isinstance(expected, dict) or not expected:
            continue
        if row.get("outcome") not in ("PASS", "PARTIAL", "FAIL") or not isinstance(decisions, dict):
            continue
        scored += 1
        old = (row.get("outcome"), row.get("matched"))
        new = score_case(expected, decisions)
        moved = (new["outcome"], new["matched"]) != old
        if moved:
            changed.append((row, old, new))
        print(f"{str(row.get('model', '?')):<26} {str(row.get('case_id', '?')):<12} "
              f"{old[0]:<10} {old[1]}/{row.get('total')}"
              f" -> {new['outcome']:<10} {new['matched']}/{new['total']}"
              f"  {'CHANGED' if moved else ''}")
        if not moved:
            continue
        for field in sorted(new["rules"]):
            was = bool(row.get("fields", {}).get(field))
            now = bool(new["rules"][field])
            if was == now:
                continue
            print(f"    rule {field}: {was} -> {now}"
                  f"  ({new['rules'][field] or 'no rule'})"
                  f"  expected={expected.get(field)!r}"
                  f", answer={decisions.get(field)!r}")
    print(f"\n{len(rows)} recorded calls, {scored} re-scored, {len(changed)} verdicts changed, "
          f"{len(rows) - scored} without decisions, "
          f"scoring {SCORING_VERSION} (equivalence table v{EQUIVALENCE_VERSION})")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tasks", type=_tasks, default=DEFAULT_TASKS)
    parser.add_argument("--personas", type=_personas, default=DEFAULT_PERSONAS)
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    parser.add_argument("--out", help="Output directory (default runs/model_compare/<stamp>)")
    parser.add_argument("--plan-only", action="store_true",
                        help="Write the deterministic prompt matrix; make no model calls")
    parser.add_argument("--max-tokens", type=int, default=700)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--rescore", metavar="RESULTS_JSONL",
                        help="Re-score recorded calls with the current matcher; makes no model calls")
    args = parser.parse_args(argv)

    if args.rescore:
        return _rescore(Path(args.rescore))

    unknown = [name for name in args.models if name not in REGISTRY]
    if unknown:
        parser.error("unregistered models: " + ", ".join(unknown)
                     + "; registered: " + ", ".join(sorted(REGISTRY)))

    cases = load_cases(args.tasks, args.personas, repo_root=None)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = Path(args.out) if args.out else ROOT / "runs" / "model_compare" / stamp
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "stamp_utc": stamp,
        "git_rev": _git_rev(),
        "tasks": list(args.tasks),
        "personas": list(args.personas),
        "models": args.models,
        "registry": {name: {"candidates": list(REGISTRY[name].candidates),
                            "gateway_class": REGISTRY[name].gateway_class,
                            "kind": REGISTRY[name].kind} for name in args.models},
        "cases": [{"case_id": c["case_id"], "prompt_sha256": c["prompt_sha256"],
                   "expected": c["expected"]} for c in cases],
        "scoring_version": SCORING_VERSION,
        "equivalence_version": EQUIVALENCE_VERSION,
        "simulator": "not run - no simulator",
        "scope": "prompt/selection/scoring layers only; no robot execution",
    }

    if args.plan_only:
        _write(out_dir / "manifest.json", json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        _write(out_dir / "prompts.jsonl", "".join(
            json.dumps({"case_id": c["case_id"], "prompt_sha256": c["prompt_sha256"],
                        "messages": c["messages"]}, sort_keys=True, ensure_ascii=False) + "\n"
            for c in cases))
        print(f"plan-only: {len(cases)} cases -> {out_dir}")
        for case in cases:
            print(f"  {case['case_id']:<22} {case['prompt_sha256'][:16]}  keys="
                  + ",".join(sorted(case["expected"])))
        return 0

    client = GatewayClient(timeout_s=args.timeout, max_tokens=args.max_tokens)
    manifest["gateway_base_url"] = client.base_url
    records = []
    for model in args.models:
        for case in cases:
            try:
                record = run_case(client, case, model)
            except (FleetError, OSError) as exc:
                record = failure_record(case, model, exc)
            records.append(record)
            print(f"{model:<26} {case['case_id']:<22} {record['outcome']:<11} "
                  f"{record['matched']}/{record['total']} "
                  f"{'' if record['latency_s'] is None else str(record['latency_s']) + 's'}"
                  f"{'  ' + record['error'][:80] if record['error'] else ''}")

    _write(out_dir / "results.jsonl", "".join(
        json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n" for record in records))
    summary = ("# PersonaRobotBench model comparison\n\n"
               f"- run: {stamp} (UTC), git {manifest['git_rev']}\n"
               f"- scope: prompt/selection/scoring only; simulator not run\n"
               f"- scoring: {SCORING_VERSION} (equivalence table v{EQUIVALENCE_VERSION}); "
               f"literal token subset first, then a field-scoped documented alias\n\n"
               + markdown_table(records))
    _write(out_dir / "summary.md", summary)
    _write(out_dir / "manifest.json", json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"\nwrote {out_dir / 'summary.md'}")
    print(f"results sha256: {hashlib.sha256((out_dir / 'results.jsonl').read_bytes()).hexdigest()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
