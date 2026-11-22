"""Record source handoff readiness without upgrading it to task/persona PASS.

Consumes the public batch summary only. Never publishes private support traces,
licensed motion arrays, demographic values or private scoring thresholds.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

from audit_v2d_task_interfaces import B07_IDS, RESULT_COLUMNS


def report(summary_path, interface_csv, destination, *, owner, batch, remote_root):
    summary_path, interface_csv, destination = map(Path, (summary_path, interface_csv, destination))
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    sources = summary["samples"]
    if summary.get("model_calls") != 0 or summary.get("simulator_calls") != 0:
        raise ValueError("Expected source-only handoff summary")
    numbers = [s["clip_id"] for s in sources]
    if len(numbers) != len(set(numbers)) or set(numbers) != set(B07_IDS):
        raise ValueError("B07 requires exactly its 50 unique assigned IDs")
    with interface_csv.open(encoding="utf-8", newline="") as f:
        interfaces = {int(row["clip_id"]): row for row in csv.DictReader(f)}
    if set(interfaces) != set(numbers):
        raise ValueError("Interface audit and handoff IDs differ")
    if destination.exists():
        raise FileExistsError("Preserve previous reports; use a fresh output directory")
    prepared = []
    for s in sources:
        number = s["clip_id"]
        row = interfaces[number].copy()
        if row["dataset"] != s["source_dataset"] or row["owner"] != owner:
            raise ValueError("Source/owner binding mismatch")
        if s["handoff_status"] != "CONTEXT_READY" or s["persona_status"] != "NOT_EVALUATED":
            raise ValueError("This report accepts context-ready, uncalibrated handoffs only")
        gap = ("Independent support exists; missing verified body-frame/contact extractor, "
               "pre-episode calibration, measured policy execution and violating-persona controls.")
        if not s["profile_fact_count"]:
            gap += " No verified explicit profile fields released in this handoff."
        handoff = f"{remote_root.rstrip('/')}/outputs/v2d_tasks/b07_source_handoff_20261106_02/clip_{number}"
        row.update(source_persona_success="NOT_EVALUATED", criteria_path=handoff+"/criteria.private.json",
                   evidence_path=f"clip_{number}.md",
                   remaining_issue=row["remaining_issue"]+"; "+gap)
        command = (f'python3 "$ROOT/.runtime/v2d-profile/scripts/build_v2d_handoff.py" '
                   f'--pilot-root "$ROOT" --staging-root "$ROOT" --clip-ids {number} '
                   f'--output-dir "$ATTEMPT_DIR/handoff"')
        text = (f"# Clip {number}: {s['semantic_action']}\n\n"
                f"Owner: {owner}. Batch: {batch}. Branch: `zongtan/v2d-b07`.\n\n"
                f"Source: `{s['source_dataset']}/{s['query_id']}`; subject `{s['source_subject_id']}`. "
                f"[ID evidence](https://personarobotbench.zhanghaichao.xyz/proxy/8765/status700.html#clip-{number}).\n\n"
                "| Item | Current state |\n|---|---|\n"
                f"| Task interface | {row['interface_status']} |\n"
                "| New full-G1 task execution | NOT_RUN |\n| Source Persona | NOT_EVALUATED |\n"
                "| Physical Quality | NOT_RUN for the new full-G1 task |\n| Astra Medium | NOT_RUN |\n"
                f"| Source profile fields | {s['profile_fact_count']} |\n"
                f"| Admitted independent support records | {s['support_count']} |\n"
                "| Calibrated behavioral criteria | 0 |\n\n"
                f"{gap}\n\n"
                "Historical accepted auxiliary physical cases remain in the cumulative acceptance ledger; "
                "this new implementation report does not revoke them.\n\n"
                "Support-set protocol excludes the query action. No past-to-future or personal-preference claim. "
                "Demographic facts do not define behavioral success. Original motion arrays and timestamps remain unchanged; "
                "new policy episodes must be separately identified.\n\n"
                f"Private host root: `{remote_root}`. Source handoff: `{handoff}`.\n"
                f"Public policy input SHA-256: `{s['policy_file_sha256']}`.\n\n"
                "Reproduce source handoff with a fresh attempt directory:\n\n```bash\n"+command+"\n```\n\n"
                "No task run command, replay or model receipt is claimed here: executable task bindings and "
                "engineering task controls are still missing. The separate complete-G1 actuation smoke test "
                "does not establish this clip's manipulation or physical-quality success.\n")
        prepared.append((number, row, text))
    destination.mkdir(parents=True)
    with (destination/"results.csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_COLUMNS)
        writer.writeheader(); writer.writerows(r for _, r, _ in prepared)
    for number, _, text in prepared:
        (destination/f"clip_{number}.md").write_text(text, encoding="utf-8")
    metadata = {"owner": owner, "batch": batch, "assigned_ids": sorted(numbers),
                "report_scope": "Fresh source handoffs and new full-G1 implementation only; not cumulative historical physical-case acceptance.",
                "source_handoffs_ready": len(prepared), "task_episodes": 0,
                "source_persona_validated": 0, "astra_calls": 0,
                "summary_sha256": hashlib.sha256(summary_path.read_bytes()).hexdigest(),
                "interface_csv_sha256": hashlib.sha256(interface_csv.read_bytes()).hexdigest(),
                "assignment_table_writeback": "PENDING_CANONICAL_TABLE_LOCATION"}
    (destination/"summary.json").write_text(json.dumps(metadata, indent=2)+"\n", encoding="utf-8")
    return metadata


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--summary", type=Path, required=True)
    p.add_argument("--interface-csv", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--owner", required=True)
    p.add_argument("--batch", required=True)
    p.add_argument("--remote-root", required=True)
    a = p.parse_args()
    print(json.dumps(report(a.summary, a.interface_csv, a.output, owner=a.owner,
                            batch=a.batch, remote_root=a.remote_root)))


if __name__ == "__main__":
    main()
