"""Index retained B03 model reports and build a local, zero-copy replay review.

This reads existing artifacts only. Report inventories are not execution counts,
success rates or fresh provenance audits. Generated HTML contains local file
links and belongs outside Git; the compact JSON contains relative keys only.
"""
import argparse
from collections import Counter
import hashlib
from html import escape
import json
import os
from pathlib import Path


def outcome(value):
    if isinstance(value, dict):
        value = value.get('outcome')
    if value is True:
        return 'PASS'
    if value is False:
        return 'FAIL'
    return value if isinstance(value, str) else 'NOT_REPORTED'


def collect_history(root, selected):
    root = Path(root).resolve()
    allowed = {r['clip_id'] for r in selected['samples']}
    selected_hashes = {r['artifacts']['report']['sha256'] for r in selected['samples']}
    unique, unreadable = {}, []
    for directory, dirs, files in os.walk(root, followlinks=False):
        dirs[:] = sorted(d for d in dirs if d not in {
            '.git', '__pycache__', 'spool', 'inference', 'scripts', 'site-packages'})
        for name in sorted(set(files) & {'result.json', 'verification.json'}):
            path = Path(directory) / name
            key = path.relative_to(root).as_posix()
            try:
                if not path.resolve().is_relative_to(root):
                    continue
                if path.stat().st_size > 2_000_000:
                    unreadable.append({'retained_key': key, 'reason': 'report_exceeds_2_MB'})
                    continue
                raw = path.read_bytes()
                data = json.loads(raw)
            except (OSError, UnicodeError, ValueError):
                unreadable.append({'retained_key': key, 'reason': 'unreadable_report'})
                continue
            if not isinstance(data, dict):
                continue
            params = data.get('parameters', {})
            if not isinstance(params, dict) or params.get('mode') != 'astra':
                continue  # Positive/negative scripted controls are not model trials.
            number = params.get('clip')
            if type(number) is not int or number not in allowed:
                continue
            digest = hashlib.sha256(raw).hexdigest()
            if digest in unique:
                unique[digest]['copies'].append(key)
                continue
            task = data.get('task_checker', data.get('task'))
            designed = data.get('persona_checker', data.get('persona',
                       data.get('persona_constraint_satisfied')))
            diagnostics = data.get('error', '')
            reason = None
            if diagnostics:
                text = str(diagnostics).lower()
                reason = ('inference_rate_limit' if '429' in text or 'rate limit' in text else
                          'decision_budget_exhausted' if 'decision budget' in text else
                          'inference_timeout' if 'timeout' in text or 'deadline' in text else
                          'recorded_execution_error')
            failed = [c.get('name') for c in task.get('checks', [])
                      if isinstance(c, dict) and c.get('passed') is False] if isinstance(task, dict) else []
            unique[digest] = dict(clip_id=number, persona=params.get('persona'),
                report_status=data.get('status'), task=outcome(task),
                designed_persona=outcome(designed), source_persona='N/A / NOT VALIDATED',
                reported_failure_category=reason, failed_task_checks=failed,
                selected_report=digest in selected_hashes, report_sha256=digest,
                retained_key=key, copies=[], provenance_reaudited=False)
    rows = sorted(unique.values(), key=lambda r: (r['clip_id'], r['retained_key']))
    return dict(schema='b03_retained_report_inventory_v1',
        scope='Collected model terminal reports only; not exhaustive server history. '
              'Byte-identical copies are deduplicated; changed-path copies may remain distinct. '
              'No chronological first/latest claim, pooled success rate or new inference audit.',
        distinct_report_hashes=len(rows), selected_reports_found=sum(r['selected_report'] for r in rows),
        reports=rows, unreadable_reports=unreadable)


def evidence_link(root, key):
    root = Path(root).resolve()
    path = (root / key).resolve()
    if not path.is_relative_to(root):
        raise ValueError('Evidence key escapes the supplied root')
    return path.as_uri() if path.is_file() else None


def render_review(selected, history, root):
    conditions = Counter(r['selected_persona'] for r in selected['samples'])
    condition_summary = (f'{len(selected["samples"])} selected episodes: '
                         f'{conditions["A"]} A / {conditions["B"]} B. '
                         'One selected condition per clip; not a matched A/B experiment.')
    failures = Counter(r['clip_id'] for r in history['reports']
                       if r['task'] != 'PASS' or r['designed_persona'] != 'PASS'
                       or r['reported_failure_category'])
    hand = set(selected['unresolved_source_hand_ids'])
    interaction = set(selected['unresolved_source_hand_object_interaction_ids'])
    rows = []
    for item in selected['samples']:
        number = item['clip_id']
        links = []
        for key, label in [('replay', 'Play replay'), ('report', 'Checker JSON'),
                           ('inference_audit', 'Inference audit'), ('source_input_audit', 'Source binding')]:
            url = evidence_link(root, item['artifacts'][key]['retained_key'])
            if url:
                cls = ' class="play"' if key == 'replay' else ''
                links.append(f'<a{cls} href="{escape(url, quote=True)}">{label}</a>')
            else:
                links.append(f'<span class="missing">{label}: missing locally</span>')
        gaps = ('Hand direction/rate' if number in hand else
                'Source hand/object reconstruction' if number in interaction else
                'Full source fidelity still pending')
        rows.append(f'<tr><td>{number}</td><td>{escape(item["action"])}</td>'
                    f'<td>{escape(item["selected_persona"])}</td><td>PASS* / PASS*</td>'
                    f'<td>{failures[number]}</td><td>{escape(gaps)}</td><td>{" · ".join(links)}</td></tr>')
    problems = []
    for item in history['reports']:
        if item['task'] == item['designed_persona'] == 'PASS' and not item['reported_failure_category']:
            continue
        url = evidence_link(root, item['retained_key'])
        label = escape(item['retained_key'])
        link = f'<a href="{escape(url, quote=True)}">{label}</a>' if url else label + ' (missing locally)'
        reason = item['reported_failure_category'] or ', '.join(item['failed_task_checks']) or 'See report'
        problems.append(f'<li><b>{item["clip_id"]} {escape(str(item["persona"]))}</b>: '
                        f'{escape(item["task"])} / {escape(item["designed_persona"])} — '
                        f'{escape(reason)}<br>{link}</li>')
    return '''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>B03 evidence review</title>
<style>body{font:15px system-ui;margin:2rem;color:#182234;background:#f5f7fa}h1{margin-bottom:.4rem}
section{background:white;padding:1rem;border-radius:8px;margin:1rem 0}table{border-collapse:collapse;width:100%}
td,th{text-align:left;padding:.7rem;border-bottom:1px solid #dce1e8}a{color:#1858a8}.missing{color:#a32828}
video{width:min(100%,960px);max-height:65vh;background:#111}li{margin-bottom:1rem}input{padding:.6rem;min-width:20rem}
</style><h1>B03 · retained evidence review</h1>
<p>Selected authored results, not full batch acceptance. Source persona: N/A / NOT VALIDATED. Human acceptance: PENDING.</p>
<p>''' + escape(condition_summary) + ''' PASS* applies to the declared fixture.
Saved-state video may compress time and cannot establish continuous contact quality or source fidelity.</p>
<section><video id="player" controls preload="none"></video><p id="caption">Select a replay below. Media is read in place; nothing is copied or uploaded.</p></section>
<section><input id="search" placeholder="Filter by clip ID or action" aria-label="Filter clips">
<table><thead><tr><th>Clip</th><th>Action</th><th>Selected persona</th><th>Task / designed persona</th>
<th>Retained non-pass reports</th><th>Open scope</th><th>Evidence</th></tr></thead><tbody>''' + ''.join(rows) + '''</tbody></table></section>
<section><h2>Retained failures and interruptions</h2><p>Report hashes are deduplicated, not independent execution counts.
Copies with changed paths may remain distinct. Scripted controls are excluded. No fresh provenance audit is implied.</p><ul>''' + ''.join(problems) + '''</ul></section>
<script>
document.querySelectorAll('a.play').forEach(a=>a.addEventListener('click',e=>{e.preventDefault();
 const v=document.getElementById('player');v.src=a.href;
 document.getElementById('caption').textContent='Clip '+a.closest('tr').cells[0].textContent+' · saved measured states';
 v.play().catch(()=>{document.getElementById('caption').textContent+=' · press the player control to start playback';});
 v.scrollIntoView({behavior:'smooth',block:'center'});}));
document.getElementById('search').addEventListener('input',e=>{const q=e.target.value.toLowerCase();
 document.querySelectorAll('tbody tr').forEach(r=>r.hidden=!r.textContent.toLowerCase().includes(q));});
</script></html>'''


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results', type=Path, required=True)
    p.add_argument('--evidence-root', type=Path, required=True)
    p.add_argument('--history-out', type=Path, required=True)
    p.add_argument('--html-out', type=Path, required=True)
    a = p.parse_args()
    if a.history_out.exists() or a.html_out.exists():
        p.error('Use fresh output paths; existing evidence is never overwritten')
    if not a.evidence_root.is_dir():
        p.error('Evidence root is not a directory')
    selected = json.loads(a.results.read_text(encoding='utf-8'))
    history = collect_history(a.evidence_root, selected)
    page = render_review(selected, history, a.evidence_root)
    for path, content in [(a.history_out, json.dumps(history, indent=2) + '\n'), (a.html_out, page)]:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('x', encoding='utf-8') as f:
            f.write(content)
    print(json.dumps({k: v for k, v in history.items() if k not in ['reports', 'unreadable_reports']}))


if __name__ == '__main__':
    main()
