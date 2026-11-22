"""Audit accepted model receipts for a FAILED signing execution; never success evidence.

Failure handlers omit some successful-completion fields. This auditor explicitly
reports that boundary instead of fabricating a zero pose-write counter.
"""
import argparse
import hashlib
import json
from pathlib import Path

from audit_autonomous_astra import check_authorized_events, digest, read, require
from v2d_contact_astra_policy import validate_response
from astra_provider import audit_provider_evidence


def audit(folder):
    protocol = read(folder/'protocol.json'); execution = read(folder/'execution.json')
    job = folder/'job'; report_path = job/'evidence/verification.json'; events_path = job/'evidence/autonomous_events.json'
    report = read(report_path); events = read(events_path); decisions = report.get('astra_decisions', [])
    require(report['status'] == 'FAIL' and bool(decisions), 'Expected failed real model episode')
    require(report['clip'] == protocol['clip'], 'Wrong recorded clip')
    require(report['task_success'] == 'NOT_EVALUATED' and report['source_persona_success'] == 'N/A', 'Unmeasured success was promoted')
    require(report['source_motion_used'] is False, 'Reference fallback')
    require(execution['frozen_source_hashes_intact'], 'Frozen code changed')
    require(report['implementation_sha256'] == protocol['source_files']['scripts/components_signing_diagnostic.py'], 'Driver snapshot mismatch')
    requests = {read(p)['request_id']: p for p in (job/'spool').glob('*/requests/*.json')}
    invocations = {read(p)['request_id']: p for p in (job/'inference').glob('*/invocation.json')}
    require(len(requests) == len(invocations) == len(decisions), 'Missing/rejected model records')
    hashes = {str(p): digest(p) for p in [folder/'protocol.json', folder/'execution.json', report_path, events_path]}
    totals = dict(input_tokens=0, cached_input_tokens=0, output_tokens=0, reasoning_output_tokens=0)
    for decision in decisions:
        identity = decision['request_id']; request_path = requests[identity]
        response_path = request_path.parent.parent/'responses'/request_path.name
        receipt_path = response_path.with_suffix('.receipt.json')
        request, response, receipt = read(request_path), read(response_path), read(receipt_path)
        task = request['task']; sample = protocol['source_sample']
        require(task['clip_id'] == sample['number'] == report['clip'], 'Model clip differs')
        require(task['key'] == f"v2d_clip{report['clip']}_signing_diagnostic", 'Wrong adapter')
        require(task['source_user_id'] == sample['user_id'], 'Source identity differs')
        require(sample['action'] in task['instruction'], 'Source semantic label differs')
        require(task['source_persona_checker'] == 'N/A', 'Invented persona checker')
        validate_response(response, receipt, request, request_path.read_bytes(), response_path.read_bytes())
        invocation_path = invocations[identity]; base = invocation_path.parent
        require(read(invocation_path) == receipt, 'Invocation/receipt copies differ')
        require(digest(base/'request.json') == digest(request_path) == decision['request_sha256'], 'Request bytes differ')
        require(digest(base/'response.json') == digest(response_path) == decision['response_sha256'], 'Response bytes differ')
        require(digest(base/'prompt.txt') == receipt['prompt_sha256'], 'Prompt hash differs')
        require(decision['actions'] == [s['action'] for s in response['steps']], 'Stored actions differ from model')
        usage = receipt.get('usage', {})
        if receipt.get('backend', 'codex') == 'api':
            provider_files = audit_provider_evidence(base, receipt, request, request_path.read_bytes(), response_path.read_bytes())
            usage = dict(usage, cached_input_tokens=usage.get('input_tokens_details', {}).get('cached_tokens', 0),
                         reasoning_output_tokens=usage.get('output_tokens_details', {}).get('reasoning_tokens', 0))
        else:
            wire = [json.loads(line) for line in (base/'events.jsonl').read_text().splitlines() if line.strip()]
            require(any(e.get('type') == 'turn.completed' for e in wire), 'No completed model stream')
            require(not any(e.get('item', {}).get('type') in ['command_execution','tool_call','mcp_tool_call','web_search','file_change'] for e in wire), 'Unexpected policy tool use')
            messages = [e['item']['text'] for e in wire if e.get('type') == 'item.completed' and e.get('item', {}).get('type') == 'agent_message']
            require(any(json.loads(m) == response for m in messages), 'Response differs from actual model stream')
            provider_files = [base/'events.jsonl']
        for key in totals: totals[key] += usage.get(key, 0)
        for p in [request_path, response_path, receipt_path, invocation_path, base/'prompt.txt', *provider_files]: hashes[str(p)] = digest(p)
    # This adapter stores event ordinals through JSON-array order, not an index field.
    check_authorized_events(decisions, [dict(index=i, **event) for i, event in enumerate(events)])
    require(not any(e['action']['skill'] == 'done' for e in events[:-1]), 'Executed after done')
    return dict(status='VERIFIED_RECEIPTS_FOR_FAILED_EXECUTION', execution_status='FAIL', automatic_task_success='NOT_EVALUATED', pose_update_counter=report.get('pose_updates_after_reset', 'NOT_RECORDED_IN_FAILURE_REPORT'), model='gpt-6-astra', effort='medium',
                clip=report['clip'], model_calls=len(decisions), executed_actions=len(events), usage=totals,
                total_tokens=totals['input_tokens']+totals['output_tokens'],
                event_ordinal_source='JSON array order; raw event bytes are retained unchanged',
                task_success_not_implied=True, owner_acceptance_not_semantic_evidence=True,
                auditor_sha256=digest(Path(__file__)), evidence_sha256=hashes)


if __name__ == '__main__':
    p=argparse.ArgumentParser(); p.add_argument('--run', type=Path, required=True); p.add_argument('--out', type=Path, required=True)
    a=p.parse_args(); result=audit(a.run.resolve())
    with a.out.open('x') as f: json.dump(result, f, indent=2); f.write('\n')
    print(json.dumps({k:v for k,v in result.items() if k!='evidence_sha256'}))
