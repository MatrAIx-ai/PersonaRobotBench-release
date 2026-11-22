"""Add authenticated partial-run action counts without altering pinned collectors."""
import argparse
import json
from pathlib import Path
import arctic_persona20_collect_v2 as previous
import arctic_persona_pilot as common


def apply_partial_action_counts(row,diagnosis):
    if 'accepted_model_decisions' not in diagnosis or 'accepted_actions' not in diagnosis:return
    records=[r for r in diagnosis['inputs'] if r['path'].endswith('/arctic/episode/autonomous_events.json')]
    common.require(len(records)==1,'Partial accepted count requires exact original action file')
    actions=json.loads(common.verify(records[0]).read_text())
    decisions={x['request_id']for x in actions}
    common.require(len(actions)==diagnosis['accepted_actions'] and
        len(decisions)==diagnosis['accepted_model_decisions'] and
        row['model_calls']==diagnosis['actual_model_invocations'],
        'Partial-run action/invocation counts differ')
    row['accepted_model_decisions']=len(decisions)
    row['accepted_actions']=len(actions)
    row['accepted_action_evidence']=records[0]
    row['accepted_count_semantics']='Distinct request IDs represented in original attempted/executed action records; no terminal score inferred.'


def collect(contracts,results):
    report=previous.collect(contracts,results);report['schema']='arctic.persona20.sample_results/3'
    for row in report['rows']:
        if row.get('error_diagnosis'):
            diagnosis=json.loads(common.verify(row['error_diagnosis']).read_text())
            apply_partial_action_counts(row,diagnosis)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--contracts',type=Path,default=previous.ROOT/'reports/v2d_persona20_20261114/arctic/source_contracts01')
    p.add_argument('--results',type=Path,default=previous.ROOT/'results/v2d_persona20/arctic')
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();common.require(not a.out.exists(),'Fresh status version required')
    value=collect(a.contracts.resolve(),a.results.resolve());common.write(a.out.resolve(),value)
    print(json.dumps({k:v for k,v in value.items()if k!='rows'}))
