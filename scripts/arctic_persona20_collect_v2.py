"""Versioned ARCTIC status view separating invoked from accepted model calls.

Original run reports and the pinned v1 observer remain untouched. A malformed
provider response still consumed an invocation and stays ERROR/valid0.
"""
import argparse
import json
from pathlib import Path

import arctic_persona20_collect as original
import arctic_persona_pilot as common

ROOT=Path(__file__).resolve().parents[1]


def invocation_count(native):
    records=[];seen=set()
    for path in sorted((native/'job/inference').glob('*/invocation.json')):
        value=json.loads(path.read_text());request=value['request_id']
        common.require(request not in seen,'Duplicate model request invocation')
        common.require(value['backend']=='codex' and value['model']=='gpt-6-astra' and
            value['reasoning_effort']=='medium','Unexpected model invocation identity')
        seen.add(request);records.append(common.artifact(path))
    return len(records),records


def collect(contracts,results):
    report=original.collect(contracts,results)
    report['schema']='arctic.persona20.sample_results/2'
    for row in report['rows']:
        matches=list(results.glob(f'*/001_clip{row["clip_id"]}_*/run.json'))
        common.require(len(matches)<=1,'Multiple original attempts require explicit aggregation')
        if not matches:continue
        native=matches[0].parent/'arctic'
        count,refs=invocation_count(native)
        if refs:
            row['accepted_model_decisions']=row['model_calls']
            row['model_calls']=count
            row['model_invocation_evidence']=refs
        diagnosis=matches[0].parent.parent/'independent_error_diagnosis01.json'
        if diagnosis.exists():
            value=json.loads(diagnosis.read_text())
            common.require(value['source']==row['clip_id'] and row['execution_status']=='ERROR' and
                row['valid_executions']==0 and count==value['actual_model_invocations'],
                'Error diagnosis differs from original run')
            for ref in value['inputs']:common.verify(ref)
            row['reason']=value['cause']
            row['error_diagnosis']=common.artifact(diagnosis)
    report['model_calls_semantics']='Saved original provider invocation records, including rejected responses; accepted decisions retained separately.'
    report['actual_model_invocations']=sum(r['model_calls'] for r in report['rows'])
    report['original_reports_modified']=False
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--contracts',type=Path,default=ROOT/'reports/v2d_persona20_20261114/arctic/source_contracts01')
    p.add_argument('--results',type=Path,default=ROOT/'results/v2d_persona20/arctic')
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();value=collect(a.contracts.resolve(),a.results.resolve())
    common.require(not a.out.exists(),'Fresh versioned status output required')
    common.write(a.out,value)
    print(json.dumps({k:v for k,v in value.items() if k!='rows'}))
