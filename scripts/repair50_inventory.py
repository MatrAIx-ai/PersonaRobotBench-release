"""Freeze the user-selected ID evidence without promoting readiness states."""
import argparse,hashlib,json,re
from pathlib import Path

IDS=list(range(454,501))+[605,606,607]
SOURCE='https://personarobotbench.zhanghaichao.xyz/proxy/8765/status700.html'

def inventory(html_path):
    raw=Path(html_path).read_bytes();html=raw.decode('utf-8')
    match=re.search(r'<script\s+id="records"\s+type="application/json">(.*?)</script>',html,re.S)
    if not match:raise ValueError('Expected embedded ID evidence records')
    records=json.loads(match.group(1));by_id={r['id']:r for r in records}
    assert len(records)==700 and len(by_id)==700
    rows=[]
    for n in IDS:
        r=by_id[n]
        rows.append(dict(id=n,evidence_link=f'{SOURCE}#clip-{n}',baseline=r,
            assignment='Same current task owner covers all applicable gates',
            completion_status='NOT_VERIFIED',new_task_success_claim=False,new_source_persona_success_claim=False))
    return dict(scope='454–500 and 605–607: all applicable readiness gaps and source-persona checks',
        source_url=SOURCE,html_sha256=hashlib.sha256(raw).hexdigest(),total=50,
        preservation='Original source motion/timestamps and identity retained; authored execution must be separate',samples=rows)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--html',type=Path,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    d=inventory(args.html);args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(ids=len(d['samples']),datasets=sorted(set(r['baseline']['dataset'] for r in d['samples'])),output=str(args.output))))
