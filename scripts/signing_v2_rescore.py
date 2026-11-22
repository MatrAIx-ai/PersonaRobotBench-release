"""Exploratory measured rescore; never retroactive prospective validation."""
import json,csv
from pathlib import Path
from signing_measured_v2 import evaluate
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'outputs/claims/signing_semantics_v2_20261019'
def main():
 records=json.loads((ROOT/'outputs/claims/B12_B13_semantic_20261019/progress.json').read_text())['records'];rows=[]
 for key,r in records.items():
  path=r.get('legacy_diagnostic_path');result={}
  if path:
   run=Path(path)/'job/evidence'
   if (run/'trace.json').exists():
    try:result=evaluate(run,BASE/'exploratory_v22'/key,r['language'],r['gloss'],BASE/'asset_calibration/palm_sign.json')
    except Exception as e:result={'error':repr(e)}
  rows.append(dict(id=int(key),batch=r['batch'],language=r['language'],gloss=r['gloss'],measured=bool(result),automatic_task_success='NOT_VALIDATED',source_persona_success='N/A',sufficient=False,component_contract=r['language']+':'+r['gloss'] if result.get('components') else '',diagnosis_path=str(BASE/'exploratory_v22'/key/'diagnosis.json') if result else '',error=result.get('error','')))
 with (BASE/'checkercoverage.csv').open('w') as f:
  writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
 (BASE/'exploratory_index.json').write_text(json.dumps(rows,indent=2))
 print(json.dumps(dict(records=len(rows),measured=sum(r['measured'] for r in rows),errors=[r for r in rows if r['error']])))
if __name__=='__main__':main()
