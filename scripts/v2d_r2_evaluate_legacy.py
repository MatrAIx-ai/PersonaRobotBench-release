"""Frozen evaluation for contracts older than implementation_dependencies (GO).

Same as full_plan_evaluate_frozen.py otherwise; that file is hash-bound by later contracts.
No inference, scene changes or retries. Failed evaluation preserves the output.
"""
import argparse,json,hashlib,subprocess,sys,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--checker-name',required=True);a=p.parse_args();run=a.run.resolve();job=run/'job';protocol=json.loads((run/'protocol.json').read_text());contract=json.loads((job/'semantic_contract.json').read_text());out=run/'semantic_result'
 if Path(a.checker_name).name!=a.checker_name:raise ValueError('checker filename required')
 checker=job/'scripts'/a.checker_name
 assert sha(checker)==contract['checker_sha256'];assert sha(job/'semantic_contract.json')==protocol['semantic_contract_sha256']
 bindings={}
 for relative,digest in protocol['source_files'].items():bindings[str(job/relative)]=digest
 for relative,digest in {**contract['source_hashes'],**contract['calibration_bindings']}.items():bindings[str(ROOT/relative)]=digest
 for relative,digest in contract.get('implementation_dependencies',{}).items():bindings[str(job/relative)]=digest
 for path,digest in bindings.items():assert sha(path)==digest,path
 command=[sys.executable,str(checker),'--run',str(job/'evidence'),'--out',str(out)];environment=os.environ.copy();environment['PRB_RUNTIME_ROOT']=str(ROOT)
 result=subprocess.run(command,env=environment,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
 (run/'semantic_evaluation.log').write_text(result.stdout+result.stderr)
 stable=all(sha(path)==digest for path,digest in bindings.items());receipt=dict(status='PASS_ASSESSMENT_BINDINGS' if result.returncode==0 and stable else 'FAIL_ASSESSMENT_BINDINGS',returncode=result.returncode,support_hashes_stable=stable,bindings=bindings,command=command,model_reexecuted=False,contract_sha256=sha(job/'semantic_contract.json'),evaluator_wrapper_sha256=sha(__file__))
 if (out/'result.json').exists():receipt['result_sha256']=sha(out/'result.json')
 (run/'semantic_assessment_binding.json').write_text(json.dumps(receipt,indent=2));print(receipt['status'])
 if result.returncode or not stable:raise SystemExit(1)
if __name__=='__main__':main()
