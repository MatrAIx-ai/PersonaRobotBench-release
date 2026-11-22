"""Run original-frame morphology mapping and independent audits, not task scoring."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,sys,traceback,time,importlib.metadata

r=Path('/home/myid/zl00705/RoboBench_interaction_20261010')
p=argparse.ArgumentParser();p.add_argument('--shard',type=int,required=True)
p.add_argument('--output',type=Path,required=True);a=p.parse_args()
loaded=r/f'outputs/repair50_20261019/native_load47_v1/shard_{a.shard}'
load_report=json.loads((loaded/'report.json').read_text())
assert load_report['status']=='PASS_ALL_SELECTED_ORIGINAL_SOURCE_AUDITS'
a.output.mkdir(parents=True,exist_ok=False)
plan=json.loads((r/'data/private/arctic47_authorized_20261019/acquisition_plan.json').read_text())
ids=load_report['expected_ids'];rows=[x for x in plan['samples'] if x['id'] in ids]
report={'pid':os.getpid(),'shard':a.shard,'status':'RUNNING','expected_ids':ids,'samples':[],
        'source_revision':load_report['source_revision'],'physical_success':'NOT_VALIDATED','astra_validation':'NOT_RUN',
        'mapping':'Explicit upstream MANO-to-Sharpa adapter; all original source frames retained',
        'worker_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'software':{k:importlib.metadata.version(k) for k in ['pin','pin-pink','daqp','qpsolvers','numpy']}}
def save():
    f=a.output/'report.pending.json';f.write_text(json.dumps(report,indent=2));f.replace(a.output/'report.json')
save()
for row in rows:
    n=row['id'];folder=a.output/str(n);folder.mkdir();entry={'id':n,'evidence_link':row['evidence_link'],'status':'RUNNING'}
    report['samples'].append(entry);save()
    try:
        cmd=[sys.executable,str(r/'work/v2d_runtime_8c778f9/robotic_grounding/scripts/retarget/arctic_to_sharpa.py'),
             '--input_dir',str(loaded/'loaded'),'--output_dir',str(folder/'processed'),
             '--sequence_id','dataset_'+row['sample_id'].replace('/','_'),'--max_sequences','1','--device','cpu','--save']
        entry['retarget_command']=cmd
        with (folder/'retarget.log').open('wb') as log:
            process=subprocess.Popen(cmd,cwd=r,stdout=log,stderr=subprocess.STDOUT)
            entry['retarget_pid']=process.pid;save();returncode=process.wait()
        entry['retarget_returncode']=returncode;assert returncode==0,'See retarget.log'
        audit=[sys.executable,str(r/'scripts/audit_repair50_native_processed_cs01.py'),'--number',str(n),
               '--loaded',str(loaded/'loaded'),'--processed',str(folder/'processed'),'--output',str(folder/'audit')]
        with (folder/'audit.log').open('wb') as log:
            result=subprocess.run(audit,cwd=r,stdout=log,stderr=subprocess.STDOUT)
        entry['audit_returncode']=result.returncode
        result=json.loads((folder/'audit/report.json').read_text())
        assert result['id']==n and result['status']=='PASS_SOURCE_PRESERVATION_AND_MORPHOLOGY_FK'
        entry.update(status=result['status'],audit=str(folder/'audit/report.json'))
    except Exception:entry.update(status='FAIL',error=traceback.format_exc())
    save()
report['status']='PASS_ALL_SOURCE_PRESERVATION_AND_MORPHOLOGY_FK' if all(x['status']=='PASS_SOURCE_PRESERVATION_AND_MORPHOLOGY_FK' for x in report['samples']) else 'PARTIAL_FAILED_AUDITS'
save();print(json.dumps({'shard':a.shard,'status':report['status'],'samples':len(report['samples'])}),flush=True)
