"""One owner, disjoint CPU loader shards with per-ID original-source audits."""
from pathlib import Path
import argparse
import json
import os
import subprocess
import sys
import hashlib
import traceback
from robotic_grounding.retarget.data_logger import shard_matches,list_sequence_ids

root=Path('/home/myid/zl00705/RoboBench_interaction_20261010')
licensed=root/'data/private/arctic47_authorized_20261019';hmd=licensed/'v2d_hmd'
p=argparse.ArgumentParser();p.add_argument('--shard-id',type=int,required=True);p.add_argument('--num-shards',type=int,default=3)
p.add_argument('--output',type=Path,required=True);a=p.parse_args()
assert 0<=a.shard_id<a.num_shards;a.output=a.output.resolve();a.output.mkdir(parents=True,exist_ok=False)
plan=json.loads((licensed/'acquisition_plan.json').read_text())
selected=[r for r in plan['samples'] if shard_matches('dataset_'+r['sample_id'].replace('/','_'),a.shard_id,a.num_shards)]
cmd=[sys.executable,'-m','v2d.task_library_loader.lib.arctic_loader','--dataset_root',str(hmd/'arctic/dataset'),
     '--object_model_root',str(hmd/'arctic/object_assets/urdfs/arctic'),'--mesh_dir',str(hmd/'arctic/object_assets/meshes/arctic'),
     '--mano_model_dir',str(hmd/'mano'),'--output_dir',str(a.output/'loaded'),'--device','cpu',
     '--max_sequences','47','--num_shards',str(a.num_shards),'--shard_id',str(a.shard_id),'--save']
report={'pid':os.getpid(),'source_revision':'8c778f905cb35f76f8e6cd6e2ea486da4fb9e0ef','shard':a.shard_id,
        'expected_ids':[r['id'] for r in selected],'command':cmd,'status':'RUNNING','samples':[],
        'physical_success':'NOT_VALIDATED','astra_trials':0,'original_source_modified':False,
        'worker_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def save():
    temporary=a.output/'report.pending.json';temporary.write_text(json.dumps(report,indent=2))
    temporary.replace(a.output/'report.json')


save()
try:
    with (a.output/'loader.log').open('wb') as log:
        result=subprocess.run(cmd,cwd=root,stdout=log,stderr=subprocess.STDOUT)
    report['loader_returncode']=result.returncode;assert result.returncode==0,'Native loader failure; inspect loader.log'
    actual=set(list_sequence_ids(str(a.output/'loaded')))
    expected={'dataset_'+r['sample_id'].replace('/','_') for r in selected}
    assert actual==expected,{'missing':list(expected-actual),'unexpected':list(actual-expected)}
    for row in selected:
        audit=a.output/f"{row['id']}_source_audit.json"
        argv=[sys.executable,'/dev/shm/robobench_repair50_20261019/audit_repair50_native_loaded_cs01.py',
              '--loaded',str(a.output/'loaded'),'--number',str(row['id']),'--output',str(audit)]
        done=subprocess.run(argv,cwd=root,capture_output=True,text=True)
        if done.returncode:
            report['samples'].append({'id':row['id'],'status':'FAIL_SOURCE_AUDIT','error':done.stderr})
        else:
            item=json.loads(audit.read_text())
            report['samples'].append({'id':row['id'],'status':item['status'],'audit':str(audit),
                'frames':item['frames'],'evidence_link':row['evidence_link']})
        save()
    report['status']='PASS_ALL_SELECTED_ORIGINAL_SOURCE_AUDITS' if all(s['status']=='PASS_ORIGINAL_SOURCE_TO_NATIVE_LOADED' for s in report['samples']) else 'FAIL_SOURCE_AUDIT'
except Exception:report.update(status='FAIL',error=traceback.format_exc())
save();print(json.dumps({'status':report['status'],'ids':report['expected_ids'],'audited':len(report['samples'])}),flush=True)
