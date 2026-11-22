"""Use existing independent source and object-FK audits on fresh loader output."""
from pathlib import Path
import sys
import argparse
import json
import hashlib

root=Path('/home/myid/zl00705/RoboBench_interaction_20261010')
sys.path.insert(0,str(root/'scripts'))
from arctic_pilot10 import inspect_source,verify_loaded_source,verify_objects
from robotic_grounding.retarget.data_logger import ManoSharpaData

p=argparse.ArgumentParser();p.add_argument('--loaded',type=Path,required=True);p.add_argument('--number',type=int,required=True)
p.add_argument('--output',type=Path,required=True);a=p.parse_args()
licensed=root/'data/private/arctic47_authorized_20261019'
plan=json.loads((licensed/'acquisition_plan.json').read_text());row=next(r for r in plan['samples'] if r['id']==a.number)
source=inspect_source(licensed/'v2d_hmd',row['sample_id'])
loaded=ManoSharpaData.from_parquet(str(a.loaded),filters=[('sequence_id','==',source['native_sequence_id'])])
assert loaded.sequence_id==source['native_sequence_id'] and loaded.fps==30.
assert len(loaded.mano_right_trans)==source['frames']
raw=verify_loaded_source(loaded,source);objects=verify_objects(loaded,Path(source['object_urdf']))
report={'id':a.number,'sample_id':row['sample_id'],'user_id':row['user_id'],'evidence_link':row['evidence_link'],
        'status':'PASS_ORIGINAL_SOURCE_TO_NATIVE_LOADED','frames':source['frames'],'source_parameters':raw,
        'source_object_urdf_fk':objects,'source_archives_modified':False,
        'robot_retargeting':'NOT_EVALUATED','isaac_replay':'NOT_EVALUATED','task_success':'NOT_VALIDATED',
        'loaded_files':[{'path':str(p.resolve()),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in a.loaded.rglob('*.parquet')
                        if '/sequence_id='+source['native_sequence_id']+'/' in p.as_posix()]}
assert report['loaded_files']
a.output.parent.mkdir(parents=True,exist_ok=True)
with a.output.open('x') as f:json.dump(report,f,indent=2)
print(json.dumps({'id':a.number,'status':report['status'],'frames':source['frames'],'object_fk':objects['status']}))
