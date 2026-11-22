"""Audit an explicit morphology adapter without labeling it physical success."""
from pathlib import Path
import argparse,json,sys,subprocess,traceback,hashlib

root=Path('/home/myid/zl00705/RoboBench_interaction_20261010')
sys.path.insert(0,str(root/'scripts'))
from arctic_pilot10 import inspect_source,verify_source_preservation,verify_loaded_source,verify_objects
from direct3d_validate_urdf_fk import validate
from robotic_grounding.retarget.data_logger import ManoSharpaData

p=argparse.ArgumentParser();p.add_argument('--number',type=int,required=True)
p.add_argument('--loaded',type=Path,required=True);p.add_argument('--processed',type=Path,required=True)
p.add_argument('--output',type=Path,required=True);a=p.parse_args()
a.output.mkdir(parents=True,exist_ok=False)
licensed=root/'data/private/arctic47_authorized_20261019'
plan=json.loads((licensed/'acquisition_plan.json').read_text());row=next(r for r in plan['samples'] if r['id']==a.number)
source=inspect_source(licensed/'v2d_hmd',row['sample_id'])
report={'id':a.number,'sample_id':row['sample_id'],'evidence_link':row['evidence_link'],'status':'RUNNING',
        'physical_success':'NOT_VALIDATED','astra_validation':'NOT_RUN','source_persona_success':'NOT_VALIDATED',
        'robot_mapping':'Explicit upstream MANO-to-Sharpa morphology IK; raw MANO and object fields must remain identical'}
try:
    loaded=ManoSharpaData.from_parquet(str(a.loaded),filters=[('sequence_id','==',source['native_sequence_id'])])
    processed=ManoSharpaData.from_parquet(str(a.processed),filters=[('sequence_id','==',source['native_sequence_id'])])
    assert loaded.sequence_id==processed.sequence_id==source['native_sequence_id']
    assert loaded.fps==processed.fps==source['fps']
    report['original_to_loaded']=verify_loaded_source(loaded,source)
    report['preservation']=verify_source_preservation(loaded,processed,source)
    report['object_fk']=verify_objects(processed,Path(source['object_urdf']))
    # Independent FK/quality utilities take a single-sequence attempt directory.
    # Link only this sequence; never hide other sequences behind an unfiltered read.
    selected=a.output/'processed';selected.mkdir()
    folder=a.processed/('sequence_id='+source['native_sequence_id'])
    assert folder.is_dir();(selected/folder.name).symlink_to(folder.resolve(),target_is_directory=True)
    report['hand_urdf_fk']=validate(a.output,root/'work/v2d_runtime_8c778f9')
    with (a.output/'quality.log').open('w') as log:
        subprocess.run([sys.executable,str(root/'scripts/direct3d_inspect_retarget.py'),str(a.output)],stdout=log,stderr=subprocess.STDOUT,check=True)
    report['quality']=json.loads((a.output/'quality.json').read_text())
    assert report['hand_urdf_fk']['status']=='PASS'
    for side in ('left','right'):
        assert report['quality']['hands'][side]['joint_limit_violating_frames_over_1e_5_radians']==0
    report['processed_files']=[{'path':str(f),'sha256':hashlib.sha256(f.read_bytes()).hexdigest()} for f in folder.rglob('*.parquet')]
    report['status']='PASS_SOURCE_PRESERVATION_AND_MORPHOLOGY_FK'
except Exception:report.update(status='FAIL',error=traceback.format_exc())
(a.output/'report.json').write_text(json.dumps(report,indent=2))
print(json.dumps({k:report[k] for k in ('id','status','physical_success')}))
sys.exit(0 if report['status'].startswith('PASS_') else 1)
