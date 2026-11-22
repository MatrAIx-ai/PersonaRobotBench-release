"""Read-only exact503 reverse-contact audit; original checker and18 physical diagnostics."""
import argparse,hashlib,json,subprocess,sys,tempfile
from pathlib import Path
from audit_native_cupboard import audit_body_stream,joint_limit_observations
ROOT=Path(__file__).resolve().parents[1]


def validate_identity(result,scene):
    from native_cupboard503_qualification import FAMILY,SOURCE
    from components_cupboard_close_g1 import validate_source_spec
    validate_source_spec(scene)
    if (result.get('clip_id')!=503 or result.get('source_clip_id')!=503 or result.get('source_sample')!=SOURCE
        or result.get('native_family')!=FAMILY or not 1<=result.get('model_calls',0)<=4
        or result.get('reference_actions_supplied')is not False):
        raise ValueError('Exact503 model execution/source required')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--evidence',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--expected-task',choices=['PASS','FAIL'],default='PASS');parser.add_argument('--expected-contact',choices=['required','absent','either'],default='required')
    args=parser.parse_args();e=args.evidence.resolve()
    read=lambda name:json.loads((e/name).read_text())
    names=('verification.json','scene.json','initial.usda','native_paths.json','trace.json','native_steps.jsonl.gz',
        'native_bodies_480hz.jsonl.gz','measurements.json','execution_events.json','checker_config.json','checker_input.json')
    before={name:hashlib.sha256((e/name).read_bytes()).hexdigest()for name in names}
    result=read('verification.json');scene=read('scene.json');validate_identity(result,scene)
    from interaction_scoring import score
    frames=read('measurements.json');initial=[frame for frame in frames if frame['t']<=1.+1e-8][-1]
    task,bound,data=score(scene,scene['config'],initial,frames)
    if task!=result['task_checker']or bound!=read('checker_config.json')or data!=read('checker_input.json'):
        raise ValueError('Original503 checker replay differs from retained score/input')
    with tempfile.TemporaryDirectory(prefix='native503_raw_audit_')as folder:
        base=Path(folder)/'native.json'
        subprocess.run([sys.executable,str(ROOT/'scripts/audit_native_articulated.py'),'--evidence',str(e),'--out',str(base),
            '--expected-task',args.expected_task,'--expected-contact',args.expected_contact],check=True)
        report=json.loads(base.read_text())
    bodies=audit_body_stream(e,result,scene);report['checks'].update(bodies['checks']);report['full_rate_body_audit']=bodies
    report['native_joint_limit_observations']=joint_limit_observations(e,result)
    report.update(scope='Independent503 closing task/contact/body/mount diagnosis; original checker and18 physical diagnostics unchanged',
        status='REQUIRES_TRACKING_REVIEW'if all(report['checks'].values())else'REJECTED_MECHANICAL_OR_TASK_CHECK',
        source_clip_id=503,source_sample=result['source_sample'],source_persona_evaluation='N/A',
        original_checker_recomputed=True,input_sha256=before,body_analyzer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    for name,digest in before.items():
        if hashlib.sha256((e/name).read_bytes()).hexdigest()!=digest:raise ValueError('Input changed during audit: '+name)
    with args.out.open('x')as stream:stream.write(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(status=report['status'],checks=report['checks'],full_rate_body_samples=bodies['full_rate_body_samples'])))


if __name__=='__main__':main()
