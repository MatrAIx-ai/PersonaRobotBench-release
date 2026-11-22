"""Own-source closing audit using unchanged native503 measurement functions."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import native_cupboard_close_source_equivalence as eq
from audit_native_cupboard import audit_body_stream,joint_limit_observations


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--evidence',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--clip',type=int,choices=eq.TARGETS,required=True);p.add_argument('--expected-task',choices=['PASS','FAIL'],required=True)
    args=p.parse_args();e=args.evidence.resolve();q=eq.anchor;job=e.parent
    prepared,_=eq.verify_job(job,number=args.clip);source=eq.source_for(args.clip)
    result=q.read(e/'verification.json');scene=q.read(e/'scene.json')
    for value in (result,scene):
        if (value.get('source_sample')!=source or value.get('source_clip_id')!=args.clip
                or value.get('mechanics_template_clip_id')!=503 or value.get('native_family')!=eq.FAMILY):
            raise ValueError('Cupboard raw evidence source differs')
    if result.get('clip_id')!=args.clip or scene.get('number')!=args.clip or scene['config']!=q.read(job/'task_config.json'):
        raise ValueError('Cupboard raw task identity/checker differs')
    with tempfile.TemporaryDirectory(prefix='native_cupboard_target_audit_')as folder:
        path=Path(folder)/'native.json'
        subprocess.run([sys.executable,str(job/'scripts/audit_native_articulated.py'),'--evidence',str(e),'--out',str(path),
            '--expected-task',args.expected_task,'--expected-contact','required'if args.expected_task=='PASS'else'either'],check=True)
        report=q.read(path)
    bodies=audit_body_stream(e,result,scene);report['checks'].update(bodies['checks']);report['full_rate_body_audit']=bodies
    report['native_joint_limit_observations']=joint_limit_observations(e,result)
    report.update(scope='Own-source read-only native/contact/body/mount audit; unchanged original18 checks and target task checker',
        status='REQUIRES_TRACKING_REVIEW'if all(report['checks'].values())else'REJECTED_MECHANICAL_OR_TASK_CHECK',
        source_clip_id=args.clip,source_sample=source,mechanics_template_clip_id=503)
    report['input_sha256']['native_bodies_480hz.jsonl.gz']=q.sha(e/'native_bodies_480hz.jsonl.gz')
    report['body_analyzer_sha256']=q.sha(job/'scripts/audit_native_cupboard.py')
    report['source_analyzer_sha256']=q.sha(Path(__file__))
    with args.out.open('x')as stream:json.dump(report,stream,indent=2,allow_nan=False);stream.write('\n')


if __name__=='__main__':main()
