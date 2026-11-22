"""Verify furnished recordings, measured clearance provenance and motion checks."""
import argparse,gzip,hashlib,json
from pathlib import Path
from beverage_selection.verify_delivery import verify,sha256


def geometry_input(trace, selected, stride=12):
    indices=sorted(set(range(0,len(trace),stride))|{len(trace)-1})
    data={'selected':selected,'samples':[{k:trace[i].get(k) for k in
          ('time_s','phase','link_poses','objects')} for i in indices]}
    return hashlib.sha256(json.dumps(data,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def verify_furnished(directory):
    directory=Path(directory);base=verify(directory)
    report=json.loads((directory/'report.json').read_text())
    trace=json.load(gzip.open(directory/'trace.json.gz','rt'))
    audit=json.loads((directory/'clearance.json').read_text())
    selected='sparkling_water' if report['persona']=='A' else 'orange_juice'
    if report['control']=='wrong_drink':selected='orange_juice' if selected=='sparkling_water' else 'sparkling_water'
    checks={'archive_verified':base['verified'],
            'runtime_integrity':all(report['runtime_integrity'].values()),
            'motion_quality':report['motion_quality']['passed'],
            'measured_clearance_passed':audit['passed'],
            'clearance_trace_hash':audit['trace_sha256']==sha256(directory/'trace.json.gz'),
            'clearance_geometry_input_hash':audit['geometry_input_sha256']==geometry_input(trace,selected,audit['sample_stride']),
            'expected_task_outcome':report['success']==(report['control']=='baseline'),
            'expected_progress':abs(report['metrics']['progress']-({'baseline':1.,'wrong_drink':1.,'noop':0.,'drop':.8}[report['control']]))<1e-9,
            'intentional_drop_observed':report['control']!='drop' or any(v['dropped'] for v in report['metrics']['bottles'].values()),
            'opposite_persona_outcome':report['wrong_persona_success']==(report['control']=='wrong_drink')}
    return {'accepted':all(checks.values()),'checks':checks,'success':report['success'],
            'progress':report['metrics']['progress'],'physics_steps':report['physics_steps'],
            'geometry_input_sha256':audit['geometry_input_sha256'],
            'minimum_clearance_m':{k:v[k]['lower_m'] for k,v in audit['minimum'].items()},
            'motion_quality':report['motion_quality']}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path);args=p.parse_args()
    result=verify_furnished(args.directory);print(json.dumps(result,indent=2));raise SystemExit(0 if result['accepted'] else 1)
