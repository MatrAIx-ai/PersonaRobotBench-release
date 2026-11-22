"""Re-measure a retained jar trajectory without changing the original execution."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from interaction_scoring import score, signal, circle_overlap
from jar_clearance import lid_gap_m, MEASUREMENT_VERSION

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--recording',type=Path,required=True)
    p.add_argument('--scene',type=Path,default=Path('motion_player/interaction/119_friction_compact_avoid'))
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();scene=ROOT/a.scene;hashes={}
    def read(name):
        path=a.recording/(name+'.json')
        raw=path.read_bytes() if path.exists() else gzip.decompress(Path(str(path)+'.gz').read_bytes())
        hashes[name]=hashlib.sha256(raw).hexdigest()
        return json.loads(raw)
    report=read('verification');trace=read('trace');thread=read('thread')
    assert len(trace)==len(thread)>1
    spec=json.loads((scene/'scene.json').read_text())
    assert hashlib.sha256((scene/'initial.usda').read_bytes()).hexdigest()==report['scene_sha256']
    frames=[]
    for f,s in zip(trace,thread):
        assert abs(f['t']-s['t'])<1e-6
        jar,lid=f['objects']['jar'],f['objects']['lid'];q=jar['quaternion_wxyz']
        local=Rotation.from_quat([*q[1:],q[0]]).inv().apply(np.array(lid['position'])-jar['position'])
        r=spec['screw']['jar_radius_m'];lr=spec['objects']['lid']['size'][0]
        aperture=max(0.,1-circle_overlap(r,lr,np.linalg.norm(local[:2]))/(np.pi*r*r))
        frames.append({'t':f['t'],'measurements':{'thread_engaged':signal(s['engaged'],'1'),
            'lid_gap':signal(lid_gap_m(spec,jar,lid),'m'),'aperture_fraction':signal(aperture,'1')}})
    initial=min(frames,key=lambda x:abs(x['t']-3.)) if trace[-1]['t']>3.5 else frames[0]
    config=json.loads((scene/'bound_config.json').read_text())
    result,bound,data=score(spec,config,initial,frames)
    data['provenance']['producer']=MEASUREMENT_VERSION+'_retained_physics_trace'
    last=data['final_window']
    summary={'measurement_version':MEASUREMENT_VERSION,'recording':str(a.recording.resolve()),
        'rescore_only':True,'new_physics_execution':False,'original_evidence_modified':False,
        'source_sha256':hashes,'original_task_score':report['task_score'],'task_score':result,
        'gap_definition':'Conservative 3D clearance between the oriented lid cylinder and jar-opening disk; exact for parallel axes.',
        'thresholds':bound['target_rules'],'time_window_rules':bound['time_window_rules'],
        'final_window':{'start_s':last[0]['t'],'end_s':last[-1]['t'],'samples':len(last),
            'min_lid_gap_m':min(x['measurements']['lid_gap']['value'] for x in last),
            'min_aperture_fraction':min(x['measurements']['aperture_fraction']['value'] for x in last),
            'all_threads_disengaged':all(not x['measurements']['thread_engaged']['value'] for x in last)},
        'execution_quality_note':'Object poses and any drop/hold failures are unchanged; this report only re-evaluates the jar-opening goal.',
        'implementation_sha256':{name:hashlib.sha256((ROOT/'scripts'/name).read_bytes()).hexdigest()
                                 for name in ['jar_clearance.py','rescore_open_jar.py','interaction_scoring.py']}}
    a.out.mkdir(parents=True,exist_ok=False)
    for name,value in [('summary',summary),('measurements',data),('bound_config',bound)]:
        (a.out/(name+'.json')).write_text(json.dumps(value,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
