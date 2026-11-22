"""Report both unchanged uploaded criteria and current release object-state checks."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'score_helpers'))
from interaction_scoring import score
from object_state_conditions import augment,configure


def main():
    p=argparse.ArgumentParser();p.add_argument('--recording',type=Path,required=True);a=p.parse_args()
    report=json.loads((a.recording/'verification.json').read_text())
    spec=json.loads((ROOT/report['scene']/'scene.json').read_text())
    frames=json.loads((a.recording/'measurements.json').read_text());trace=json.loads((a.recording/'trace.json').read_text())
    if not frames or not trace:raise ValueError('No measured physics frames; cannot score')
    initial=frames[0]
    legacy,config,data=score(spec,spec['config'],initial,frames)
    (a.recording/'checker_config.json').write_text(json.dumps(config,indent=2))
    (a.recording/'checker_measurements.json').write_text(json.dumps(data))
    augmented,augmented_initial=augment(spec,copy.deepcopy(frames),trace,copy.deepcopy(initial))
    release,release_config,_=score(spec,configure(spec,spec['config']),augmented_initial,augmented)
    value={'clip':spec['number'],'original_uploaded_checker':legacy,'release_object_state_checker':release,
        'release_config':release_config,'physical_controller_completed':not bool(report.get('error')),
        'controller_error':report.get('error'),'initial_state_ready':report.get('initial_state_ready'),
        'execution_quality':{k:report.get(k) for k in ['verified_transfer_pass','acquisition','transport_hand_contact_fraction','max_robot_furniture_contact_N']},
        'model_calls':len(report.get('astra_decisions',[])),
        'simulated_time_s':trace[-1]['t'],'frames':len(trace),
        'trace_sha256':hashlib.sha256((a.recording/'trace.json').read_bytes()).hexdigest(),
        'scope':'New measured PhysX execution with Astra supervising fixed authored skills. Separate original and object-state results; no score substitution.'}
    (a.recording/'checker_results.json').write_text(json.dumps(value,indent=2)+'\n')
    print(json.dumps(value,indent=2))


if __name__=='__main__':main()
