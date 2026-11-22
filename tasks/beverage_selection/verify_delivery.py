"""Verify a saved beverage episode without Isaac Sim or a GPU."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from beverage_selection.trajectory import evaluate_trace


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify(directory, check_sources=True):
    directory=Path(directory)
    report=json.loads((directory/'report.json').read_text())
    trace=json.load(gzip.open(directory/'trace.json.gz','rt'))
    events=json.load(gzip.open(directory/'contact_events.json.gz','rt'))
    clock=json.load(gzip.open(directory/'physics_clock.json.gz','rt'))
    commands=json.load(gzip.open(directory/'commands.json.gz','rt'))
    checks={'artifact_hashes':all((directory/name).is_file() and sha256(directory/name)==digest
                                 for name,digest in report['artifact_sha256'].items()),
            'step_count':len(trace)==report['physics_steps']+1 and len(commands)==report['physics_steps'],
            'initial_state_matches_trace':all(report['initial_state'][k]==v for k,v in trace[0].items())}
    elapsed=0.;clock_matches=len(clock)==len(trace)-1
    for row,delta in zip(trace[1:],clock):
        elapsed+=delta
        clock_matches &= abs(row['physics_time_s']-elapsed)<1e-8
    checks['measured_physics_clock_matches_trace']=clock_matches
    measured={}
    for event in events:
        if event['step']>=0 and event['impulse_Ns']>1e-9:
            measured.setdefault(event['step']+1,{}).setdefault(event['fixture_body'],set()).add(event['robot_body'])
    checks['trace_contacts_match_native_events']=all(
        {k:set(v) for k,v in row['contacts'].items()}==measured.get(i,{})
        for i,row in enumerate(trace))
    if 'motion_quality' in report:
        from beverage_selection.motion_quality import assess
        checks['motion_quality_recomputed']=assess(trace,commands,report['control'],report['physics_dt'])==report['motion_quality']
    recomputed=evaluate_trace(trace,report['persona'])
    checks['score_recomputed']=all(recomputed[k]==report[k] for k in ('success','valid_trace','checks','metrics'))
    opposite=evaluate_trace(trace,'B' if report['persona']=='A' else 'A')
    checks['opposite_persona_recomputed']=opposite['success']==report['wrong_persona_success']
    checks['persona_independent_progress']=opposite['metrics']['progress']==recomputed['metrics']['progress']
    if check_sources:
        checks['current_source_hashes']=all((ROOT.parent.parent/name).is_file() and sha256(ROOT.parent.parent/name)==digest
                                         for name,digest in report['source_sha256'].items())
    return {'verified':all(checks.values()),'checks':checks,'success':recomputed['success'],
            'opposite_persona_success':opposite['success'],'progress':recomputed['metrics']['progress']}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('directory',type=Path)
    parser.add_argument('--archived-sources',action='store_true',help='Skip current-code equality for explicitly historical reports')
    args=parser.parse_args();result=verify(args.directory,not args.archived_sources)
    print(json.dumps(result,indent=2));raise SystemExit(0 if result['verified'] else 1)

if __name__=='__main__':main()
