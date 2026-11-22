#!/usr/bin/env python3
"""Build the dataset-bound prompt/criterion review and score saved evidence on CPU.

This orchestrator invokes only the three offline builders and the report
aggregator. It never invokes a policy provider, simulator or action replay.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
BUILDERS = {
    'history': 'build_history_persona_prompts.py',
    'manipulation': 'build_manipulation_persona_contracts.py',
    'task_sensitivity': 'audit_saved_task_thresholds.py',
}


def commands(snapshot, output, python=sys.executable):
    result = []
    for name, script in BUILDERS.items():
        result.append((name, [python, str(ROOT/'scripts'/script), '--snapshot', str(snapshot),
                              '--out', str(output/name)]))
    result.append(('aggregate', [python, str(ROOT/'scripts/summarize_v2d_criteria_review.py'),
        '--snapshot', str(snapshot), '--history', str(output/'history/summary.json'),
        '--manipulation', str(output/'manipulation/summary.json'),
        '--task-thresholds', str(output/'task_sensitivity/summary.json'), '--out', str(output/'aggregate')]))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot',type=Path,default=ROOT/'reports/v2d_paused_summary_20261114/sample_status_700.csv')
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--dry-run',action='store_true')
    args=parser.parse_args()
    plan=commands(args.snapshot.resolve(),args.out.resolve())
    if args.dry_run:
        print(json.dumps(dict(mode='OFFLINE_ONLY',commands=plan),indent=2));return
    args.out.mkdir(parents=True,exist_ok=False)
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    env['PYTHONPATH']=os.pathsep.join([str(ROOT/'scripts'),str(ROOT),env.get('PYTHONPATH','')])
    completed=[]
    for name,command in plan:
        with (args.out/(name+'.log')).open('w') as log:
            subprocess.run(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        completed.append(name)
        (args.out/'execution.json').write_text(json.dumps(dict(mode='OFFLINE_ONLY',commands=plan,
            completed=completed,api_calls=0,simulations=0,new_trials=0,originals_modified=False),indent=2)+'\n')
        print(name+' completed',flush=True)


if __name__=='__main__':main()
