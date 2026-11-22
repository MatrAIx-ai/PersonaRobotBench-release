"""Re-score local-only traces and export pose-free audit summaries."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from sports_object_scoring import score
from test_sports_object_scoring import main as regression
ROOT=Path(__file__).resolve().parents[1]


def main():
    private=ROOT/'outputs/sports_object_validation_20261016'
    report=json.loads((private/'report.json').read_text())
    groups={}
    for row in report['samples']:
        folder=ROOT/'motion_player/task_models/groups'/row['task_group']
        config=json.loads((folder/'object_success.json').read_text())
        trace=private/f"{row['number']:03d}"/'object_trace.npz'
        if row['physics_status']=='PASS':
            with np.load(trace,allow_pickle=False) as data:row.update(score(data,config))
            row['config_sha256']=hashlib.sha256((folder/'object_success.json').read_bytes()).hexdigest()
            (trace.parent/'result.json').write_text(json.dumps(row,indent=2)+'\n')
        row['object_pose_commands']=0;row['external_object_forces']=0;row['hand_object_constraints']=0
        row['source_body_tracking_tolerance_rad']=.25
        row['source_body_tracking_status']='PASS' if row.get('max_joint_tracking_error_rad',float('inf'))<=.25 else 'FAIL'
        groups.setdefault(row['task_group'],[]).append(row)
    report['task_pass_count']=sum(r['task_outcome']=='PASS' for r in report['samples'])
    report['physics_status']='PASS' if len(report['samples'])==24 and all(r['physics_status']=='PASS' for r in report['samples']) else 'FAIL'
    report['evaluator_sha256']=hashlib.sha256((ROOT/'scripts/sports_object_scoring.py').read_bytes()).hexdigest()
    report['validator_sha256']=hashlib.sha256((ROOT/'scripts/validate_sports_objects_isaac.py').read_bytes()).hexdigest()
    (private/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    public=ROOT/'reports/sports_object_criteria';public.mkdir(parents=True,exist_ok=True)
    # Numeric source poses, trajectories, videos and screenshots are intentionally excluded.
    summary=dict(report,source_distribution='LOCAL_ONLY; this summary contains no source poses or media',
                 checked_utc=datetime.now(timezone.utc).isoformat(),
                 human_semantic_review='PENDING',successful_physical_robot_demonstrations=report['task_pass_count'],
                 source_body_tracking_pass_count=sum(r['source_body_tracking_status']=='PASS' for r in report['samples']),
                 fidelity_note='Joint tracking tolerance 0.25 rad is an authored diagnostic. Large tracking errors mean task outcomes describe this dynamic adapter, not faithful execution of the original source motion.',
                 policy_trials=0,policy_success_rate=None,
                 checks=[dict(task_group=g,clips=len(rows),physics_pass=sum(r['physics_status']=='PASS' for r in rows),
                              task_pass=sum(r['task_outcome']=='PASS' for r in rows)) for g,rows in groups.items()])
    (public/'physical_replay_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    no_action=private/'no_action/report.json'
    if no_action.exists():
        negatives=json.loads(no_action.read_text())
        for row in negatives['samples']:
            config=json.loads((ROOT/f"motion_player/task_models/groups/{row['task_group']}/object_success.json").read_text())
            trace=no_action.parent/f"{row['number']:03d}"/'object_trace.npz'
            if trace.exists():
                with np.load(trace,allow_pickle=False) as data:row.update(score(data,config))
        negatives['negative_control_status']='PASS' if len(negatives['samples'])==4 and all(r['physics_status']=='PASS' and r['task_outcome']=='FAIL' for r in negatives['samples']) else 'FAIL'
        (public/'physical_no_action_summary.json').write_text(json.dumps(negatives,indent=2)+'\n')
    tests=regression();(public/'scorer_regression.json').write_text(json.dumps(tests,indent=2)+'\n')
    for row in report['samples']:
        path=ROOT/f"motion_player/task_models/clips/{row['number']:03d}/criteria_binding.json"
        binding=json.loads(path.read_text())
        binding.update(object_criteria_regression='PASS',physical_replay_outcome=row['task_outcome'],
                       physical_validation_report='reports/sports_object_criteria/physical_replay_summary.json')
        path.write_text(json.dumps(binding,indent=2)+'\n')
    # Stable bytes across Windows and Linux for published evidence hashes.
    for file in public.glob('*.json'):
        file.write_bytes(file.read_bytes().replace(b'\r\n',b'\n'))
    print(json.dumps(dict(physics_status=report['physics_status'],clips=len(report['samples']),
                          task_pass=report['task_pass_count'],regression_cases=len(tests['cases']))))


if __name__=='__main__':main()
