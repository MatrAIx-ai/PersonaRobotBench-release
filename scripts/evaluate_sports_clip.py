"""One CPU entry point for independent object outcome and executed similarity."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from sports_object_scoring import score
from robot_motion_similarity import compare
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--number',type=int,required=True);p.add_argument('--object-trace',type=Path,required=True);p.add_argument('--robot-trace',type=Path,required=True);p.add_argument('--source-motion',type=Path);p.add_argument('--config',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
binding=json.loads((ROOT/f'motion_player/task_models/clips/{a.number:03d}/criteria_binding.json').read_text());config=a.config or ROOT/binding['object_scoring_config']
expected=next(r['motion_sha256'] for r in json.loads((ROOT/'reports/task_models62/source_replay_verification.json').read_text())['samples'] if r['number']==a.number)
digest=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
if a.source_motion is None:
    playback=json.loads((ROOT/'motion_player/index.json').read_text())['samples'][a.number-1]['playback']
    for prefix in [ROOT/'motion_player/bundles',ROOT/'outputs/recheck700_20261015/input/motion_player/bundles']:
        base=prefix/playback['bundle'];metadata=base/playback['metadata']
        if metadata.exists():
            meta=json.loads(metadata.read_text());candidate=base/meta['motion']
            if candidate.exists() and digest(candidate)==expected:a.source_motion=candidate;break
    if a.source_motion is None:p.error('Source archive not available; provide --source-motion (no trajectory is downloaded).')
assert digest(a.source_motion)==expected,'Wrong archived source for clip; never compare to a replacement demonstration'
with np.load(a.object_trace,allow_pickle=False) as x:outcome=score(x,json.loads(config.read_text()))
with np.load(a.source_motion,allow_pickle=False) as s,np.load(a.robot_trace,allow_pickle=False) as e:similarity=compare(s,e)
assert digest(a.source_motion)==expected
result={'number':a.number,'object_success':outcome,'motion_similarity':similarity,'task_and_retention_pass':bool(outcome.get('success') and similarity.get('retention_gate_pass')),
 'scope':'Measured object outcome and actual execution comparison; neither is a learned-policy success-rate estimate',
 'source_unchanged':True,'sha256':{'source_motion':expected,'object_trace':digest(a.object_trace),'executed_robot_trace':digest(a.robot_trace),'config':digest(config),
 'object_evaluator':digest(Path(__file__).with_name('sports_object_scoring.py')),'similarity_evaluator':digest(Path(__file__).with_name('robot_motion_similarity.py'))}}
a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
