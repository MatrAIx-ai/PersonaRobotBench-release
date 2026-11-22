"""Read-only reconciliation of B09 source-resource gaps against the upstream pilot branch (2026-10-27).

The B09 terminal record (2026-10-19 06:56Z) listed GAIT3D_SOURCE_FRAMES_UNAVAILABLE (IDs 1-48) and
NTU_SOURCE_BODY_BUNDLE_UNAVAILABLE (617/618). origin/pilot/real-human-persona later tracked these
resources (Gait3D selected SMPL frames + kinematic source replays; NTU cohort59 bundle). This script
records, per ID, the upstream commit, artifact paths, file hashes and the upstream replay evidence
status, read with `git show` from the main checkout. It runs no simulation and changes no B09
episode, ledger state or authored-task result; source persona remains NOT_VALIDATED.
"""
import json,subprocess,hashlib
from pathlib import Path
REPO=Path('/home/yixuan41/PersonaRobotBench');REF='origin/pilot/real-human-persona'
BASE=Path('/home/yixuan41/prb-B12-20261019/outputs/claims/full_plan_20261022')
def show(path):return subprocess.run(['git','show',f'{REF}:{path}'],cwd=REPO,capture_output=True).stdout
def exists(path):return subprocess.run(['git','cat-file','-e',f'{REF}:{path}'],cwd=REPO).returncode==0
def main():
 commit=subprocess.check_output(['git','rev-parse',REF],cwd=REPO,text=True).strip()
 inv=json.loads(show('reports/internal_data_delivery/gait3d_files.json'));files={f['path']:f for f in inv['files']}
 ledger=json.loads((BASE/'ledger.json').read_text())['records'];plan=json.loads((BASE/'plan.json').read_text())['batches']['B09']
 index=json.loads((Path('/home/yixuan41/prb-B12-20261019')/'motion_player/index.json').read_text())['samples']
 rows=[]
 for n in plan:
  row=next(r for r in index if r['number']==n);sample=row.get('sample_id') or row.get('key','').split('/')[-1];out=dict(id=n,dataset=row['dataset'],sample_id=sample,user_id=row.get('user_id'),ledger_state=ledger[str(n)]['state'])
  if row['dataset']=='gait3d':
   locs=inv['artifact_locations'].get(sample,[]);replay_dirs=[p for p in locs if p.startswith('data/isaac/')]
   ev={}
   for d in replay_dirs:
    for name in ['replay_evidence.json','visual_review.json','replay.success']:
     p=f'{d}/{name}'
     if p in files:ev[p]=dict(sha256=files[p]['sha256'],bytes=files[p]['bytes'])
    try:e=json.loads(show(f'{d}/replay_evidence.json'));out['upstream_replay_status']={k:e[k] for k in e if k in ['status','frames','scope','pose_updates_after_reset','source_frames','success'] }
    except Exception as x:out['upstream_replay_status']=f'unreadable: {x!r}'
   smpl=[p for p in files if p.startswith(f'data/raw/gait3d/selected/{sample}/smpl/')]
   out.update(upstream_artifact_locations=locs,upstream_smpl_frame_files=len(smpl),upstream_sequence_index=dict(path=f'data/raw/gait3d/selected/{sample}/sequence_index.json',sha256=files.get(f'data/raw/gait3d/selected/{sample}/sequence_index.json',{}).get('sha256')),upstream_replay_evidence=ev,resolution='SOURCE_RESOURCES_DELIVERED_UPSTREAM' if locs and smpl and ev else 'STILL_MISSING_UPSTREAM')
  else:
   key=row.get('sample_id') or row.get('key','').split('/')[-1];base=f'examples/real_human/ntu_g1_skeleton_cohort59/samples/{key}'
   present={p:exists(f'{base}/{p}') for p in ['sample.json','robot_motion.npz','provenance.json','media/replay.mp4','scene/replay.usda']}
   rep=f'data/isaac/ntu120_scale100/{key}/current_quality_run01'
   rep_present={p:exists(f'{rep}/{p}') for p in ['replay.mp4','replay_evidence.json','visual_review.json']}
   out.update(upstream_bundle=base,bundle_files_present=present,upstream_replay_dir=rep,replay_files_present=rep_present,bundle_sample_sha256=hashlib.sha256(show(f'{base}/sample.json')).hexdigest() if present['sample.json'] else None,resolution='SOURCE_RESOURCES_DELIVERED_UPSTREAM' if all(present.values()) else 'STILL_MISSING_UPSTREAM')
  out.update(source_persona='NOT_VALIDATED (no independent per-source persona checker)',authored_task_unchanged=True,note='Upstream resources are kinematic source replays/retargets delivered by the dataset owner; this coordinator did not re-run or certify original-source fidelity for the authored task episodes.')
  rows.append(out)
 result=dict(upstream_ref=REF,upstream_commit=commit,inventory='reports/internal_data_delivery/gait3d_files.json',inventory_status=inv['inventory_status'],ids=rows,summary={k:sum(r['resolution']==k for r in rows) for k in ['SOURCE_RESOURCES_DELIVERED_UPSTREAM','STILL_MISSING_UPSTREAM']},scope='Read-only git show of upstream branch; no simulation, no ledger change, no new task or persona claim.')
 (BASE/'B09_upstream_source_evidence.json').write_text(json.dumps(result,indent=2));print(json.dumps(result['summary']),commit)
if __name__=='__main__':main()
