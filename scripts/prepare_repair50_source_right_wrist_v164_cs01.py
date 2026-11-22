"""Source-orientation-derived right wrist, retaining clean inferred left wrist.

Only an explicit inferred wrist adapter changes. No goal/object enters wrist
inference. Reposition the initial ball rigidly with its original palm-local
grasp; no source pose, clock, finger reference or score changes.
"""
from pathlib import Path
import argparse,hashlib,json,shutil,subprocess,sys
import numpy as np
from pxr import Usd,UsdGeom,Sdf
from fit_sports_initial_contact import source_for
from inferred_wrist_adapter import load_adapter
from fit_racket_scene_objects import matrix_pose
p=argparse.ArgumentParser();p.add_argument('--left-parent',type=Path,required=True);p.add_argument('--right-parent',type=Path,required=True);p.add_argument('--preparation',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
a=p.parse_args();root=Path(__file__).resolve().parents[1];sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
source,motion,digest=source_for(607)
left,l=load_adapter(a.left_parent,source,digest,607);right,r=load_adapter(a.right_parent,source,digest,607)
assert 'temporal_source_orientation_audit' in r
deps={str(f):sha(f) for f in (motion,a.left_parent,a.right_parent,a.preparation/'finger_adapter.json',a.preparation/'scene/607/initial.usdc')}
record={k:l[k] for k in ('schema','number','observed','source_motion_sha256','original_timestamp_sha256','times_seconds')}
record['wrist_positions_rad']={n:[x[n] for x in (right if n.startswith('right_') else left)] for n in left[0]}
record.update(source_arrays_or_timestamps_modified=False,source_body_23_modified=False,
    provenance='Right wrist uses object-free temporal source thumb-anchor fit; left wrist retains clean geometry parent. Explicit morphology adapter, not source observations or task acceptance',
    right_source_orientation_audit=r['temporal_source_orientation_audit']['right'],
    parent_left_sha256=sha(a.left_parent),parent_right_sha256=sha(a.right_parent),physical_success='NOT_VALIDATED')
a.output.mkdir(parents=True,exist_ok=False)
wrists=a.output/'wrist_adapter.json';wrists.write_text(json.dumps(record,indent=2))
actual,_=load_adapter(wrists,source,digest,607)
assert all(x[n]==left[i][n] for i,x in enumerate(actual) for n in x if n.startswith('left_'))
assert max(abs(actual[i+1][n]-actual[i][n])/(source['target_times_seconds'][i+1]-source['target_times_seconds'][i]) for i in range(len(actual)-1) for n in actual[i])<=6+1e-7
shutil.copyfile(a.preparation/'finger_adapter.json',a.output/'finger_adapter.json')
subprocess.run([sys.executable,str(root/'scripts/prepare_repair50_source_initial_pose_v83_cs01.py'),'--number','607','--wrists',str(wrists),'--fingers',str(a.output/'finger_adapter.json'),'--output',str(a.output/'preview')],check=True)
old=Usd.Stage.Open(str(a.preparation/'scene/607/initial.usdc'));new=Usd.Stage.Open(str(a.output/'preview/initial.usdc'))
path='/World/Robot/right_hand/right_hand_palm_link'
def world(stage,path):return np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath(path))).T
oldp=world(old,path);local=np.linalg.inv(oldp)@world(old,'/World/Objects/basketball')
target=world(new,path)@local
# Preserve the entire parent's object/material scene; only its initial ball pose changes.
stage=old
stage.RemovePrim('/World/Robot')
assert Sdf.CopySpec(new.GetRootLayer(),Sdf.Path('/World/Robot'),stage.GetRootLayer(),Sdf.Path('/World/Robot'))
matrix_pose(stage.GetPrimAtPath('/World/Objects/basketball'),target)
folder=a.output/'scene/607';shutil.copytree(a.preparation/'scene/607',folder)
stage.GetRootLayer().Export(str(folder/'initial.usdc'))
fit=json.loads((folder/'fit.json').read_text());fit['source_right_wrist_initial_object_fit']=dict(wrist_adapter_sha256=sha(wrists),method='Unchanged palm-local initial grasp, moved with inferred source-orientation right wrist',initial_object_only=True)
(folder/'fit.json').write_text(json.dumps(fit,indent=2))
assert all(sha(Path(f))==h for f,h in deps.items())
(a.output/'preparer_snapshot.py').write_bytes(Path(__file__).read_bytes())
out=dict(number=607,status='SOURCE_ORIENTATION_ADAPTER_REQUIRES_FULL_GEOMETRY_AND_PHYSICS',dependencies=deps,
    source_motion_sha256=digest,source_body23_or_clock_modified=False,finger_reference_unchanged=True,
    wrist_adapter_sha256=sha(wrists),finger_adapter_sha256=sha(a.output/'finger_adapter.json'),
    right_source_orientation_audit=r['temporal_source_orientation_audit']['right'],physical_success='NOT_VALIDATED')
(a.output/'report.json').write_text(json.dumps(out,indent=2));print(json.dumps({k:v for k,v in out.items() if k not in ('dependencies','right_source_orientation_audit')}),flush=True)
