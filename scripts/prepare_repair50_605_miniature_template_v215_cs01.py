"""Transfer an inferred robot preshape, not a human trajectory, to605.

Source605 body23/clock and selected independent wrists stay unchanged.
Left finger template is canonical neutral; all native category constraints are rebound.
Right categorical observations remain source605, with explicit causal imputation.
The small-ball pose is a fixed palm-local initial state, never a prop trajectory.
"""
from pathlib import Path
import argparse,hashlib,json,subprocess,sys
import numpy as np
from pxr import Usd,UsdGeom
from fit_sports_initial_contact import source_for
from inferred_finger_adapter import load_adapter
p=argparse.ArgumentParser();p.add_argument('--donor',type=Path,required=True);p.add_argument('--wrists',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
a=p.parse_args();root=Path(__import__('fit_sports_initial_contact').__file__).resolve().parents[1];sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
src,motion,digest=source_for(605)
donor_src,donor_motion,donor_digest=source_for(607)
donor,donor_record=load_adapter(a.donor/'finger_adapter.json',donor_src,donor_digest,607)
record=donor_record;root_scene=next(x for x in json.loads((root/'motion_player/task_models/index.json').read_text())['samples'] if x['number']==605);spec_file=root/root_scene['scene']/'scene.json';spec=json.loads(spec_file.read_text());base=[{n:float(spec['initial_joint_positions_rad'][n]) for n in donor[0]} for _ in src['target_times_seconds']]
deps={str(f):sha(f) for f in (motion,donor_motion,a.wrists,a.donor/'finger_adapter.json',a.donor/'scene/607/initial.usdc',spec_file,Path(__file__))}
a.output.mkdir(parents=True,exist_ok=False)
state=root/'outputs/repair50_20261019/ntu3_source_hand_states_v1/605_private_source_hand_states.npz'
with np.load(state,allow_pickle=False) as z:
    assert np.array_equal(z['target_times_seconds'],src['target_times_seconds'])
    initial_category=int(z['right_state'][0]) if bool(z['right_usable_categorical_observation'][0]) else None
    assert initial_category!=2,'Observed open initial hand; reject closed-preshape transfer instead of overriding observation'
deps[str(state)]=sha(state)
initial={**base[0],**{n:v for n,v in donor[0].items() if n.startswith('right_')}}
template=dict(schema='inferred-dex3-constant-v1',number=605,observed=False,source_motion_sha256=digest,
    original_timestamp_sha256=hashlib.sha256(src['target_times_seconds'].tobytes()).hexdigest(),finger_positions_rad=initial,
    provenance='Initial inferred G1 miniature-ball preshape transfer; no donor source body/time arrays copied')
(a.output/'initial_finger_template.json').write_text(json.dumps(template,indent=2))
subprocess.run([sys.executable,str(root/'scripts/derive_repair50_category_fingers_cs01.py'),'--number','605','--initial-adapter',str(a.output/'initial_finger_template.json'),'--output',str(a.output/'categories')],check=True)
derived=json.loads((a.output/'categories/finger_adapter.json').read_text())

keys=('dynamic_finger_hands','finger_drive_gain_units','finger_drive_stiffness','finger_drive_damping','articulated_physical_hand','authored_finger_contact_material')
derived.update({k:record[k] for k in keys});derived['finger_drive_preload_rad']={}
derived.update(source_body23_and_clock_modified=False,left_template_neutral_not_native_observation=True,
    provenance='Source605 categories rebound causally to inferred initial robot preshape; donor607 contributes no motion/body/timestamps; opt-in miniature scene experiment')
donor_stage=Usd.Stage.Open(str(a.donor/'scene/607/initial.usdc'));cache=UsdGeom.XformCache()
pm=np.asarray(cache.GetLocalToWorldTransform(donor_stage.GetPrimAtPath('/World/Robot/right_hand/right_hand_palm_link'))).T
bm=np.asarray(cache.GetLocalToWorldTransform(donor_stage.GetPrimAtPath('/World/Objects/basketball'))).T
grasp=a.output/'transferred_initial_grasp';grasp.mkdir()
(grasp/'finger_adapter.json').write_text(json.dumps(derived,indent=2))
(grasp/'report.json').write_text(json.dumps(dict(radius_m=.06,ball_center_palm_m=(np.linalg.inv(pm)@bm)[:3,3].tolist(),status='TRANSFERRED_INITIAL_GEOMETRY_NOT_CURRENT_SOURCE_PHYSICS'),indent=2))
refs,_=load_adapter(grasp/'finger_adapter.json',src,digest,605)
assert all(np.isfinite(x[n]) for x in refs for n in x)
assert max(abs(refs[i+1][n]-refs[i][n])/(src['target_times_seconds'][i+1]-src['target_times_seconds'][i]) for i in range(len(refs)-1) for n in refs[i])<=6+1e-7
completed=subprocess.run([sys.executable,str(root/'scripts/prepare_repair50_g1_ball_variant_v179_cs01.py'),'--number','605','--baseline-fingers',str(grasp/'finger_adapter.json'),'--wrists',str(a.wrists),'--miniature-grasp',str(grasp),'--output',str(a.output/'miniature')])
assert all(sha(Path(f))==h for f,h in deps.items())
(a.output/'preparer_snapshot.py').write_bytes(Path(__file__).read_bytes())
out=dict(number=605,status='INITIAL_GEOMETRY_CANDIDATE_REQUIRES_FULL_AUDIT' if completed.returncode==0 else 'REJECTED_INITIAL_OBJECT_GEOMETRY',dependencies=deps,
    source_motion_sha256=digest,source_arrays_or_timestamps_modified=False,source_body23_and_wrists_preserved=True,left_template_policy='Canonical scene neutral initial angles, not an archived source finger measurement',
    initial_preshape_is_authored_inference=True,source_categorical_observations_rebound_to_current_clip=True,worker_returncode=completed.returncode,physical_success='NOT_VALIDATED')
(a.output/'report.json').write_text(json.dumps(out,indent=2));print(json.dumps({k:v for k,v in out.items() if k!='dependencies'}),flush=True)

raise SystemExit(completed.returncode)
