"""Transfer an inferred robot preshape, not a human trajectory, to606.

Source606 bodies/wrists/clocks and all left-finger references stay unchanged.
Right categorical observations remain source606, with explicit causal imputation.
The small-ball pose is a fixed palm-local initial state, never a prop trajectory.
"""
from pathlib import Path
import argparse,hashlib,json,subprocess,sys
import numpy as np
from pxr import Usd,UsdGeom
from fit_sports_initial_contact import source_for
from inferred_finger_adapter import load_adapter
p=argparse.ArgumentParser();p.add_argument('--baseline',type=Path,required=True);p.add_argument('--donor',type=Path,required=True);p.add_argument('--wrists',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
a=p.parse_args();root=Path(__file__).resolve().parents[1];sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
src,motion,digest=source_for(606);base,record=load_adapter(a.baseline,src,digest,606)
donor_src,donor_motion,donor_digest=source_for(607)
donor,donor_record=load_adapter(a.donor/'finger_adapter.json',donor_src,donor_digest,607)
deps={str(f):sha(f) for f in (motion,donor_motion,a.baseline,a.wrists,a.donor/'finger_adapter.json',a.donor/'scene/607/initial.usdc')}
a.output.mkdir(parents=True,exist_ok=False)
state=root/'outputs/repair50_20261019/ntu3_source_hand_states_v1/606_private_source_hand_states.npz'
with np.load(state,allow_pickle=False) as z:
    assert np.array_equal(z['target_times_seconds'],src['target_times_seconds'])
    assert not bool(z['right_usable_categorical_observation'][0]),'Initial hand preshape is inferred only when no categorical observation exists'
deps[str(state)]=sha(state)
initial={**base[0],**{n:v for n,v in donor[0].items() if n.startswith('right_')}}
template=dict(schema='inferred-dex3-constant-v1',number=606,observed=False,source_motion_sha256=digest,
    original_timestamp_sha256=hashlib.sha256(src['target_times_seconds'].tobytes()).hexdigest(),finger_positions_rad=initial,
    provenance='Initial inferred G1 miniature-ball preshape transfer; no donor source body/time arrays copied')
(a.output/'initial_finger_template.json').write_text(json.dumps(template,indent=2))
subprocess.run([sys.executable,str(root/'scripts/derive_repair50_category_fingers_cs01.py'),'--number','606','--initial-adapter',str(a.output/'initial_finger_template.json'),'--output',str(a.output/'categories')],check=True)
derived=json.loads((a.output/'categories/finger_adapter.json').read_text())
for n in derived['finger_positions_rad']:
    if n.startswith('left_'):derived['finger_positions_rad'][n]=[x[n] for x in base]
keys=('dynamic_finger_hands','finger_drive_gain_units','finger_drive_stiffness','finger_drive_damping','articulated_physical_hand','authored_finger_contact_material')
derived.update({k:record[k] for k in keys});derived['finger_drive_preload_rad']={}
derived.update(source_body23_and_clock_modified=False,preserved_left_native_references=True,
    provenance='Source606 categories rebound causally to inferred initial robot preshape; donor607 contributes no motion/body/timestamps; opt-in miniature scene experiment')
donor_stage=Usd.Stage.Open(str(a.donor/'scene/607/initial.usdc'));cache=UsdGeom.XformCache()
pm=np.asarray(cache.GetLocalToWorldTransform(donor_stage.GetPrimAtPath('/World/Robot/right_hand/right_hand_palm_link'))).T
bm=np.asarray(cache.GetLocalToWorldTransform(donor_stage.GetPrimAtPath('/World/Objects/basketball'))).T
grasp=a.output/'transferred_initial_grasp';grasp.mkdir()
(grasp/'finger_adapter.json').write_text(json.dumps(derived,indent=2))
(grasp/'report.json').write_text(json.dumps(dict(radius_m=.06,ball_center_palm_m=(np.linalg.inv(pm)@bm)[:3,3].tolist(),status='TRANSFERRED_INITIAL_GEOMETRY_NOT_CURRENT_SOURCE_PHYSICS'),indent=2))
refs,_=load_adapter(grasp/'finger_adapter.json',src,digest,606)
assert all(refs[i][n]==base[i][n] for i in range(len(base)) for n in base[0] if n.startswith('left_'))
assert max(abs(refs[i+1][n]-refs[i][n])/(src['target_times_seconds'][i+1]-src['target_times_seconds'][i]) for i in range(len(refs)-1) for n in refs[i])<=6+1e-7
subprocess.run([sys.executable,str(root/'scripts/prepare_repair50_g1_ball_variant_v178_cs01.py'),'--number','606','--baseline-fingers',str(grasp/'finger_adapter.json'),'--wrists',str(a.wrists),'--miniature-grasp',str(grasp),'--output',str(a.output/'miniature')],check=True)
assert all(sha(Path(f))==h for f,h in deps.items())
(a.output/'preparer_snapshot.py').write_bytes(Path(__file__).read_bytes())
out=dict(number=606,status='TRANSFERRED_INFERRED_INITIAL_TEMPLATE_REQUIRES_FULL_GEOMETRY_AND_PHYSICS',dependencies=deps,
    source_motion_sha256=digest,source_arrays_or_timestamps_modified=False,source_body23_and_wrists_preserved=True,left_native_fingers_preserved=True,
    initial_preshape_is_authored_inference=True,source_categorical_observations_rebound_to_current_clip=True,physical_success='NOT_VALIDATED')
(a.output/'report.json').write_text(json.dumps(out,indent=2));print(json.dumps({k:v for k,v in out.items() if k!='dependencies'}),flush=True)
