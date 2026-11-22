"""Read-only exact Euler-branch diagnostic for the loaded three-axis wrist.

Tests source orientation feasibility under fixed archived elbows, not task
feasibility. Never changes angles, source frames, observation gates or clocks.
Only certifies branch enumeration for distinct intrinsic axes, identity
interstitial rotations and non-gimbal targets; all other cases remain unknown.
"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import warnings
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Usd, UsdPhysics
from fit_sports_initial_contact import source_for
from interaction_geometry import joint_graph, forward_kinematics
from inferred_wrist_adapter import load_adapter, NAMES, wrist_graphs
from fit_repair50_thumb_anchor_wrist_v75_cs01 import observed_frames

p=argparse.ArgumentParser()
p.add_argument('--numbers',type=int,nargs='+',required=True)
p.add_argument('--asset',type=Path,required=True)
p.add_argument('--prior-root',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
a=p.parse_args()
a.output.mkdir(parents=True,exist_ok=False)
sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
(a.output/'auditor_snapshot.py').write_bytes(Path(__file__).read_bytes())
helper=Path(__file__).with_name('fit_repair50_thumb_anchor_wrist_v75_cs01.py')
helper_sha=sha(helper)
(a.output/'observation_helper_snapshot.py').write_bytes(helper.read_bytes())
stage=Usd.Stage.Open(str(a.asset))
model_sha=hashlib.sha256(stage.Flatten().ExportToString().encode()).hexdigest()
_,graph=joint_graph(stage)
chains=wrist_graphs(graph)
joints={prim.GetName():UsdPhysics.RevoluteJoint(prim) for prim in stage.Traverse() if prim.IsA(UsdPhysics.RevoluteJoint)}
rows=[]
for number in a.numbers:
    source,file,digest=source_for(number)
    prior_path=a.prior_root/str(number)/'wrist_adapter.json'
    prior,record=load_adapter(prior_path,source,digest,number)
    prior_sha=sha(prior_path)
    sides={}
    for side,chain in chains.items():
        calibration=record['semantic_robot_palm_calibration'][side]
        assert calibration['model_flattened_layer_sha256']==model_sha
        names=[n for n in NAMES if n.startswith(side)]
        low,high=np.deg2rad([[joints[n].GetLowerLimitAttr().Get(),joints[n].GetUpperLimitAttr().Get()] for n in names]).T
        assert np.all(low>=-np.pi) and np.all(high<=np.pi),'Winding enumeration assumes current narrow mechanical ranges'
        ordered=[];parent='/World/Robot/'+side+'_elbow_link'
        while len(ordered)<3:
            j=next(j for j in chain if j[0]==parent);ordered.append(j);parent=j[1]
        sequence=''.join(j[5] for j in ordered)
        interstitial=[ordered[i][4][:3,:3].T@ordered[i+1][3][:3,:3] for i in (0,1)]
        supported=bool(len(set(sequence))==3 and all(np.max(abs(m-np.eye(3)))<1e-12 for m in interstitial))
        frame_rows=[]
        semantic=np.asarray(calibration['robot_semantic_frame_columns'])
        mount=np.asarray(calibration['neutral_wrist_to_palm_mount_rotation'])
        elbow_index=list(source['g1_link_names']).index(side+'_elbow_link')
        for i,(human,reasons) in enumerate(observed_frames(source,side,True)):
            r={'frame':i,'source_observation_usable':human is not None,'reasons':reasons}
            if human is None or not supported:
                r['exact_orientation_branch_status']='MISSING_OBSERVATION_OR_UNSUPPORTED_CHAIN'
                frame_rows.append(r);continue
            elbow=Rotation.from_quat(source['g1_quaternions_wxyz'][i,elbow_index][[1,2,3,0]]).as_matrix()
            target=elbow.T@human@semantic.T@mount.T
            elementary=ordered[0][3][:3,:3].T@target@ordered[-1][4][:3,:3]
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                first=Rotation.from_matrix(elementary).as_euler(sequence)
            gimbal=bool(bool(caught) or abs(np.cos(first[1]))<1e-6)
            if gimbal:
                r.update(principal_intrinsic_angles_rad=first.tolist(),gimbal_degenerate=True,exact_orientation_branch_status='GIMBAL_CONTINUUM_NOT_CERTIFIED')
                frame_rows.append(r)
                continue
            branches=[first,np.array([first[0]+np.pi,np.pi-first[1],first[2]+np.pi])]
            roots=[];inside=[]
            for branch in branches:
                assert np.linalg.norm(Rotation.from_matrix(elementary.T@Rotation.from_euler(sequence,branch).as_matrix()).as_rotvec())<1e-8
                for shift in itertools.product((-2*np.pi,0.,2*np.pi),repeat=3):
                    candidate=branch+shift
                    # Chain order and public NAMES order need not coincide.
                    q={j[2]:float(v) for j,v in zip(ordered,candidate)}
                    q_ordered=np.array([q[n] for n in names])
                    actual=forward_kinematics(np.eye(4),chain,q,'/World/Robot/'+side+'_elbow_link')[parent][:3,:3]
                    residual=float(np.linalg.norm(Rotation.from_matrix(target.T@actual).as_rotvec()))
                    assert residual<1e-8
                    in_bounds=bool(np.all(q_ordered>=low-1e-9) and np.all(q_ordered<=high+1e-9))
                    roots.append({'joint_positions_rad':q,'within_mechanical_limits':in_bounds,'fk_residual_rad':residual})
                    if in_bounds:inside.append(q)
            r.update(target_elbow_to_wrist_rotation=target.tolist(),principal_intrinsic_angles_rad=first.tolist(),
                     exact_bounded_solutions=inside,enumerated_roots=roots,gimbal_degenerate=gimbal,
                     exact_orientation_branch_status='GIMBAL_CONTINUUM_NOT_CERTIFIED' if gimbal else
                        'EXACT_BOUNDED_SOLUTION_FOUND' if inside else 'NO_BOUNDED_SOLUTION_IN_COMPLETE_NONGIMBAL_BRANCH_ENUMERATION')
            frame_rows.append(r)
        counts={state:sum(f['exact_orientation_branch_status']==state for f in frame_rows)
                for state in sorted(set(f['exact_orientation_branch_status'] for f in frame_rows))}
        sides[side]={'axis_sequence':sequence,'supported_distinct_axis_chain':supported,
                     'interstitial_rotation_matrices':np.asarray(interstitial).tolist(),
                     'mechanical_lower_rad':dict(zip(names,low.tolist())),'mechanical_upper_rad':dict(zip(names,high.tolist())),
                     'counts':counts,'frames':frame_rows}
    assert sha(file)==digest and sha(prior_path)==prior_sha
    rows.append({'number':number,'source_motion_sha256':digest,'source_clock_sha256':hashlib.sha256(source['target_times_seconds'].tobytes()).hexdigest(),
                 'prior_sha256':prior_sha,'sides':sides,'source_or_adapters_modified':False,
                 'source_orientation_feasibility_scope':'Exact wrist rotation under fixed archived elbow, loaded wrist limits and explicit thumb2 semantic calibration only; not task or whole-arm impossibility',
                 'task_success':'NOT_VALIDATED'})
    print(json.dumps({'number':number,'counts':{s:d['counts'] for s,d in sides.items()}}),flush=True)
assert sha(helper)==helper_sha
(a.output/'report.json').write_text(json.dumps({'schema':'exact-wrist-branch-diagnostic-v1','model_flattened_layer_sha256':model_sha,
    'observation_helper_sha256':helper_sha,'code_sha256':sha(Path(__file__)),'samples':rows,'task_acceptances':0},indent=2))
