"""Correct inherited adapter metadata and measure source orientation, no angle edit.

Preserves raw completed v82 outputs/snapshots. Exports new opt-in adapters with
identical arrays and explicit metadata correction provenance. Not an acceptance.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Usd, UsdPhysics
from fit_sports_initial_contact import source_for
from inferred_wrist_adapter import load_adapter, reference_similarity, wrist_graphs
from inferred_finger_adapter import load_adapter as load_fingers
from interaction_geometry import joint_graph, forward_kinematics
from fit_repair50_thumb_anchor_wrist_v75_cs01 import observed_frames

p=argparse.ArgumentParser()
p.add_argument('--candidate',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
a=p.parse_args()
sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
raw_report=json.loads((a.candidate/'report.json').read_text())
assert raw_report['number']==607
assert raw_report['rate_valid'] and raw_report['bounds_valid']
source,file,digest=source_for(607)
assert raw_report['source_motion_sha256']==digest
wrist_path=a.candidate/'wrist_adapter.json'
finger_path=a.candidate/'finger_adapter.json'
wrists,record=load_adapter(wrist_path,source,digest,607)
fingers,finger_record=load_fingers(finger_path,source,digest,607)
dependencies={str(path):sha(path) for path in (file,wrist_path,finger_path,a.candidate/'report.json',a.candidate/'fitter_snapshot.py')}
for helper_name in ('fit_repair50_thumb_anchor_wrist_v75_cs01.py','interaction_geometry.py','inferred_wrist_adapter.py','inferred_finger_adapter.py'):
    helper=Path(__file__).with_name(helper_name)
    dependencies[str(helper)]=sha(helper)
root=Path(__file__).resolve().parents[1]
row=next(r for r in json.loads((root/'motion_player/task_models/index.json').read_text())['samples'] if r['number']==607)
asset=root/row['scene']/'initial.usda'
stage=Usd.Stage.Open(str(asset))
_,graph=joint_graph(stage)
chains=wrist_graphs(graph)
joints={prim.GetName():UsdPhysics.RevoluteJoint(prim) for prim in stage.Traverse() if prim.IsA(UsdPhysics.RevoluteJoint)}
post_run_constraints={}
for label,refs in (('wrists',wrists),('fingers',fingers)):
    names=list(refs[0]);q=np.array([[r[n] for n in names] for r in refs])
    lo,hi=np.deg2rad([[joints[n].GetLowerLimitAttr().Get(),joints[n].GetUpperLimitAttr().Get()] for n in names]).T
    rate=float(np.max(abs(np.diff(q,axis=0)/np.diff(source['target_times_seconds'])[:,None])))
    bounds_valid=bool(np.all(q>=lo-1e-7) and np.all(q<=hi+1e-7))
    assert bounds_valid and rate<=6+1e-7
    post_run_constraints[label]={'bounds_valid':bounds_valid,'maximum_rate_rad_s':rate,'audit_phase':'POST_RUN'}
audit={}
for side,chain in chains.items():
    calibration=record['semantic_prior_calibration'][side]
    assert calibration['model_flattened_layer_sha256']==hashlib.sha256(stage.Flatten().ExportToString().encode()).hexdigest()
    semantic=np.asarray(calibration['robot_semantic_frame_columns'])
    mount=np.asarray(calibration['neutral_wrist_to_palm_mount_rotation'])
    elbow='/World/Robot/'+side+'_elbow_link'
    end='/World/Robot/'+side+'_wrist_yaw_link'
    elbow_id=list(source['g1_link_names']).index(side+'_elbow_link')
    frame_rows=[]
    for i,(human,reasons) in enumerate(observed_frames(source,side,True)):
        error=None
        if human is not None:
            elbow_r=Rotation.from_quat(source['g1_quaternions_wxyz'][i,elbow_id][[1,2,3,0]]).as_matrix()
            actual=forward_kinematics(np.eye(4),chain,wrists[i],elbow)[end][:3,:3]
            error=float(np.rad2deg(np.linalg.norm(Rotation.from_matrix(human.T@elbow_r@actual@mount@semantic).as_rotvec())))
        frame_rows.append({'frame':i,'usable':human is not None,'reasons':reasons,'orientation_residual_deg':error})
    e=[r['orientation_residual_deg'] for r in frame_rows if r['usable']]
    audit[side]={'usable_frames':len(e),'median_deg':float(np.median(e)),'max_deg':float(np.max(e)),'frames':frame_rows}
normalized=dict(record)
for key in ('code_sha256','calibration','missing_observations',
            'clearance_finger_adapter_sha256','continuous_clearance_projection'):
    if key in normalized:normalized['inherited_parent_'+key]=normalized.pop(key)
normalized.update(code_sha256=sha(a.candidate/'fitter_snapshot.py'),
    metadata_normalizer_sha256=sha(Path(__file__)),raw_wrist_adapter_sha256=sha(wrist_path),
    calibration='Geometric inferred-left bridge with corrected source-only joint prior; current source orientation measured separately, not guaranteed by geometry',
    missing_observations='Remain missing; independent inferred left wrists/fingers optimized geometrically under original native clock; no new measured observations',
    current_source_orientation_audit=audit,source_orientation_tracking='NOT_ACCEPTED',
    metadata_audit_phase='POST_RUN',retroactive_runtime_guards_added=False,
    current_adapter_pair_manifest='adapter_pair_manifest.json',
    hard_palm_clearance_scope={'first_source_interval':raw_report['window'][0]-1,
                               'last_source_interval':raw_report['window'][-1],
                               'all_replay_substeps_checked_for_hard_buffer':False,
                               'independent_complete_both_hand_audit_required':True},
    task_success='NOT_VALIDATED')
new_fingers=dict(finger_record)
for key in ('code_sha256','provenance','fixed_wrist_adapter_sha256',
            'clearance_projection','candidate_initial_scene_sha256',
            'physical_preload_provenance','source_left_native_references_preserved',
            'source_left_unoptimized_channels_preserved'):
    if key in new_fingers:new_fingers['inherited_parent_'+key]=new_fingers.pop(key)
new_fingers.update(code_sha256=sha(a.candidate/'fitter_snapshot.py'),metadata_normalizer_sha256=sha(Path(__file__)),
                   raw_finger_adapter_sha256=sha(finger_path),physical_success='NOT_VALIDATED',
                   provenance='Completed v82 independently inferred left wrist/finger geometric bridge; original body23 and clocks preserved; right wrists/fingers unchanged; no measured continuous human finger angles created',
                   current_adapter_pair_manifest='adapter_pair_manifest.json',
                   inherited_controller_parameters_scope='Retained authored configuration only; no new physical execution or grasp acceptance',
                   original_source_arrays_and_timestamps_modified=False,
                   inferred_left_parent_references_modified=True)
a.output.mkdir(parents=True,exist_ok=False)
(a.output/'normalizer_snapshot.py').write_bytes(Path(__file__).read_bytes())
(a.output/'wrist_adapter.json').write_text(json.dumps(normalized,indent=2))
(a.output/'finger_adapter.json').write_text(json.dumps(new_fingers,indent=2))
check_w,_=load_adapter(a.output/'wrist_adapter.json',source,digest,607)
check_f,_=load_fingers(a.output/'finger_adapter.json',source,digest,607)
assert check_w==wrists and check_f==fingers
assert all(sha(Path(path))==s for path,s in dependencies.items())
(a.output/'adapter_pair_manifest.json').write_text(json.dumps({
    'source_motion_sha256':digest,'source_clock_sha256':raw_report['original_clock_sha256'],
    'raw_wrist_adapter_sha256':sha(wrist_path),'raw_finger_adapter_sha256':sha(finger_path),
    'current_wrist_adapter':{'file':'wrist_adapter.json','sha256':sha(a.output/'wrist_adapter.json')},
    'current_finger_adapter':{'file':'finger_adapter.json','sha256':sha(a.output/'finger_adapter.json')},
    'numeric_arrays_identical_to_raw_completed_candidate':True,
    'audit_phase':'POST_RUN',
    'metadata_correction_only_no_retroactive_runtime_guards':True,
    'physical_task_success':'NOT_VALIDATED'},indent=2))
(a.output/'report.json').write_text(json.dumps({'number':607,'status':'METADATA_CORRECTED_IDENTICAL_INFERRED_ARRAYS_NOT_TASK_ACCEPTANCE',
    'dependencies':dependencies,'source_arrays_and_clock_modified':False,'inferred_angles_modified':False,
    'audit_phase':'POST_RUN','retroactive_runtime_guards_added':False,
    'post_run_constraints_recomputed':post_run_constraints,
    'normalized_wrist_adapter_sha256':sha(a.output/'wrist_adapter.json'),
    'normalized_finger_adapter_sha256':sha(a.output/'finger_adapter.json'),
    'pair_manifest_sha256':sha(a.output/'adapter_pair_manifest.json'),
    'native_joint_reference_similarity':reference_similarity(source,wrists),
    'orientation_audit':audit,'raw_geometric_report_sha256':sha(a.candidate/'report.json'),
    'independent_complete_both_hand_audit':'REQUIRED','task_success':'NOT_VALIDATED'},indent=2))
print(json.dumps({'number':607,'orientation':{s:{k:v for k,v in d.items() if k!='frames'} for s,d in audit.items()},
                  'inferred_angles_modified':False,'task_success':'NOT_VALIDATED'}),flush=True)
