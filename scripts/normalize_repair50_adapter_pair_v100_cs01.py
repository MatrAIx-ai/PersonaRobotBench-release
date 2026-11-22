"""Build clean typed adapter records, retaining exact numeric arrays; no trajectory edit.

Preserves completed raw candidate outputs/snapshots. Exports new opt-in adapters with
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
p.add_argument('--semantic-prior',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
a=p.parse_args()
sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
raw_report=json.loads((a.candidate/'report.json').read_text())
assert raw_report['number']==607
assert not raw_report['status'].startswith('RUNNING')
assert raw_report['rate_valid'] and raw_report['bounds_valid']
source,file,digest=source_for(607)
assert raw_report['source_motion_sha256']==digest
wrist_path=a.candidate/'wrist_adapter.json'
finger_path=a.candidate/'finger_adapter.json'
wrists,record=load_adapter(wrist_path,source,digest,607)
fingers,finger_record=load_fingers(finger_path,source,digest,607)
_,semantic_record=load_adapter(a.semantic_prior,source,digest,607)
dependencies={str(path):sha(path) for path in (file,wrist_path,finger_path,a.semantic_prior,a.candidate/'report.json',a.candidate/'fitter_snapshot.py')}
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
    calibration=semantic_record['semantic_robot_palm_calibration'][side]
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
# Current records use an explicit allowlist. All historical fields stay only
# in named parent snapshots rather than leaking into the new current schema.
common={k:record[k] for k in ('schema','number','observed','source_motion_sha256','original_timestamp_sha256','times_seconds')}
common.update(metadata_audit_phase='POST_RUN',metadata_writer_sha256=sha(Path(__file__)),
    current_adapter_pair_manifest='adapter_pair_manifest.json',original_source_arrays_or_timestamps_modified=False,
    retroactive_runtime_guards_added=False,task_success='NOT_VALIDATED')
normalized={**common,'wrist_positions_rad':record['wrist_positions_rad'],
    'wrist_kinematic_signature':record['wrist_kinematic_signature'],
    'source_orientation_tracking':'NOT_ACCEPTED','current_source_orientation_audit':audit,
    'orientation_mode':'EXPLICIT_GEOMETRIC_ADAPTER_WITH_POST_RUN_SOURCE_DIRECTION_AUDIT',
    'semantic_audit_calibration':semantic_record['semantic_robot_palm_calibration'],
    'semantic_audit_prior_sha256':sha(a.semantic_prior),
    'missing_observations':'Remain missing; all wrist references are explicit inference, not measured human robot angles',
    'numeric_parent_adapter':{'file':'raw_wrist_adapter.json','sha256':sha(wrist_path)},
    'candidate_fit_snapshot':{'file':'raw_fitter_snapshot.py','sha256':sha(a.candidate/'fitter_snapshot.py'),
                              'scope':raw_report['optimization_scope'],'not_claimed_as_generator_of_every_inherited_channel':True}}
finger_keys=('schema','number','observed','source_motion_sha256','original_timestamp_sha256','finger_positions_rad','times_seconds')
new_fingers={k:finger_record[k] for k in finger_keys if k in finger_record}
controller_keys=('finger_drive_preload_rad','dynamic_finger_hands','finger_drive_gain_units','finger_drive_stiffness',
                 'finger_drive_damping','articulated_physical_hand','authored_finger_contact_material')
new_fingers.update({k:finger_record[k] for k in controller_keys if k in finger_record})
new_fingers.update(metadata_audit_phase='POST_RUN',metadata_writer_sha256=sha(Path(__file__)),
    current_adapter_pair_manifest='adapter_pair_manifest.json',
    numeric_parent_adapter={'file':'raw_finger_adapter.json','sha256':sha(finger_path)},
    provenance='Identical explicitly inferred native finger values from raw candidate; no new observations or success reference',
    source_category_provenance='Preserved only in raw parent snapshot; no categorical or continuous observations added',
    controller_parameters_scope='Unchanged authored settings, not hardware calibration or new physical evidence',
    original_source_arrays_or_timestamps_modified=False,physical_success='NOT_VALIDATED')
a.output.mkdir(parents=True,exist_ok=False)
(a.output/'normalizer_snapshot.py').write_bytes(Path(__file__).read_bytes())
for name,path in [('raw_wrist_adapter.json',wrist_path),('raw_finger_adapter.json',finger_path),
                  ('raw_geometric_report.json',a.candidate/'report.json'),('raw_fitter_snapshot.py',a.candidate/'fitter_snapshot.py')]:
    (a.output/name).write_bytes(path.read_bytes())
(a.output/'wrist_adapter.json').write_text(json.dumps(normalized,indent=2))
(a.output/'finger_adapter.json').write_text(json.dumps(new_fingers,indent=2))
check_w,_=load_adapter(a.output/'wrist_adapter.json',source,digest,607)
check_f,_=load_fingers(a.output/'finger_adapter.json',source,digest,607)
assert check_w==wrists and check_f==fingers
assert all(new_fingers.get(k)==finger_record.get(k) for k in controller_keys)
assert all(sha(Path(path))==v for path,v in dependencies.items())
manifest={'number':607,'source_motion_sha256':digest,'original_clock_sha256':record['original_timestamp_sha256'],
    'current_wrist_adapter':{'file':'wrist_adapter.json','sha256':sha(a.output/'wrist_adapter.json')},
    'current_finger_adapter':{'file':'finger_adapter.json','sha256':sha(a.output/'finger_adapter.json')},
    'numeric_arrays_identical_to_completed_raw_candidate':True,'controller_parameters_identical':True,
    'audit_phase':'POST_RUN','retroactive_runtime_guards_added':False,'task_success':'NOT_VALIDATED'}
(a.output/'adapter_pair_manifest.json').write_text(json.dumps(manifest,indent=2))
report={'number':607,'status':'CLEAN_TYPED_METADATA_IDENTICAL_REFERENCES_NOT_TASK_ACCEPTANCE',
    'dependencies':dependencies,'audit_phase':'POST_RUN','retroactive_runtime_guards_added':False,
    'inferred_angles_modified':False,'controller_parameters_modified':False,'post_run_constraints_recomputed':post_run_constraints,
    'source_arrays_or_timestamps_modified':False,'orientation_audit':audit,
    'native_joint_reference_similarity':reference_similarity(source,wrists),
    'raw_optimizer_geometry_claim':{'source_file':'raw_geometric_report.json','sha256':sha(a.candidate/'report.json'),
                                  'status':raw_report['status'],'scope':raw_report['audit_scope'],
                                  'overlap_steps':raw_report['overlap_step_count'],'total_steps':raw_report['substeps_audited'],
                                  'independently_recomputed_by_this_normalizer':False},
    'normalized_wrist_adapter_sha256':sha(a.output/'wrist_adapter.json'),
    'normalized_finger_adapter_sha256':sha(a.output/'finger_adapter.json'),
    'pair_manifest_sha256':sha(a.output/'adapter_pair_manifest.json'),
    'physical_success':'NOT_VALIDATED','source_orientation_tracking':'NOT_ACCEPTED'}
(a.output/'report.json').write_text(json.dumps(report,indent=2))
print(json.dumps({k:v for k,v in report.items() if k not in ('dependencies','orientation_audit')},indent=2),flush=True)
