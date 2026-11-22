"""Localize saved406 force-direction failure without changing measurements."""
import argparse
import gzip
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import ConvexHull
from pxr import Usd
import arctic_persona_pilot as common
import arctic_g1_kinematics as ik
import arctic_grasp_physx as native
from arctic_persona20_box_measured import pose, raw_forward, summarize


def angle(a,b):
    return float(np.arccos(np.clip(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)),-1,1)))


def audit(candidate, episode, geometry, fit_path, out):
    common.require(not out.exists(),'Fresh read-only diagnostic required')
    model,spec=ik.load_candidate(candidate)
    verification=json.loads((episode/'verification.json').read_text())
    common.require(spec['number']==verification['number']==406 and verification['mode']=='positive'
        and verification['physical_execution_completed'] and verification['model_calls']==0,
        'Exact completed zero-model406 control required')
    raw_path=episode/'trace.jsonl.gz'
    common.require(common.sha(raw_path)==verification['trace_sha256'],'Raw source changed before read')
    with gzip.open(raw_path,'rt') as stream:frames=[json.loads(line) for line in stream]
    common.require(len(frames)==verification['trace_frames'] and
        all(f['contact_measurements_valid'] and not any(f['object_sleep_states'].values()) for f in frames),
        'Invalid/sleeping/missing rows retained as error')
    initial=next(f for f in reversed(frames) if f['phase']=='initial_settle')
    tail=frames[-verification['final_tail_rows']:]
    feature_spec=json.loads(fit_path.read_text())['results'][0]
    geometry_value=json.loads(geometry.read_text());body=spec['object_bodies'][0]
    reference=ik.pose_matrix(**geometry_value['measured_body_poses'][body])
    local_normals=[reference[:3,:3].T@np.asarray(n) for n in feature_spec['pair']['normals']]
    stage=Usd.Stage.Open(str(candidate/spec['scene']))
    vertices=native.owned_collision_vertices(stage,stage.GetPrimAtPath('/World/Object'),spec['object_bodies'])[body]
    hull=ConvexHull(vertices)
    palms=[p for p in tail[-1]['bodies'] if p.endswith('/right_hand_C_MC')]
    common.require(len(palms)==1,'One measured actual palm required')
    metrics={};last_details={}
    for index,feature in enumerate(feature_spec['features']):
        name=feature['link'];rows=[]
        for frame in tail:
            q=dict(zip(frame['joint_names'],frame['joint_targets_rad']))
            commanded=raw_forward(model,q,feature['body']);actual=pose(frame['bodies'][feature['body']])
            obj=pose(frame['bodies'][body]);local=np.r_[feature['point_body_m'],1.]
            error=((actual-commanded)@local)[:3]
            intended=obj[:3,:3]@local_normals[index]
            pad_normal=actual[:3,:3]@feature['outward_normal_body']
            patch=frame['selected_contact_patch' if index==0 else 'thumb_contact_patch']
            vector=np.asarray(patch['force_vector_N']);common.require(np.linalg.norm(vector)>0,'No loaded contact direction')
            measured_normal=-vector/np.linalg.norm(vector)
            points=(np.asarray(patch['points'])-obj[:3,3])@obj[:3,:3]
            planes=points@hull.equations[:,:3].T+hull.equations[:,3]
            rows.append({'normal_force_N':patch['normal_force_N'],
                'feature_command_to_actual_distance_m':float(np.linalg.norm(error)),
                'measured_force_vs_intended_facet_angle_rad':angle(measured_normal,intended),
                'actual_pad_vs_intended_facet_angle_rad':angle(-pad_normal,intended),
                'feature_command_to_actual_vector_m':error.tolist()})
            last_details[name]={'raw_contact_patch':patch,
                'actual_pad_outward_normal_world':pad_normal.tolist(),
                'intended_object_facet_normal_world':intended.tolist(),
                'actual_feature_world_m':(actual@local)[:3].tolist(),
                'commanded_feature_world_m':(commanded@local)[:3].tolist(),
                'raw_contact_points_object_frame_m':points.tolist(),
                'input_hull_signed_boundary_gap_each_contact_m':planes.max(axis=1).tolist(),
                'nearest_input_hull_facets_each_contact':[[{'facet':int(i),'signed_plane_gap_m':float(d[i])}
                    for i in np.argsort(abs(d))[:5]] for d in planes]}
        metrics[name]={key:summarize([r[key] for r in rows]) for key in rows[0]
                       if key!='feature_command_to_actual_vector_m'}
        metrics[name]['feature_command_to_actual_vector_median_m']=np.median(
            [r['feature_command_to_actual_vector_m'] for r in rows],axis=0).tolist()
    first=pose(initial['bodies'][body]);last=pose(tail[-1]['bodies'][body])
    result={'schema':'arctic.persona20.saved_contact_direction_diagnostic/1','source':406,
        'original_task':verification['strict_task_outcome'],'original_physical_quality':verification['physical_quality'],
        'input_frames':len(frames),'dropped_frames':0,'original_final_tail_rows':len(tail),
        'tail_metrics':metrics,'last_frame_geometry':last_details,
        'object_initial_settle_to_final_translation_m':(last[:3,3]-first[:3,3]).tolist(),
        'object_initial_settle_to_final_rotation_vector_rad':Rotation.from_matrix(last[:3,:3]@first[:3,:3].T).as_rotvec().tolist(),
        'scope':'Input hull and actual force directions are separately measured. Multi-facet edge proximity is diagnostic; cooked representation is not inferred from input geometry. Fixed original tail only, no outcome-selected frames.',
        'criteria_modified':False,'new_model_calls':0,'new_simulations':0,
        'inputs':[common.artifact(p) for p in (candidate/'g1_candidate.json',candidate/spec['scene'],
            episode/'verification.json',raw_path,geometry,fit_path,Path(__file__),Path(ik.__file__),Path(native.__file__))]}
    common.require(common.sha(raw_path)==verification['trace_sha256'],'Raw source changed after read')
    common.write(out,result)
    print(json.dumps({'output':str(out),'sha256':common.sha(out),'tail_metrics':metrics}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('candidate','episode','geometry','fit','out'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();audit(a.candidate.resolve(),a.episode.resolve(),a.geometry.resolve(),a.fit.resolve(),a.out.resolve())
