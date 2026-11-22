"""Measured grasp diagnostics and a static receiving-cup proposal; no control."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

p=argparse.ArgumentParser();p.add_argument('--scenes',type=Path,required=True);p.add_argument('--validation',type=Path,required=True);a=p.parse_args();results=[]
for row in json.loads((a.scenes/'scene_index.json').read_text()):
    number=row['number'];folder=a.validation/row.get('case_id',str(number))
    if not (folder/'water_trace.npz').exists() or not (folder/'validation.json').exists():continue
    case=json.loads((Path(row['scene']).parent/'case.json').read_text());report=json.loads((folder/'validation.json').read_text());z=np.load(case['motion_path']);trace=np.load(folder/'water_trace.npz')
    native_times=z['target_times_seconds'];indices=np.searchsorted(native_times,trace['time']);assert np.array_equal(native_times[indices],trace['time'])
    hand=Rotation.from_quat(z['right_quaternions_wxyz'][indices,0][:,[1,2,3,0]]);relative=hand*hand[0].inv();root=z['right_positions_m'][indices,0]
    pos=trace['pitcher_position'];quat=trace['pitcher_quaternion_wxyz'];rot=Rotation.from_quat(quat[:,[1,2,3,0]])
    expected=np.tile(pos[0],(len(root),1)) if report.get('no_action_control') else root+relative.apply(np.tile(pos[0]-root[0],(len(root),1)));error=np.linalg.norm(pos-expected,axis=-1)
    expected_rotation=Rotation.from_quat(np.tile(quat[0,[1,2,3,0]],(len(root),1))) if report.get('no_action_control') else relative*rot[0]
    rotation_error=np.rad2deg((expected_rotation.inv()*rot).magnitude())
    tilt=np.rad2deg(np.arccos(np.clip(rot.as_matrix()[:,2,2],-1,1)))
    contacts=json.loads((folder/'contact_trace.json').read_text());forces=np.array([f['hand_contact_force_N'][0] for f in contacts['frames']])
    plane=case['initial_cup_position'][2]+case['water_measurement']['vessels']['receiving_cup']['rim_z_m']
    from pour_water_scoring import vessel_masks
    particles=trace['particle_positions'];outside=np.array([~vessel_masks(x,p,q,case['water_measurement']['vessels']['pitcher']) for x,p,q in zip(particles,pos,quat)]);crossings=[];ids=[]
    for ident in ([] if report.get('early_grasp_drop') else range(particles.shape[1])):
        pts=particles[:,ident];idx=np.where((pts[:-1,2]>=plane)&(pts[1:,2]<plane)&outside[1:,ident])[0]
        if not len(idx):continue
        i=idx[0];weight=(plane-pts[i,2])/(pts[i+1,2]-pts[i,2]);crossings.append(pts[i,:2]+weight*(pts[i+1,:2]-pts[i,:2]));ids.append(ident)
    coverage=None
    if crossings:
        points=np.asarray(crossings);radius=case['water_measurement']['vessels']['receiving_cup']['inner_apothem_m']-.004
        candidates=np.r_[points,np.median(points,axis=0)[None]];counts=(np.linalg.norm(candidates[:,None,:]-points[None,:,:],axis=-1)<=radius).sum(axis=1);best=int(np.argmax(counts))
        coverage={'proposal_xy_m':candidates[best].tolist(),'crossing_count':len(points),'best_circle_count':int(counts[best]),'best_circle_volume_ml':float(counts[best]*case['water_measurement']['particle_volume_ml']),'circle_radius_m':radius,
                  'scope':'Offline approximate plane-crossing bound; must re-simulate relocated dynamic cup; no success inferred.'}
    separate={name:float(np.mean([f.get('hand_contact_by_actor_N',{}).get(name,[0])[0]>.05 for f in contacts['frames']])) for name in ['left','right']} if contacts['frames'] and 'hand_contact_by_actor_N' in contacts['frames'][0] else None
    result={'number':number,'case_id':row.get('case_id',str(number)),'full_source_clip_completed':report.get('full_source_clip_completed',not report.get('early_grasp_drop',False)),'no_action_control':report.get('no_action_control',False),'hand_contact_fraction':float(np.mean(forces>.05)),'hand_contact_fraction_by_actor':separate,'contact_force_median_N':float(np.median(forces)),'contact_force_p95_N':float(np.percentile(forces,95)),'peak_force_N':float(forces.max()),
            'grasp_position_error_median_m':float(np.median(error)),'grasp_position_error_max_m':float(error.max()),'grasp_rotation_error_median_deg':float(np.median(rotation_error)),'grasp_rotation_error_max_deg':float(rotation_error.max()),'pitcher_tilt_max_deg':float(tilt.max()),'pitcher_final_position':pos[-1].tolist(),
            'object_result':report.get('object_condition_diagnostic'),'cup_placement_proposal':coverage}
    result['cup_displacement_max_m']=float(np.linalg.norm(trace['cup_position']-trace['cup_position'][0],axis=1).max())
    result['cup_final_position']=trace['cup_position'][-1].tolist()
    result['cup_hand_contacts']=[{'t':f['t'],'by_actor_N':f.get('hand_contact_by_actor_N')} for f in contacts['frames'] if f['hand_contact_force_N'][1]>1][:12]
    (folder/'grasp_analysis.json').write_text(json.dumps(result,indent=2));results.append(result);print(number,json.dumps({k:v for k,v in result.items() if k!='object_result'}),flush=True)
(a.validation/'grasp_analysis.json').write_text(json.dumps(results,indent=2))
