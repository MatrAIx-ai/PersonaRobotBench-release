"""Read every saved406 positive frame to localize missing opposing contact."""
import argparse
import gzip
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
import arctic_persona_pilot as common
import arctic_g1_kinematics as ik


def pose(row):
    return ik.pose_matrix(position_m=row['position_m'], orientation_wxyz=row['quaternion_wxyz'])


def summarize(values):
    a=np.asarray(values,float)
    return {'min':float(a.min()),'median':float(np.median(a)),'max':float(a.max())}


def raw_forward(model, q, body):
    """Evaluate saved raw coordinates without clamping or admitting a command.

    Native interpolation can serialize a joint one ULP beyond a bound. Keep
    and report every excursion; the normal IK/command validator is unchanged.
    """
    common.require(set(q)==set(model.limits) and np.isfinite(list(q.values())).all(),'Malformed raw joint coordinates')
    result=model.world_from_base.copy()
    for joint,forward in model.paths[body]:
        motion=np.eye(4)
        if joint['kind']=='revolute':motion[:3,:3]=Rotation.from_rotvec(ik.AXES[joint['axis']]*q[joint['name']]).as_matrix()
        transform=joint['frame0']@motion@joint['frame1_inverse']
        result=result@(transform if forward else np.linalg.inv(transform))
    return result


def diagnose(candidate, episode, geometry, fit_path, out):
    out.mkdir(parents=True,exist_ok=False)
    spec=json.loads((candidate/'g1_candidate.json').read_text());v=json.loads((episode/'verification.json').read_text())
    common.require(spec['number']==v['number']==406 and v['mode']=='positive' and v['physical_execution_completed'],'Exact completed406 positive required')
    trace=episode/'trace.jsonl.gz';common.require(common.sha(trace)==v['trace_sha256'],'Historical trace differs before read')
    g=json.loads(geometry.read_text());fit=json.loads(fit_path.read_text())['results'][0]
    model,_=ik.load_candidate(candidate);body=spec['object_bodies'][0]
    baseline=ik.pose_matrix(**g['measured_body_poses'][body]);inverse=np.linalg.inv(baseline)
    points=[(inverse@np.r_[p,1])[:3] for p in fit['pair']['points']]
    normals=[inverse[:3,:3]@n for n in fit['pair']['normals']]
    rows=[];joint_errors={};contact_peaks={};command_excursions={}
    with gzip.open(trace,'rt') as stream:
        for line in stream:
            raw=json.loads(line)
            common.require(raw['contact_measurements_valid'] and not any(raw['object_sleep_states'].values()),'Retain invalid/sleeping contact input as an error')
            command=dict(zip(raw['joint_names'],raw['joint_targets_rad']));measured=dict(zip(raw['joint_names'],raw['joint_positions']))
            obj=pose(raw['bodies'][body]);features={}
            for j,feature in enumerate(fit['features']):
                actual=pose(raw['bodies'][feature['body']]);desired=raw_forward(model,command,feature['body'])
                local=np.r_[feature['point_body_m'],1.];actual_point=(actual@local)[:3];command_point=(desired@local)[:3]
                surface=(obj@np.r_[points[j],1.])[:3];normal=obj[:3,:3]@normals[j]
                patch=raw['selected_contact_patch' if j==0 else 'thumb_contact_patch']
                features[feature['link']]={'actual_surface_gap_m':float((actual_point-surface)@normal),
                    'command_surface_gap_m':float((command_point-surface)@normal),
                    'actual_minus_command_normal_m':float((actual_point-command_point)@normal),
                    'actual_minus_command_distance_m':float(np.linalg.norm(actual_point-command_point)),
                    'normal_force_N':patch['normal_force_N'], 'reported_contact_count':patch['count'],
                    'reported_separations_m':patch['separations_m']}
            errors={n:float(measured[n]-command[n]) for n in measured}
            for n,value in command.items():
                lo,hi=model.limits[n];excursion=max(lo-value,value-hi,0.)
                if excursion:command_excursions[n]=max(command_excursions.get(n,0.),excursion)
            for n,e in errors.items():joint_errors[n]=max(joint_errors.get(n,0.),abs(e))
            for object_body,patches in raw['explicit_hand_body_other_part_contact_patches'].items():
                for hand,patch in patches.items():
                    key=object_body+' | '+hand
                    contact_peaks[key]=max(contact_peaks.get(key,0.),patch['normal_force_N'])
            rows.append({'t':raw['t'],'phase':raw['phase'],'features':features,
                'object_base_position_m':raw['bodies'][body]['position_m'],'object_hinge_rad':raw['passive_object_joint_positions_rad'],
                'joint_errors_rad':{n:e for n,e in errors.items() if n.startswith(('right_shoulder','right_elbow','right_wrist','right_thumb','right_middle'))}})
    common.require(len(rows)==v['trace_frames'] and common.sha(trace)==v['trace_sha256'],'Full raw input changed or rows omitted')
    tail=rows[-v['final_tail_rows']:];summary={}
    for feature in fit['features']:
        key=feature['link'];metrics={}
        for field in ['actual_surface_gap_m','command_surface_gap_m','actual_minus_command_normal_m','actual_minus_command_distance_m','normal_force_N']:
            metrics[field]=summarize([r['features'][key][field] for r in tail])
        metrics['reported_contact_separation_m']=summarize([x for r in tail for x in r['features'][key]['reported_separations_m']])
        summary[key]=metrics
    common.write(out/'measured_diagnostics.json',{'schema':'arctic.persona20.box_contact_diagnosis/1','source':406,
        'original_task_outcome':v['strict_task_outcome'],'original_physical_quality':v['physical_quality'],
        'input_rows':len(rows),'dropped_rows':0,'fixed_original_tail_rows':len(tail),'tail_feature_diagnostics':summary,
        'whole_episode_joint_tracking_error_max_rad':joint_errors,'observed_other_pair_force_peaks_N':{k:v for k,v in contact_peaks.items() if v>0},
        'saved_command_bound_excursions_rad':command_excursions,'raw_command_values_clamped_or_modified':False,
        'rows':rows,'inputs':[common.artifact(p) for p in [candidate/'g1_candidate.json',episode/'verification.json',trace,geometry,fit_path,Path(__file__),Path(ik.__file__)]],
        'feature_gap_scope':'Signed distance of declared input-mesh pad support feature from moving original target facet; not cooked collision distance. Raw actual native separations/forces retained independently.',
        'criteria_modified':False,'new_model_calls':0,'new_simulations':0})
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ['candidate','episode','geometry','fit','out']:p.add_argument('--'+arg,type=Path,required=True)
    a=p.parse_args();diagnose(a.candidate.resolve(),a.episode.resolve(),a.geometry.resolve(),a.fit.resolve(),a.out.resolve())
