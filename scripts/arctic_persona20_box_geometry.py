"""Bounded CPU search of source406's measured BASE bevel/underside pinch.

Original raw baseline and source geometry are unchanged. The output is private
engineering evidence, never human reference motion or native qualification.
"""
import argparse
import gzip
import json
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull
from pxr import Usd
import arctic_persona_pilot as common
import arctic_g1_kinematics as ik
import arctic_grasp_physx as native
import arctic_native_pad_fit as pads


def search(candidate,episode,out):
    out.mkdir(parents=True,exist_ok=False)
    model,spec=ik.load_candidate(candidate)
    common.require(spec['number']==406,'This bounded search is exact406 only')
    verification=json.loads((episode/'verification.json').read_text())
    trace=episode/'trace.jsonl.gz'
    common.require(common.sha(trace)==verification['trace_sha256'] and verification['physical_execution_completed'] and verification['model_calls']==0,'Baseline is not a complete original zero-model execution')
    measured=None
    with gzip.open(trace,'rt') as stream:
        for line in stream:
            row=json.loads(line)
            if row['phase']=='initial_settle':measured=row
    common.require(measured and measured['contact_measurements_valid'] and not any(measured['object_sleep_states'].values()),'No valid awake measured baseline')
    # Explicit lossless schema adapter for the older CPU author interface.
    bodies=spec['object_bodies'];poses={b:{'position_m':measured['bodies'][b]['position_m'],'orientation_wxyz':measured['bodies'][b]['quaternion_wxyz']} for b in bodies}
    bootstrap={'time_s':measured['t'],'body_paths':bodies,'body_positions_m':[poses[b]['position_m'] for b in bodies],
               'body_quaternions_wxyz':[poses[b]['orientation_wxyz'] for b in bodies]}
    common.write(out/'measured_bootstrap_schema_adapter.jsonl',bootstrap)
    stage=Usd.Stage.Open(str(candidate/spec['scene']))
    geometry=native.owned_collision_vertices(stage,stage.GetPrimAtPath('/World/Object'),bodies)
    transform=ik.pose_matrix(**poses[bodies[0]])
    vertices=np.asarray(geometry[bodies[0]])@transform[:3,:3].T+transform[:3,3]
    hull=ConvexHull(vertices);tri=vertices[hull.simplices]
    centroids=tri.mean(1);normals=hull.equations[:,:3]
    areas=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)/2
    # Fixed source geometry rule: upper front bevel whose opposite underside
    # produces the unchanged >=120 degree force opposition geometry.
    eligible=np.flatnonzero((centroids[:,0]>vertices[:,0].max()-.020)&(normals[:,2]>.50)&(normals[:,0]>.15))
    order=sorted(eligible,key=lambda i:(-areas[i],int(i)))[:8]
    features=pads.native_pad_features(stage,spec);results=[]
    for i in order:
        point=centroids[i];bottom=np.flatnonzero(normals[:,2]<-.50)
        # Solve the actual convex-polytope lower boundary at this x/y.
        z=-(hull.equations[bottom,0]*point[0]+hull.equations[bottom,1]*point[1]+hull.equations[bottom,3])/normals[bottom,2]
        j=int(bottom[np.argmax(z)]);under=np.array([point[0],point[1],float(z.max())])
        if np.max(normals@under+hull.equations[:,3])>1e-7 or normals[i]@normals[j]>-.5:continue
        pair={'points':[point.tolist(),under.tolist()],'normals':[normals[i].tolist(),normals[j].tolist()]}
        fit=pads.fit_native_pad_pair(model,spec,features,pair['points'],pair['normals'],max_nfev=220,
                                     position_tolerance_m=.0002,normal_tolerance_rad=.025)
        results.append({'features':features,'pair':pair,'fit':fit,'facet_index':int(i),'underside_facet':j,'facet_area_m2':float(areas[i])})
    evidence={'status':'CPU_ONLY_MEASURED_BASELINE_NATIVE_PAD_SEARCH','source':406,'source_id':spec['source']['source_sample']['sample_id'],
        'original_trace':common.artifact(trace),'original_verification':common.artifact(episode/'verification.json'),
        'measured_t':measured['t'],'bootstrap_schema_adapter':common.artifact(out/'measured_bootstrap_schema_adapter.jsonl'),
        'original_measured_body_values_copied_exactly':True,'front_bevel_eligible_facets':len(eligible),'bounded_fit_count':len(results),
        'selected_rule':'Largest area first, maximum8 front upper bevels xwithin20mm of+Xedge; actual lower hull projection; fixed native pad tolerances',
        'native_qualification':False,'model_calls':0,'new_simulations':0,'source_arrays_or_native_limits_changed':False,
        'inputs':[common.artifact(p) for p in (Path(__file__),Path(pads.__file__),Path(ik.__file__),Path(native.__file__))]}
    common.write(out/'search_evidence.json',evidence)
    common.write(out/'geometry.json',{'schema_version':'arctic.native_box_base_edge_geometry/1','number':406,'source_sha256':spec['source']['source_sha256'],
        'source_candidate':common.artifact(candidate/'g1_candidate.json'),'source_scene':common.artifact(candidate/spec['scene']),
        'measured_raw_trace':common.artifact(out/'measured_bootstrap_schema_adapter.jsonl'),'original_measured_raw_trace':common.artifact(trace),
        'search_evidence':common.artifact(out/'search_evidence.json'),'measured_t':measured['t'],'measured_body_poses':poses,'results':results,
        'scope':'CPU prospective BASE-edge pinch using exact measured original406 baseline. Derived bootstrap schema is not a new simulation. No force/contact/whole-hand collision success inferred.'})
    print(json.dumps({'fits':len(results),'successes':sum(r['fit']['success'] for r in results),'results':[(r['fit']['position_error_max_m'],r['fit']['normal_error_max_rad']) for r in results]}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--candidate',type=Path,required=True);p.add_argument('--episode',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();search(a.candidate.resolve(),a.episode.resolve(),a.out.resolve())
