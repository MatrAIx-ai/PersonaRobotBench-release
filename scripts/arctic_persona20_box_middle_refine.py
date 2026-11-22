"""One measured-geometry refinement: lower bevel point, retract unused fingers."""
import argparse
import copy
import json
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull
from pxr import Usd
import arctic_persona_pilot as common
import arctic_g1_kinematics as ik
import arctic_grasp_physx as native
import arctic_persona20_box_middle as middle
import arctic_persona20_box_hand_screen as screen


def refine(geometry,previous,out):
    g=json.loads(geometry.read_text());old=json.loads(previous.read_text())
    for ref in old['inputs']:common.verify(ref)
    candidate=Path(common.verify(g['source_candidate'])).parent;model,spec=ik.load_candidate(candidate)
    stage=Usd.Stage.Open(str(candidate/spec['scene']));bottom=spec['object_bodies'][0]
    transform=ik.pose_matrix(**g['measured_body_poses'][bottom]);vertices=np.asarray(native.owned_collision_vertices(stage,stage.GetPrimAtPath('/World/Object'),spec['object_bodies'])[bottom])
    vertices=vertices@transform[:3,:3].T+transform[:3,3];h=ConvexHull(vertices)
    row=next(r for r in old['results'] if r['fit']['success']);tri=vertices[h.simplices[row['facet_index']]]
    point=.15*tri.mean(0)+.85*tri[np.argmin(tri[:,2])]
    bottom_facets=np.flatnonzero(h.equations[:,2]<-.5);normals=h.equations[:,:3]
    # The top bevel overhangs the bottom footprint. Put the thumb8mm inward
    # on the actual underside, then independently validate all hull planes.
    xy=point[:2].copy();xy[0]-=.008
    zs=-(h.equations[bottom_facets,0]*xy[0]+h.equations[bottom_facets,1]*xy[1]+h.equations[bottom_facets,3])/normals[bottom_facets,2]
    j=int(bottom_facets[np.argmax(zs)]);under=np.array([xy[0],xy[1],zs.max()])
    common.require(np.max(normals@under+h.equations[:,3])<1e-7,'Projected underside outside original hull')
    pair={'points':[point.tolist(),under.tolist()],'normals':[normals[row['facet_index']].tolist(),normals[j].tolist()]}
    seed=copy.deepcopy(row['fit']['hand_joint_targets_rad'])
    for finger in ('index','ring','pinky'):
        seed[f'right_{finger}_MCP_FE']=1.3;seed[f'right_{finger}_PIP']=1.2;seed[f'right_{finger}_DIP']=.7
    result=middle.middle_pair_fit(model,spec,row['features'],pair['points'],pair['normals'],seed=seed,max_nfev=450,position_tolerance_m=.0002,normal_tolerance_rad=.025)
    out.mkdir(parents=True,exist_ok=False)
    value={'schema':'arctic.persona20.middle_thumb_cpu_fit/1','source':406,'status':'CPU_ONLY_NOT_NATIVE_QUALIFIED',
        'selected_contact_link':'right_middle_elastomer','opposing_contact_link':'right_thumb_elastomer',
        'original_task_target_unassigned':True,'original_native_limits_materials_and_checker_thresholds_unchanged':True,
        'inputs':[common.artifact(p) for p in (geometry,previous,Path(__file__),Path(middle.__file__))],
        'native_simulations':0,'model_calls':0,'geometric_reason':'Prior skin/backing hit lid at upper bevel and unused ring/pinky extended into box. Shift point within the same actual facet toward its lowest vertex, keeping15%centroid inset; thumb8mm inward on hull-validated underside; explicitly retract only unused fingers. No source/physics/checker edit.',
        'results':[{'pair':pair,'features':row['features'],'facet_index':row['facet_index'],'underside_facet':j,'fit':result}]}
    common.write(out/'cpu_fit.json',value)
    if result['success']:screen.screen(geometry,out/'cpu_fit.json',out/'whole_hand_input_screen.json')
    print(json.dumps({'success':result['success'],'position_error_m':result['position_error_max_m'],'normal_error_rad':result['normal_error_max_rad']}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--geometry',type=Path,required=True);p.add_argument('--previous',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();refine(a.geometry.resolve(),a.previous.resolve(),a.out.resolve())
