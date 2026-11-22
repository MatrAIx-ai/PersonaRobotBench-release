"""Audit static source CAD availability/consistency; not scene acceptance.

Use actual mesh points in each rigid part frame. USD aligned conservative
bounds can depend on the captured rotation and must not imply CAD differences.
No original motion arrays, coordinates over time or private user facts emitted.
"""
import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET


def audit(index,baselines,ids):
    import numpy as np
    from pxr import Usd,UsdGeom
    registry={r['number']:r for r in json.loads(Path(index).read_text())['samples']}
    digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    rows=[]
    for number in ids:
        row=registry[number]
        if row['dataset']!='arctic':raise ValueError('This audit covers ARCTIC static assets only')
        name=row['action'].split(' ',1)[1];root=Path(baselines)/str(number)
        scene=root/f'input/motion_player/bundles/arctic_source_{number}/scene.usdc'
        urdf=root/f'data/private/arctic47_authorized_20261019/object_articulations/{name}.urdf'
        tree=ET.parse(urdf).getroot();joint=tree.find('joint')
        stage=Usd.Stage.Open(str(scene));assert stage
        assert UsdGeom.GetStageMetersPerUnit(stage)==1 and UsdGeom.GetStageUpAxis(stage)=='Z'
        cache=UsdGeom.XformCache(Usd.TimeCode(0));parts={}
        for part in ('bottom','top'):
            body=stage.GetPrimAtPath('/World/object/'+part);mesh=UsdGeom.Mesh(stage.GetPrimAtPath(str(body.GetPath())+'/Geometry'))
            points=np.asarray(mesh.GetPointsAttr().Get(),dtype='<f4');counts=np.asarray(mesh.GetFaceVertexCountsAttr().Get(),dtype='<i4');indices=np.asarray(mesh.GetFaceVertexIndicesAttr().Get(),dtype='<i4')
            assert len(points)>0 and len(indices)==int(counts.sum()) and np.isfinite(points).all()
            transform=np.asarray(cache.ComputeRelativeTransform(mesh.GetPrim(),body)[0])
            vertices=points@transform[:3,:3]+transform[3,:3]
            world_linear=np.asarray(cache.GetLocalToWorldTransform(body))[:3,:3]
            parts[part]={'vertex_count':len(points),'face_count':len(counts),
                'mesh_points_sha256':hashlib.sha256(points.tobytes()).hexdigest(),
                'mesh_topology_sha256':hashlib.sha256(counts.tobytes()+indices.tobytes()).hexdigest(),
                'actual_part_local_dimensions_m':np.ptp(vertices,axis=0).tolist(),
                'part_world_linear_singular_values':np.linalg.svd(world_linear,compute_uv=False).tolist(),
                'mesh_to_part_transform_sha256':hashlib.sha256(np.asarray(transform,dtype='<f8').tobytes()).hexdigest()}
        masses={link.get('name'):float(link.find('inertial/mass').get('value')) for link in tree.findall('link')}
        rows.append({'id':number,'family':name,'semantic_action':row['action'],'source_sample_id':row['sample_id'],
            'source_scene_sha256':digest(scene),'urdf_sha256':digest(urdf),'parts':parts,'masses_kg':masses,
            'joint_type':joint.get('type'),'joint_axis':joint.find('axis').get('xyz'),'joint_limit':dict(joint.find('limit').attrib),
            'scope':'Original static CAD available; no complete G1 scene, physical task or persona acceptance implied.'})
    families={}
    for family in sorted({r['family'] for r in rows}):
        members=[r for r in rows if r['family']==family]
        variants={p:{key:len({r['parts'][p][key] for r in members}) for key in ('mesh_points_sha256','mesh_topology_sha256','mesh_to_part_transform_sha256')} for p in ('bottom','top')}
        families[family]={'ids':[r['id'] for r in members],'count':len(members),'urdf_variants':len({r['urdf_sha256'] for r in members}),'part_variants':variants,
            'all_source_parts_unit_scale':all(np.allclose(r['parts'][p]['part_world_linear_singular_values'],[1,1,1],atol=1e-6) for r in members for p in ('bottom','top')),
            'static_assets_identical':len({r['urdf_sha256'] for r in members})==1 and all(v==1 for part in variants.values() for v in part.values())}
    return {'status':'STATIC_SOURCE_ASSET_AUDIT_ONLY','count':len(rows),'ids':list(ids),'families':families,'rows':rows,'motion_arrays_modified':False,'simulator_calls':0,'model_calls':0,
        'warning':'Captured pose and conservative world bounds are excluded from geometry identity. Availability/identity is not physical modeling or success verification.'}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--index',type=Path,required=True);p.add_argument('--source-baselines',type=Path,required=True)
    p.add_argument('--ids',type=int,nargs='+',default=list(range(454,501)));p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    result=audit(a.index,a.source_baselines,a.ids)
    with a.output.open('x',encoding='utf-8') as f:json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps({'count':result['count'],'families':result['families']},indent=2))
