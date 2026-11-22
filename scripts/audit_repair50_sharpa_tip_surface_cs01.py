"""Check fixed retarget tip sites against authored visual/collision surfaces.

Read-only geometry diagnosis; no inference of contact force or task success.
"""
from pathlib import Path
import argparse,json,hashlib,xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import ConvexHull
from scipy.optimize import minimize
from pxr import Usd,UsdGeom,UsdPhysics

p=argparse.ArgumentParser();source_group=p.add_mutually_exclusive_group(required=True)
source_group.add_argument('--packet',type=Path)
source_group.add_argument('--bundle',type=Path)
p.add_argument('--geometry-only',action='store_true',help='Static asset geometry only; does not verify archived virtual-site FK')
p.add_argument('--reference-measurement-report',type=Path,help='Required with --bundle: independently bind URDF hashes to an existing physical measurement')
p.add_argument('--source-assets',type=Path,required=True,help='Pinned source assets including Sharpa MJCF virtual tip sites')
p.add_argument('--output',type=Path,required=True);a=p.parse_args();assert not a.output.exists()
if a.bundle:
    assert a.geometry_only and a.reference_measurement_report
    bundle=a.bundle
else:
    bundle,=(a.packet/'input/motion_player/bundles').iterdir()
meta=json.loads((bundle/'sample.json').read_text());stage=Usd.Stage.Open(str(bundle/'scene.usdc'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
data=None
if not a.geometry_only:
    import pyarrow.parquet as pq
    relocation=json.loads((a.packet/'source_inputs/relocation.json').read_text())
    processed=a.packet/'source_inputs/processed.parquet'
    expected=next(item for item in relocation['files'].values() if item['relative_path']=='source_inputs/processed.parquet')
    assert sha(processed)==expected['sha256']
    data=pq.ParquetFile(processed).read(columns=['left_robot_frame_names','right_robot_frame_names','robot_left_frames','robot_right_frames']).to_pylist()[0]
measurement=json.loads(a.reference_measurement_report.read_text()) if a.reference_measurement_report else None
def signed_distance(point,vertices):
    hull=ConvexHull(vertices);planes=hull.equations;value=planes[:,:3]@point+planes[:,3]
    if value.max()<=0:return float(value.max())
    fit=minimize(lambda x:float(np.sum((x-point)**2)),vertices.mean(0),jac=lambda x:2*(x-point),
        constraints=[dict(type='ineq',fun=lambda x:-(planes[:,:3]@x+planes[:,3]),jac=lambda x:-planes[:,:3])],
        method='SLSQP',options=dict(ftol=1e-14,maxiter=200))
    assert fit.success,fit.message
    assert np.max(planes[:,:3]@fit.x+planes[:,3])<=1e-9,'Closest point is not feasible'
    distance=float(np.linalg.norm(fit.x-point))
    assert distance>=float(value.max())-1e-9,'Euclidean distance contradicts supporting-plane lower bound'
    return distance
rows=[]
for side in ('left','right'):
    urdf=a.source_assets/f'urdfs/sharpawave/{side}_sharpa_wave.urdf'
    if measurement:
        expected={r['urdf_sha256'] for r in measurement['source_finger_actuation']['urdf_masses'] if r['body'].startswith('/World/'+side+'/')}
        assert expected=={sha(urdf)},'URDF differs from the measured physical model'
    known=meta['actor_prim_paths'][side]
    xml=a.source_assets/f'xmls/sharpawave/{side}_sharpawave.xml'
    tree=ET.parse(xml).getroot();parents={child:parent for parent in tree.iter() for child in parent}
    if data:
        frame_names=data[side+'_robot_frame_names'];source=np.asarray(data['robot_'+side+'_frames'])
    for finger in ('thumb','index','middle','ring','pinky'):
        name=side+'_'+finger+'_tip_site'
        site=tree.find(f".//site[@name='{name}']");assert site is not None
        body=parents[site];assert body.tag=='body'
        owner=body.get('name');assert owner in known,'Review MJCF/URDF body correspondence explicitly'
        point=np.fromstring(site.get('pos','0 0 0'),sep=' ')
        site_fk_error=None
        if data:
            pose=source[:,frame_names.index(owner)];site_position=source[:,frame_names.index(name),:3]
            reconstructed=Rotation.from_quat(pose[:,[4,5,6,3]]).apply(point)+pose[:,:3]
            site_fk_error=float(np.max(np.linalg.norm(reconstructed-site_position,axis=1)))
            assert site_fk_error<1e-6,'Virtual-site frame does not match archived source frames'
        distances={'visual':[],'collision':[]}
        for prim in Usd.PrimRange(stage.GetPrimAtPath(known[owner])):
            if not prim.IsA(UsdGeom.Mesh):continue
            kind='collision' if prim.HasAPI(UsdPhysics.CollisionAPI) else 'visual'
            assert not UsdGeom.Xformable(prim).GetOrderedXformOps(),'Review transformed mesh explicitly'
            vertices=np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(),float)
            distances[kind].append(signed_distance(point,vertices))
        assert distances['collision'] and distances['visual']
        rows.append(dict(side=side,finger=finger,site_name=name,owner=owner,site_owner_local_m=point.tolist(),
            minimum_collision_signed_hull_gap_m=min(distances['collision']),
            minimum_visual_signed_hull_gap_m=min(distances['visual']),urdf_sha256=sha(urdf),
            virtual_site_source_xml_sha256=sha(xml),virtual_site_all_frame_fk_error_m=site_fk_error))
number=int(bundle.name.rsplit('_',1)[-1]);assert 454<=number<=500
report=dict(schema='sharpa_retarget_tip_surface_diagnostic_v1',number=number,sample_id=meta['sample_id'],samples=rows,
    mode='STATIC_ASSET_GEOMETRY_ONLY_NO_ARCHIVED_SITE_FK_VERIFICATION' if a.geometry_only else 'GEOMETRY_AND_ALL_ARCHIVED_SITE_FK',
    audit_script_sha256=sha(Path(__file__)),native_scene_sha256=sha(bundle/'scene.usdc'),metadata_sha256=sha(bundle/'sample.json'),
    approximation='Signed convex-hull distance to each owner-local mesh, positive outside; visual hull is not an exact concave surface',
    limitations=['Static asset geometry is not an observed physical contact',
        'Contact/rest offsets and solver-cooked shapes are outside this audit',
        'Geometry-only mode does not check archived virtual-site FK or source-motion tracking'],
    source_motion_or_scene_modified=False,task_success=False)
with a.output.open('x') as f:json.dump(report,f,indent=2)
print(json.dumps(report))
