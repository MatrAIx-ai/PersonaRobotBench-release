"""Explicit authored floor restitution-pair variant;not measured source data.

Clone the existing floor physics material,retaining all coefficients. Only its
restitution combine mode becomes max;standard ball/hoop and criteria stay fixed.
Original source scene and default interfaces are never replaced.
"""
import argparse,hashlib,json,shutil
from pathlib import Path
try:
    from .translate_v2d_policy_object import same_layer_content
    from .v2d_sports_policy_checker import contract_for
except ImportError:
    from translate_v2d_policy_object import same_layer_content
    from v2d_sports_policy_checker import contract_for


def adapt(scene,output,clip_id):
    from pxr import Sdf,Usd,UsdShade,UsdPhysics,UsdGeom
    scene=Path(scene).resolve(strict=True);output=Path(output).resolve();sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    build=json.loads(scene.with_name('build.json').read_text());criteria=scene.with_name('object_success.json')
    if build.get('schema')!='b07_mobile_g1_sports_scene.v1' or build['output_scene_sha256']!=sha(scene) or build['criteria_sha256']!=sha(criteria):raise ValueError('Bound original sports scene/criteria required')
    config=json.loads(criteria.read_text());contract_for(clip_id,config)
    if output.exists():raise FileExistsError('Fresh explicit candidate output required')
    stage=Usd.Stage.Open(Usd.Stage.Open(str(scene)).Flatten());layer=stage.GetRootLayer();before=Sdf.Layer.CreateAnonymous();before.TransferContent(layer)
    floor=stage.GetPrimAtPath('/World/Floor');ball=stage.GetPrimAtPath('/World/Objects/basketball/Ball')
    if not floor or not ball.IsA(UsdGeom.Sphere) or abs(UsdGeom.Sphere(ball).GetRadiusAttr().Get()-.105)>1e-12:raise ValueError('Standard sphere and floor required')
    floor_mat=UsdShade.MaterialBindingAPI(floor).ComputeBoundMaterial('physics')[0];ball_mat=UsdShade.MaterialBindingAPI(ball).ComputeBoundMaterial('physics')[0]
    if not floor_mat or not ball_mat:raise ValueError('Explicit physics material bindings required')
    old_path=floor_mat.GetPath();new_path=old_path.GetParentPath().AppendChild('B07FloorReboundContact')
    if stage.GetPrimAtPath(new_path):raise ValueError('Candidate material already exists')
    floor_e=UsdPhysics.MaterialAPI(floor_mat.GetPrim()).GetRestitutionAttr().Get();ball_e=UsdPhysics.MaterialAPI(ball_mat.GetPrim()).GetRestitutionAttr().Get()
    if floor_e is None or ball_e is None or not 0<=floor_e<=1 or not 0<=ball_e<=1:raise ValueError('Bound physical restitution coefficients required')
    rel_path=floor.GetPath().AppendProperty('material:binding:physics');had_rel=bool(layer.GetPropertyAtPath(rel_path))
    def apply():
        if not Sdf.CopySpec(before,old_path,layer,new_path):raise ValueError('Material copy failed')
        material=stage.GetPrimAtPath(new_path);schemas=material.GetMetadata('apiSchemas');items=list(schemas.GetAppliedItems()) if schemas else []
        if 'PhysxMaterialAPI' not in items:items.append('PhysxMaterialAPI')
        material.SetMetadata('apiSchemas',Sdf.TokenListOp.CreateExplicit(items))
        material.CreateAttribute('physxMaterial:restitutionCombineMode',Sdf.ValueTypeNames.Token).Set('max')
        floor.CreateRelationship('material:binding:physics').SetTargets([new_path])
    apply()
    stage.RemovePrim(new_path)
    if had_rel:
        if not Sdf.CopySpec(before,rel_path,layer,rel_path):raise ValueError('Cannot restore original binding')
    else:floor.RemoveProperty('material:binding:physics')
    if not same_layer_content(before,layer):raise ValueError('Changes beyond new material and floor physics binding')
    apply();output.mkdir(parents=True,exist_ok=False);target=output/'initial.usdc';stage.Export(str(target));shutil.copyfile(criteria,output/'object_success.json')
    if sha(scene)!=build['output_scene_sha256'] or sha(criteria)!=build['criteria_sha256']:raise ValueError('Original scene/criteria changed')
    build.update(status='EXPLICIT_AUTHORED_FLOOR_CONTACT_VARIANT_NOT_ACCEPTED',parent_scene_sha256=sha(scene),output_scene_sha256=sha(target),
        floor_contact_adapter={'source_floor_material':str(old_path),'new_material':str(new_path),'floor_restitution_coefficient':float(floor_e),'ball_restitution_coefficient':float(ball_e),
        'new_floor_combine_mode':'max','only_material_clone_and_floor_physics_binding_edited':True,'all_coefficients_geometry_mass_and_robot_drives_preserved':True,
        'typed_edit_revert_proof':True,'hardware_or_source_surface_identified':False,'robot_feet_floor_pair_may_also_change':True,'adapter_sha256':sha(Path(__file__))},
        source_motion_modified=False,original_motion_modified=False,policy_binding_status='EXPLICIT_CANDIDATE_ONLY;original/default scenes unchanged')
    (output/'build.json').write_text(json.dumps(build,indent=2)+'\n');return build


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('scene','output'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--id',type=int,choices=(605,606,607),required=True);a=p.parse_args();r=adapt(a.scene,a.output,a.id);print(json.dumps({'status':r['status'],'scene_sha256':r['output_scene_sha256']}))
