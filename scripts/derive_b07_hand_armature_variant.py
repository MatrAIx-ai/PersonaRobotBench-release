"""Explicit vendor-simulation hand armature variant, not identified hardware.

Preserve source assets, limits, drive gains/caps and rigid-body mass/inertia.
The added reflected joint inertia is an auxiliary dynamics adaptation only.
"""
from compare_b07_usd_layers import same_layer_content

import argparse
import hashlib
import json
from pathlib import Path

VENDOR_COMMIT='e30c25b1dffdf92ada1d6c8c1fe9a47bdde0fecc'
VENDOR_SHA='8edce5583d8b1c55547dffaf78f9a1d71ee02cb009aa4cb14d3b3170c6666af8'
VENDOR_URL=f'https://raw.githubusercontent.com/unitreerobotics/unitree_sim_isaaclab/{VENDOR_COMMIT}/robots/unitree.py'


def adapt(scene, output, vendor_config):
    from pxr import Usd,UsdPhysics,Sdf
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    scene=Path(scene).resolve(strict=True);vendor_config=Path(vendor_config).resolve(strict=True)
    if sha(vendor_config)!=VENDOR_SHA:raise ValueError('Vendor simulation reference hash differs')
    build=json.loads((scene.parent/'build.json').read_text())
    if sha(scene)!=build['output_scene_sha256']:raise ValueError('Input scene hash differs')
    out=Path(output).resolve();out.mkdir(parents=True,exist_ok=False)
    source=Usd.Stage.Open(str(scene))
    if any(x not in (source.GetRootLayer(),source.GetSessionLayer()) for x in source.GetUsedLayers()):
        raise ValueError('Self-contained source required')
    layer=Sdf.Layer.CreateAnonymous();layer.TransferContent(source.GetRootLayer());stage=Usd.Stage.Open(layer);before=Sdf.Layer.CreateAnonymous();before.TransferContent(layer);changes=[]
    for p in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot')):
        if not p.IsA(UsdPhysics.RevoluteJoint) or '_hand_' not in p.GetName():continue
        attr=p.GetAttribute('physxJoint:armature')
        if attr and attr.Get() not in (None,0.):raise ValueError('Preserve a previously authored armature')
        schemas=p.GetMetadata('apiSchemas')
        if not schemas or 'PhysxJointAPI' not in schemas.GetAppliedItems():raise ValueError('Expected existing PhysxJointAPI')
        old=attr.Get() if attr else None;authored=bool(attr and attr.HasAuthoredValueOpinion())
        p.CreateAttribute('physxJoint:armature',Sdf.ValueTypeNames.Float).Set(.1)
        changes.append({'path':str(p.GetPath()),'previous':old,'previously_authored':authored,'new_kg_m2':.1})
    if len(changes)!=14:raise ValueError('Complete fourteen-joint Dex3 hand pair required')
    # Reverting only these attributes must reproduce the original authored layer.
    for x in changes:
        p=stage.GetPrimAtPath(x['path'])
        if x['previously_authored']:p.GetAttribute('physxJoint:armature').Set(x['previous'])
        else:p.RemoveProperty('physxJoint:armature')
    if not same_layer_content(before,stage.GetRootLayer()):raise ValueError('Unintended scene change')
    for x in changes:stage.GetPrimAtPath(x['path']).CreateAttribute('physxJoint:armature',Sdf.ValueTypeNames.Float).Set(.1)
    target=out/'initial.usdc';stage.GetRootLayer().Export(str(target))
    if sha(scene)!=build['output_scene_sha256']:raise ValueError('Parent scene changed')
    build.update(status='EXPLICIT_VENDOR_SIMULATION_ARMATURE_VARIANT_NOT_ACCEPTED',parent_scene=str(scene),parent_scene_sha256=sha(scene),
        output_scene_sha256=sha(target),robot_subtree_unchanged=False,rigid_body_mass_inertia_and_materials_unchanged=True,
        drive_gains_effort_speed_limits_unchanged=True,source_geometry_points_preserved=True,
        hand_armature_changes=changes,source_motion_modified=False,original_motion_modified=False,
        vendor_reference={'url':VENDOR_URL,'sha256':VENDOR_SHA,'configuration':'G129_CFG_WITH_DEX3_WHOLEBODY','hardware_measurement':False},
        policy_binding_status='NOT_REGISTERED_AUXILIARY_VARIANT_ONLY')
    build.pop('mass_inertia_materials_unchanged',None)
    (out/'build.json').write_text(json.dumps(build,indent=2)+'\n')
    return build


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('scene','output','vendor-config'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();r=adapt(a.scene,a.output,a.vendor_config)
    print(json.dumps({'status':r['status'],'changed_joints':len(r['hand_armature_changes']),'scene_sha256':r['output_scene_sha256']}))
