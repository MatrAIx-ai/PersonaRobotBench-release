"""Render isolated source-derived scene objects without editing their assets.

All edits live in a temporary USD sublayer. Object highlighting, the inspection
camera and any visible collision proxy are authored diagnostics, not recovered
appearance, capture trajectories or task-success evidence.
"""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import re
import subprocess

import numpy as np
from scipy.spatial.transform import Rotation


def render_path(source_path):
    if not isinstance(source_path, str) or not re.fullmatch(r'/SourceScene(?:/[A-Za-z_][A-Za-z_0-9]*)+', source_path):
        raise ValueError('Require a canonical prim below the source-scene root')
    return '/World/SourceScene'+source_path[len('/SourceScene'):]


@contextmanager
def temporary_inspection_layer(stage):
    from pxr import Sdf, Usd
    session=stage.GetSessionLayer()
    previous=list(session.subLayerPaths)
    layer=Sdf.Layer.CreateAnonymous('source-object-inspection.usda')
    session.subLayerPaths=[layer.identifier]+previous
    try:
        with Usd.EditContext(stage,layer):
            yield layer
    finally:
        session.subLayerPaths=previous


def _material(stage,path,color):
    from pxr import Gf,Sdf,UsdShade
    material=UsdShade.Material.Define(stage,path)
    shader=UsdShade.Shader.Define(stage,path+'/Shader')
    shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput('emissiveColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*(np.asarray(color)*.7)))
    shader.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(.8)
    shader.CreateOutput('surface',Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface')
    return material


def inspect_table(stage,objects,render,source_pose,output,width,height):
    """Capture table toggles and an authored orbit; keep actor frame0 fixed."""
    from pxr import Gf,Usd,UsdGeom,UsdShade
    from PIL import Image,ImageDraw,ImageFont
    from render_source_scene_motion import look_at
    table=objects['table']
    root_path=render_path(table['prim_path'])
    mesh_path=render_path(table['observed_surface_prim_path'])
    root=stage.GetPrimAtPath(root_path);mesh=stage.GetPrimAtPath(mesh_path)
    if not root or not mesh or not mesh.IsA(UsdGeom.Mesh):
        raise ValueError('Bound table root/observed mesh missing in composed stage')
    proxy_path=table.get('collision_prim_path')
    proxy=stage.GetPrimAtPath(render_path(proxy_path)) if proxy_path else None
    if proxy_path and not proxy:
        raise ValueError('Bound table collision proxy missing')
    output=Path(output)
    baseline=render(0)
    images={};phases=[];views=[]
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',17)
    encoder=None
    try:
        encoder=subprocess.Popen(['ffmpeg','-nostdin','-v','error','-n','-f','rawvideo','-pix_fmt','rgb24',
            '-s',f'{width}x{height}','-r','30','-i','pipe:0','-an','-c:v','libx264','-threads','4',
            '-preset','fast','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',
            str(output/'table_object_inspection.mp4')],stdin=subprocess.PIPE)
        def write(rgb,label,count=1):
            frame=Image.fromarray(rgb)
            draw=ImageDraw.Draw(frame)
            draw.rectangle((0,0,width,53),fill=(20,32,43))
            draw.text((12,6),label,font=font,fill='white')
            draw.text((12,29),'Source-derived estimate | actor frame 0 held | NOT task/contact success',font=font,fill='#cddde9')
            data=np.asarray(frame).tobytes()
            for _ in range(count):encoder.stdin.write(data)
        with temporary_inspection_layer(stage):
            # Negative control: removing one independently addressable object.
            UsdGeom.Imageable(root).MakeInvisible()
            absent=render(0)
            images['without_table']=absent
            changed=int((np.abs(absent.astype(float)-baseline).max(-1)>20).sum())
            if changed<100:raise ValueError('Table visibility control changed too few pixels')
            write(absent,'Independent table object hidden (visibility diagnostic)',30)
            phases.append({'name':'table_hidden','frames':30})
            UsdGeom.Imageable(root).MakeVisible()
            cyan=_material(stage,'/World/InspectionTableHighlight',(.1,.72,.85))
            UsdShade.MaterialBindingAPI.Apply(mesh).Bind(cyan,bindingStrength=UsdShade.Tokens.strongerThanDescendants)
            highlighted=render(0)
            images['table_highlight']=highlighted
            write(highlighted,'Independent table observed surface highlighted',30)
            phases.append({'name':'observed_table_highlight','frames':30})
            # Hide siblings only, retaining the actual object and its placement.
            source=stage.GetPrimAtPath('/World/SourceScene')
            for child in source.GetChildren():
                if not root.GetPath().HasPrefix(child.GetPath()):
                    if UsdGeom.Imageable(child):UsdGeom.Imageable(child).MakeInvisible()
            # MakeInvisible can be defeated by stronger session-layer opinions
            # added by Kit. Deactivate the actor subtree only in this disposable
            # layer, and fail rather than publish a misleading isolation view.
            actors=stage.GetPrimAtPath('/World/Actors')
            actors.SetActive(False)
            if actors.IsActive():
                raise RuntimeError('Inspection layer could not deactivate robot actors')
            bounds=UsdGeom.BBoxCache(Usd.TimeCode(0),[UsdGeom.Tokens.default_,UsdGeom.Tokens.render],useExtentsHint=False).ComputeWorldBound(mesh).ComputeAlignedRange()
            center=(np.array(bounds.GetMin())+np.array(bounds.GetMax()))/2
            radius=max(float(np.linalg.norm(np.array(bounds.GetMax())-np.array(bounds.GetMin()))),.3)
            original_eye=np.asarray(source_pose[:3],float)
            direction=original_eye-center;direction/=np.linalg.norm(direction)
            basis=Rotation.from_quat(source_pose[3:]).as_matrix()
            up,right=basis[:,1],basis[:,0]
            for i,phase in enumerate(np.linspace(-.22,.22,60)):
                eye=center+direction*radius*1.35+phase*radius*right
                camera=look_at(eye,center,up)
                rgb=render(0,camera)
                write(rgb,'Isolated observed table surface | authored inspection camera')
                views.append(camera.tolist())
                if i==30:images['isolated_table']=rgb
            phases.append({'name':'isolated_observed_table_orbit','frames':60,'camera_authored':True})
            if proxy:
                orange=_material(stage,'/World/InspectionProxyHighlight',(.93,.47,.09))
                UsdShade.MaterialBindingAPI.Apply(proxy).Bind(orange,bindingStrength=UsdShade.Tokens.strongerThanDescendants)
                UsdGeom.Imageable(mesh).MakeInvisible()
                UsdGeom.Imageable(proxy).MakeVisible()
                rgb=render(0,np.asarray(views[30]));images['estimated_proxy']=rgb
                write(rgb,'Estimated collision slab | hidden extent/thickness are authored',30)
                phases.append({'name':'authored_collision_proxy','frames':30,'physical_success':False})
        encoder.stdin.close()
        if encoder.wait(timeout=45):raise RuntimeError('Scene-object inspection encoding failed')
        encoder=None
        if not stage.GetPrimAtPath('/World/Actors').IsActive():
            raise RuntimeError('Inspection layer failed to restore robot actors')
        restored=render(0)
        restored_error=float(np.abs(restored.astype(float)-baseline).mean())
        if restored_error>2.:
            raise RuntimeError('Inspection view failed to restore scene visibility/materials')
        for name,rgb in images.items():Image.fromarray(rgb).save(output/(name+'.png'))
        return {'status':'PASS_OBJECT_VISIBILITY_INSPECTION','video':str(output/'table_object_inspection.mp4'),
                'fps':30,'frames':sum(x['frames'] for x in phases),'phases':phases,
                'table_pixels_changed_gt20':changed,'restored_mean_rgb_difference':restored_error,
                'table_render_prim_path':root_path,'observed_surface_render_path':mesh_path,
                'authored_camera_poses_xyzw':views,'actor_frame_held':0,
                'inspection_layer_persisted':False,'physics_evaluated':False,
                'limitations':['Highlight and inspection cameras are authored visual aids.',
                               'Only observed source pixels supply the table appearance; hidden furniture is not recovered.',
                               'Any shown collision slab has authored hidden thickness/extent and predicted scale.']}
    finally:
        if encoder:
            if encoder.stdin and not encoder.stdin.closed:
                encoder.stdin.close()
            encoder.terminate()
            try:
                encoder.wait(timeout=10)
            except subprocess.TimeoutExpired:
                encoder.kill();encoder.wait(timeout=10)
