"""Author task-specific physical props for all 62 replayable model gaps.

Own procedural geometry; shared scenes per semantic task. No source motion
is copied, no source environment reconstruction or successful policy claimed.
Run USD authoring and validation on CS01.
"""
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade
from scipy.spatial.transform import Rotation
from build_interaction_scenes import body, shape, xform
from interaction_geometry import author_pose, collision_boxes, forward_kinematics, joint_graph

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'motion_player/task_models'
GROUPS = {
    'peel_cucumber': [101,106,111,166,191],
    'slice_cucumber': [102,107,112,127,132,162,167,172,182,187,192],
    'peel_potato': [103,108,163],
    'slice_bread': [105,110,115,125,185,190],
    'slice_potato': [109,114,124,129,134,174,184,189],
    'spread_almond_butter': [117,198],
    'spread_jelly': [118],
    'pour_water': [120,159],
    'shoot_at_basket': [605,606,619,620,621,622],
    'bounce_ball': [607,608,623,624,625,626],
    'tennis_bat_swing': [609,610,627,628,629,630],
    'juggle_table_tennis': [631,632,633,634,635,636],
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def camera(stage, eye, target, path='/World/Camera', focal=26):
    c = UsdGeom.Camera.Define(stage, path)
    c.CreateFocalLengthAttr(focal)
    c.CreateClippingRangeAttr(Gf.Vec2f(.02, 100))
    c.MakeMatrixXform().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0,0,1)).GetInverse())


def rod(stage, path, start, end, radius, color, collision=True):
    start, end = np.asarray(start, float), np.asarray(end, float)
    direction = end-start
    obj = shape(stage, path, (start+end)/2, [radius, radius, np.linalg.norm(direction)], color, 'cylinder', collision)
    q = Gf.Rotation(Gf.Vec3d(0,0,1), Gf.Vec3d(*(direction/np.linalg.norm(direction)))).GetQuat()
    obj.AddOrientOp().Set(Gf.Quatf(float(q.GetReal()), Gf.Vec3f(*q.GetImaginary())))
    return obj


def sphere(stage, path, pos, radius, color, collision=True, scale=(1,1,1)):
    obj = UsdGeom.Sphere.Define(stage, path)
    obj.CreateRadiusAttr(radius)
    obj.AddTranslateOp().Set(Gf.Vec3d(*map(float,pos)))
    obj.AddScaleOp().Set(Gf.Vec3f(*scale))
    obj.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    if collision:
        UsdPhysics.CollisionAPI.Apply(obj.GetPrim())
        UsdShade.MaterialBindingAPI.Apply(obj.GetPrim()).Bind(UsdShade.Material(stage.GetPrimAtPath('/World/Friction')), UsdShade.Tokens.weakerThanDescendants, 'physics')
    return obj


def rotate_shape(obj,axis,degrees):
    # A nonuniformly scaled wall must use T*R*S, not T*S*R. The latter
    # leaves gaps in circular vessels and misorients narrow peel strips.
    {'X':obj.AddRotateXOp,'Y':obj.AddRotateYOp,'Z':obj.AddRotateZOp}[axis]().Set(degrees)
    obj.SetXformOpOrder(sorted(obj.GetOrderedXformOps(),key=lambda op:
                             0 if op.GetOpType()==UsdGeom.XformOp.TypeTranslate else
                             2 if op.GetOpType()==UsdGeom.XformOp.TypeScale else 1))


def environment():
    folder = OUT/'shared'; folder.mkdir(parents=True, exist_ok=True)
    path = folder/'environment.usda'
    if path.exists(): path.unlink()
    stage = Usd.Stage.CreateNew(str(path))
    stage.SetDefaultPrim(xform(stage, '/World').GetPrim())
    UsdGeom.SetStageMetersPerUnit(stage, 1); UsdGeom.SetStageUpAxis(stage, 'Z')
    physics = UsdPhysics.Scene.Define(stage, '/World/Physics')
    physics.CreateGravityDirectionAttr(Gf.Vec3f(0,0,-1)); physics.CreateGravityMagnitudeAttr(9.81)
    physics.GetPrim().AddAppliedSchema('PhysxSceneAPI')
    physics.GetPrim().CreateAttribute('physxScene:timeStepsPerSecond', Sdf.ValueTypeNames.Int).Set(240)
    material = UsdPhysics.MaterialAPI.Apply(UsdShade.Material.Define(stage, '/World/Friction').GetPrim())
    material.CreateStaticFrictionAttr(.7); material.CreateDynamicFrictionAttr(.5); material.CreateRestitutionAttr(.05)
    bounce = UsdPhysics.MaterialAPI.Apply(UsdShade.Material.Define(stage, '/World/BallMaterial').GetPrim())
    bounce.CreateStaticFrictionAttr(.6); bounce.CreateDynamicFrictionAttr(.5); bounce.CreateRestitutionAttr(.78)
    UsdLux.DomeLight.Define(stage, '/World/Light').CreateIntensityAttr(1800)
    shape(stage, '/World/Floor', (0,0,-.05), (8,8,.1), (.44,.49,.54))
    robot = UsdGeom.Xform.Define(stage, '/World/Robot')
    for key, value in [('left_hand','ThreeFinger'),('right_hand','ThreeFinger'),('Physics','PhysX'),('Sensor','None'),('Thor','None')]:
        robot.GetPrim().GetVariantSets().AddVariantSet(key).SetVariantSelection(value)
    asset = ROOT/'supply_rack/assets/vendor/Isaac/Robots/Unitree/G1/g1.usd'
    robot.GetPrim().GetReferences().AddReference(os.path.relpath(asset, folder).replace('\\','/'))
    robot.MakeMatrixXform().Set(Gf.Matrix4d().SetTranslate(Gf.Vec3d(0,0,.8)))
    for _ in range(6):
        for prim in list(Usd.PrimRange(robot.GetPrim())):
            if prim.IsInstanceable(): prim.SetInstanceable(False)
    q = {}
    for prim in Usd.PrimRange(robot.GetPrim()):
        if prim.IsA(UsdPhysics.RevoluteJoint):
            name = prim.GetName()
            value = 1.0 if 'elbow' in name else (.15 if name.startswith('left') else -.15) if 'shoulder_roll' in name else 0.
            q[name] = value
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI): prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
    frame = joint_graph(stage); author_pose(stage, forward_kinematics(*frame, q))
    shift = -min(float(box['points'][:,2].min()) for box in collision_boxes(stage))
    robot.MakeMatrixXform().Set(Gf.Matrix4d().SetTranslate(Gf.Vec3d(0,0,.8+shift)))
    anchor = UsdPhysics.FixedJoint.Define(stage, '/World/Robot/TaskBaseAnchor')
    anchor.CreateBody1Rel().SetTargets(['/World/Robot/pelvis'])
    anchor.CreateLocalPos0Attr(Gf.Vec3f(0,0,.8+shift))
    UsdPhysics.ArticulationRootAPI.Apply(anchor.GetPrim())
    from fixed_base_articulation import copy_articulation_configuration
    copy_articulation_configuration(stage.GetPrimAtPath('/World/Robot/pelvis'), anchor.GetPrim())
    for prim in Usd.PrimRange(robot.GetPrim()):
        if prim.IsA(UsdPhysics.RevoluteJoint):
            drive = UsdPhysics.DriveAPI.Apply(prim, 'angular')
            drive.CreateStiffnessAttr(400); drive.CreateDampingAttr(30); drive.CreateMaxForceAttr(100)
            drive.CreateTargetPositionAttr(math.degrees(q[prim.GetName()]))
            prim.AddAppliedSchema('PhysicsJointStateAPI:angular')
            prim.CreateAttribute('state:angular:physics:position', Sdf.ValueTypeNames.Float).Set(math.degrees(q[prim.GetName()]))
    camera(stage, (.1,-1.8,1.55), (.55,0,.82),focal=28)
    stage.GetRootLayer().Save()
    return dict(initial_joint_positions_rad=q, canonical_root_position_m=[0,0,.8+shift])


def build(group, numbers, env):
    folder = OUT/'groups'/group; folder.mkdir(parents=True, exist_ok=True)
    path = folder/'initial.usda'
    if path.exists(): path.unlink()
    stage = Usd.Stage.CreateNew(str(path))
    stage.GetRootLayer().subLayerPaths = ['../../shared/environment.usda']
    stage.SetDefaultPrim(stage.GetPrimAtPath('/World'))
    UsdGeom.SetStageMetersPerUnit(stage,1); UsdGeom.SetStageUpAxis(stage,'Z')
    objects, supports, materials, bonds = {}, {}, {}, []
    missing = []

    def rigid(name, pos, mass, kind, support=None):
        body(stage, '/World/Objects/'+name, pos, mass)
        objects[name] = dict(path='/World/Objects/'+name, class_id=kind, mass_kg=mass, initial_position=list(pos), support=support)
        return objects[name]['path']

    def fixture(name, pos):
        p = '/World/Supports/'+name; body(stage, p, pos, 1, True)
        supports[name] = dict(path=p, center=list(pos))
        return p

    def table():
        p = fixture('workbench', (.74,0,.8))
        shape(stage, p+'/Top', (0,0,-.025), (.7,1.1,.05), (.54,.38,.22))
        for i, (x,y) in enumerate([(x,y) for x in [-.29,.29] for y in [-.49,.49]]):
            shape(stage, p+f'/Leg{i}', (x,y,-.425), (.05,.05,.75), (.22,.25,.28))
        return p

    def board():
        p = rigid('cutting_board', (.70,.07,.812), .7, 'cutting_board', 'workbench')
        shape(stage, p+'/Board', (0,0,0), (.36,.42,.024), (.68,.47,.25))
        return p

    def knife():
        p = rigid('knife', (.73,-.37,.821), .12, 'knife', 'workbench')
        shape(stage, p+'/Handle', (-.07,0,0), (.11,.025,.024), (.10,.13,.16))
        shape(stage, p+'/Blade', (.045,0,-.007), (.12,.002,.025), (.75,.80,.83))
        return p

    def bond(a, b, seam, force):
        p = '/World/MaterialBonds/'+a+'__'+b
        joint = UsdPhysics.FixedJoint.Define(stage,p)
        joint.CreateBody0Rel().SetTargets([objects[a]['path']]); joint.CreateBody1Rel().SetTargets([objects[b]['path']])
        joint.CreateLocalPos0Attr(Gf.Vec3f(*(np.asarray(seam)-objects[a]['initial_position'])))
        joint.CreateLocalPos1Attr(Gf.Vec3f(*(np.asarray(seam)-objects[b]['initial_position'])))
        joint.CreateBreakForceAttr(force); joint.CreateBreakTorqueAttr(.3)
        joint.CreateExcludeFromArticulationAttr(True)
        bonds.append(dict(path=p, objects=[a,b], break_force_N=force, break_torque_Nm=.3))

    def cup(name, pos, radius, height, color, handle=False):
        p = rigid(name, pos, .25, name, 'workbench')
        shape(stage, p+'/Base', (0,0,.003), [radius,radius,.006], color, 'cylinder')
        for i in range(24):
            angle = i*2*math.pi/24
            s = shape(stage, p+f'/Wall{i}', (radius*math.cos(angle),radius*math.sin(angle),height/2), (.006,2*radius*math.sin(math.pi/24)+.002,height), color)
            rotate_shape(s,'Z',math.degrees(angle))
        if handle:
            for i, (a,b) in enumerate([((radius,0,height*.8),(radius+.045,0,height*.8)),((radius+.045,0,height*.8),(radius+.045,0,height*.25)),((radius+.045,0,height*.25),(radius,0,height*.25))]):
                rod(stage,p+f'/Handle{i}',a,b,.007,color)
        return p

    kitchen = numbers[0] < 200
    if kitchen:
        table()
        wall = fixture('kitchen_backsplash', (1.16,0,1.1))
        shape(stage,wall+'/Panel',(0,0,0),(.04,1.5,.6),(.79,.85,.84))
        if group.startswith(('peel_', 'slice_')):
            board(); knife()
            potato = group.endswith('potato'); bread = group.endswith('bread')
            if group.startswith('slice_'):
                count = 6 if bread else 8 if potato else 12
                thickness = .03 if bread else .01 if potato else .015
                radius = .038 if potato else .025
                z = .824 + (.045 if bread else radius) + .002
                for i in range(count):
                    name=f'food_segment_{i:02d}'; pos=[.7,.07+(i-(count-1)/2)*thickness,z]
                    p=rigid(name,pos,.025 if bread else .012,'bread_segment' if bread else 'potato_segment' if potato else 'cucumber_segment','cutting_board')
                    if bread:
                        shape(stage,p+'/Crust',(0,0,0),(.095,thickness-.0005,.09),(.67,.36,.13))
                        shape(stage,p+'/Crumb',(0,-thickness/2,0),(.083,.001,.078),(.96,.85,.64),collision=False)
                    else:
                        s=shape(stage,p+'/Food',(0,0,0),(radius,radius,thickness-.0005),(.72,.52,.24) if potato else (.15,.45,.09),'cylinder')
                        s.AddRotateXOp().Set(90)
                        s=shape(stage,p+'/Flesh',(0,-thickness/2,0),(radius*.87,radius*.87,.0006),(.92,.87,.64) if potato else (.69,.85,.45),'cylinder',False)
                        s.AddRotateXOp().Set(90)
                    if i:
                        seam=(np.asarray(pos)+objects[f'food_segment_{i-1:02d}']['initial_position'])/2
                        bond(f'food_segment_{i-1:02d}',name,seam,8.)
                materials.update(kind='bonded_rigid_food_segments', piece_thickness_m=thickness, segment_count=count,
                                 calibration='Authored coarse fracture; not a validated continuum cutting model')
                missing += ['Validated blade-induced fracture and observed joint-break events', 'Successful contact controller and source tool/object correspondence']
            else:
                radius=.038 if potato else .025; length=.085 if potato else .18
                pos=np.array([.7,.07,.824+radius+.002])
                p=rigid('food_core',pos,.17 if potato else .25,'potato_core' if potato else 'cucumber_core','cutting_board')
                s=shape(stage,p+'/Core',(0,0,0),(radius*.94,radius*.94,length),(.92,.85,.60) if potato else (.66,.82,.42),'cylinder');s.AddRotateXOp().Set(90)
                for i in range(16):
                    angle=2*math.pi*i/16
                    center=pos+[(radius-.0005)*math.sin(angle),0,(radius-.0005)*math.cos(angle)]
                    name=f'peel_strip_{i:02d}';p=rigid(name,center,.002,'potato_skin' if potato else 'cucumber_skin','food_core')
                    s=shape(stage,p+'/Skin',(0,0,0),(.011 if potato else .008,length,.0025),(.49,.33,.15) if potato else (.11,.33,.055))
                    rotate_shape(s,'Y',math.degrees(angle));bond('food_core',name,center,2.)
                p=rigid('peeler',(.73,.38,.814),.07,'vegetable_peeler','workbench')
                shape(stage,p+'/Handle',(-.04,0,0),(.1,.023,.024),(.08,.18,.22))
                for i,y in enumerate([-.021,.021]):shape(stage,p+f'/Fork{i}',(.025,y,0),(.06,.005,.006),(.65,.72,.75))
                shape(stage,p+'/Blade',(.054,0,-.002),(.005,.047,.005),(.8,.84,.86))
                materials.update(kind='bonded_removable_skin_strips', skin_strips=16,
                                 calibration='Discrete skin approximation; peel area requires measured detachment')
                missing += ['Validated peeler-induced detachment and retained-food measurement', 'Successful contact controller and source tool/object correspondence']
        elif group.startswith('spread_'):
            board()
            p=rigid('bread_slice',(.65,.05,.836),.045,'bread_slice','cutting_board')
            shape(stage,p+'/Bread',(0,0,0),(.13,.13,.024),(.93,.79,.53))
            substance='jelly' if group.endswith('jelly') else 'almond_butter'
            p=cup('spread_jar',(.97,.32,.802),.047,.09,(.55,.19,.32) if substance=='jelly' else (.60,.37,.18))
            # Visible surface only: never represented as measured transferred mass.
            shape(stage,p+'/IngredientSurface',(0,0,.065),(.04,.04,.005),(.42,.06,.20) if substance=='jelly' else (.65,.42,.21),'cylinder',False)
            p=rigid('spreader',(.72,-.34,.815),.08,'spreading_knife','workbench')
            shape(stage,p+'/Handle',(-.06,0,0),(.10,.025,.02),(.18,.22,.25))
            shape(stage,p+'/Blade',(.04,0,-.003),(.10,.035,.003),(.75,.80,.83))
            materials.update(kind='ingredient_surface_visual_only', substance_id=substance)
            missing += ['Adhesive/deformable material transfer', 'Measured bread coverage and layer thickness; rigid tool motion cannot provide them']
        elif group=='pour_water':
            cup('pitcher',(.74,.23,.802),.075,.21,(.36,.62,.75),True)
            cup('receiving_cup',(.63,-.19,.802),.047,.12,(.82,.88,.91))
            shape(stage,'/World/Objects/pitcher/WaterSurface',(0,0,.13),(.065,.065,.003),(.15,.49,.80),'cylinder',False)
            # The open vessel is physical; this surface is explicitly non-fluid.
            materials.update(kind='water_surface_visual_only', initial_pitcher_volume_ml=200)
            missing += ['Liquid solver and calibrated millilitre measurements', 'Measured transferred and spilled volume; cannot infer from pitcher tilt']
    else:
        stand=fixture('equipment_stand',(.60,0,.78))
        tray_depth=.68 if group=='tennis_bat_swing' else .48
        shape(stage,stand+'/Tray',(0,0,0),(.34,tray_depth,.025),(.18,.25,.33))
        shape(stage,stand+'/Post',(0,0,-.40),(.06,.06,.75),(.30,.35,.40))
        shape(stage,stand+'/Foot',(0,0,-.765),(.38,.44,.03),(.20,.24,.27))
        # Shallow tray rims retain balls at rest; tools remain accessible.
        for i,y in enumerate([-tray_depth/2+.005,tray_depth/2-.005]):shape(stage,stand+f'/Rim{i}',(0,y,.025),(.34,.01,.05),(.28,.34,.40))
        if group in ['shoot_at_basket','bounce_ball']:
            p=rigid('basketball',(.60,0,.90),.60,'basketball','equipment_stand')
            ball=sphere(stage,p+'/Ball',(0,0,0),.105,(.83,.32,.055))
            UsdShade.MaterialBindingAPI.Apply(ball.GetPrim()).Bind(UsdShade.Material(stage.GetPrimAtPath('/World/BallMaterial')),UsdShade.Tokens.weakerThanDescendants,'physics')
            # Thin visual seam bands; one smooth sphere remains the collider.
            for i in range(16):
                a=i*2*math.pi/16;b=(i+1)*2*math.pi/16
                rod(stage,p+f'/Seam{i}',(.106*math.cos(a),.106*math.sin(a),0),(.106*math.cos(b),.106*math.sin(b),0),.0015,(.09,.07,.04),False)
            if group=='shoot_at_basket':
                p=fixture('basketball_goal',(0,0,0))
                shape(stage,p+'/Base',(2.72,0,.04),(.65,.8,.08),(.15,.22,.30))
                rod(stage,p+'/Post',(2.72,0,.08),(2.72,0,3.32),.045,(.22,.27,.30))
                shape(stage,p+'/Backboard',(2.58,0,3.25),(.035,1.05,.62),(.25,.36,.46))
                for i in range(32):
                    a=i*2*math.pi/32;b=(i+1)*2*math.pi/32
                    rod(stage,p+f'/Rim{i}',(2.30+.225*math.cos(a),.225*math.sin(a),3.05),(2.30+.225*math.cos(b),.225*math.sin(b),3.05),.009,(.91,.29,.06))
                for i in range(12):
                    a=i*2*math.pi/12
                    rod(stage,p+f'/Net{i}',(2.30+.225*math.cos(a),.225*math.sin(a),3.04),(2.30+.14*math.cos(a+.15),.14*math.sin(a+.15),2.59),.002,(.24,.30,.34),True)
                camera(stage,(4,-5,3.3),(1.4,0,1.65),focal=17)
                materials.update(hoop_height_m=3.05, hoop_inner_radius_m=.216, net='rigid_collision_rods_not_cloth')
                missing += ['Measured downward ball passage through hoop and release event', 'Successful physical shot controller']
            else:
                p=fixture('bounce_area',(0,0,0))
                shape(stage,p+'/FloorMarking',(.9,0,.001),(.75,.75,.001),(.32,.52,.56),collision=False)
                missing += ['Measured ball/floor impact and rebound height', 'Successful repeated bounce controller']
        elif group=='tennis_bat_swing':
            p=rigid('tennis_racket',(.60,0,.810),.30,'tennis_racket','equipment_stand')
            rod(stage,p+'/Grip',(0,-.25,0),(0,-.11,0),.016,(.10,.17,.22))
            rod(stage,p+'/Throat0',(0,-.11,0),(-.07,.0,0),.009,(.18,.42,.64))
            rod(stage,p+'/Throat1',(0,-.11,0),(.07,.0,0),.009,(.18,.42,.64))
            for i in range(32):
                a=i*2*math.pi/32;b=(i+1)*2*math.pi/32
                rod(stage,p+f'/Frame{i}',(.115*math.cos(a),.13+.15*math.sin(a),0),(.115*math.cos(b),.13+.15*math.sin(b),0),.009,(.18,.42,.64))
            for i,x in enumerate(np.linspace(-.10,.10,9)):
                extent=.15*math.sqrt(1-(x/.115)**2)
                rod(stage,p+f'/String{i}',(x,.13-extent,0),(x,.13+extent,0),.0007,(.78,.82,.76),True)
            p=rigid('tennis_ball',(.66,-.16,.84),.057,'tennis_ball','equipment_stand');sphere(stage,p+'/Ball',(0,0,0),.033,(.72,.86,.11))
            missing += ['Measured handle grasp and racket trajectory; body swing alone is insufficient', 'Successful physical racket acquisition and swing controller']
        else:
            for i,y in enumerate([-.10,0,.10]):
                p=rigid(f'pingpong_ball_{i}',(.60,y,.82),.0027,'table_tennis_ball','equipment_stand')
                sphere(stage,p+'/Ball',(0,0,0),.02,(.95,.94,.87))
                # Individual shallow wells keep all three initial balls stable.
                for j in range(8):
                    angle=j*2*math.pi/8
                    shape(stage,stand+f'/Well{i}_{j}',(.027*math.cos(angle),y+.027*math.sin(angle),.023),(.008,.008,.025),(.22,.29,.36))
            materials.update(authored_ball_count=3, source_object_count='not observed in skeleton-only data')
            missing += ['Measured airborne, catch and alternating hand events for actual balls', 'Successful physical juggling controller; three-ball count is an authoring assumption']
    stage.GetRootLayer().Save()
    spec=dict(schema_version='task_models_v1', task_group=group, clip_numbers=numbers,
              scene_revision='procedural_task_props_v2_rotation_order', objects=objects, supports=supports,
              material_bonds=bonds, material_model=materials, **env,
              task_outcome='NOT_EVALUABLE', policy_success_validated=False,
              missing_success_evidence=missing,
              assumptions=['Authored common task scene, not recovered source environment.',
                           'Object dimensions, masses and initial placement are authoring assumptions.',
                           'Robot has a fixed base and physical Dex3 hands; no hand/object constraints.',
                           'Source body replay has no measured grasp or observed object trajectories.',
                           'Model completeness, physics loading, source playback and task success are separate checks.'],
              initial_usd_sha256=sha(path))
    (folder/'scene.json').write_text(json.dumps(spec,indent=2)+'\n')
    return spec


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    expected=json.loads((ROOT/'outputs/recheck700_20261015/priority_lists.json').read_text())['replayable_but_missing_task_objects']
    assert sorted(n for nums in GROUPS.values() for n in nums)==sorted(expected) and len(expected)==62
    index=json.loads((ROOT/'motion_player/index.json').read_text())
    criteria=json.loads((ROOT/'motion_player/success_criteria.json').read_text())
    env=environment(); rows=[]; groups=[]
    for group, numbers in GROUPS.items():
        spec=build(group,numbers,env);groups.append(dict(task_group=group,numbers=numbers,object_count=len(spec['objects']),scene=f'motion_player/task_models/groups/{group}'))
        for number in numbers:
            source=index['samples'][number-1]
            folder=OUT/'clips'/f'{number:03d}';folder.mkdir(parents=True,exist_ok=True)
            packet=dict(number=number,key=source['key'],task_group=group,scene=f'motion_player/task_models/groups/{group}',
                        playback=source['playback'],source_motion_distribution='local_only' if number>=600 else 'existing_bundle',
                        initial_usd_sha256=spec['initial_usd_sha256'],task_outcome='NOT_EVALUABLE',
                        criteria_available=source['key'] in criteria['samples'])
            (folder/'scene.json').write_text(json.dumps(packet,indent=2)+'\n')
            # Per-number entry is an identical composition of the shared group.
            (folder/'initial.usda').write_text('#usda 1.0\n(\n    subLayers = [@../../groups/'+group+'/initial.usda@]\n    defaultPrim = "World"\n    metersPerUnit = 1\n    upAxis = "Z"\n)\n')
            if packet['criteria_available']:
                (folder/'upstream_criteria.json').write_text(json.dumps(criteria['samples'][source['key']],indent=2)+'\n')
            rows.append(packet)
        print('BUILT',group,len(numbers),len(spec['objects']),flush=True)
    result=dict(schema_version='task_models_v1',clip_count=len(rows),group_count=len(groups),
                scope='Task-specific authored physical prop coverage; no policy success claim',
                groups=groups,samples=sorted(rows,key=lambda r:r['number']))
    (OUT/'index.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__': main()
