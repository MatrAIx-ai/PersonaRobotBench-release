"""Procedural collision geometry, not a visual-only mockup."""
from pathlib import Path
from math import pi,sin,cos,degrees
from pxr import Usd,UsdGeom,UsdPhysics,Gf,Sdf,UsdShade
from scripts.task_kit_scene import Builder

class InteractionBuilder(Builder):
    def scene(self,b):
        c=self.config;k=c['kind'];h=c['table_height']
        self.table('/World/Table',(0,0,0),1.15,.85,h)
        self.xform('/World/Fixtures')
        for n,o in c['objects'].items():
            self.rigid(o['prim_path'],o['initial_position'],o['mass'],o['initial_orientation_wxyz'])
            p=o['prim_path']+'/Shape';shape=o['shape']
            if shape=='sphere':self.sphere(p,(0,0,0),o['size'],o['color'],True)
            elif shape=='cylinder':self.cylinder(p,(0,0,0),o['size'][0]/2,o['size'][2],o['color'],True)
            else:self.cube(p,(0,0,0),o['size'],o['color'],True)
            if k=='strategy':
                self.cylinder(o['prim_path']+'/Crown',(0,0,o['size'][2]*.32),o['size'][0]*.65,.016,o['color'],True)
        for n,f in c['fixtures'].items():
            self.xform(f['prim_path'])
            self.fixture_link(n)
            if k=='winding':
                self.cylinder(f['link_path']+'/Wheel',(0,0,0),.09,.014,'orange',True,axis='Y')
                self.cylinder(f['link_path']+'/Handle',(.085,-.038,0),.013,.065,'metal',True,axis='Y')
                self.cube('/World/CrankHousing',(.06,.10,.86),(.22,.14,.26),'blue',True)
                self.cube('/World/Index',(.06,-.02,1.055),(.012,.018,.035),'yellow')
            else:
                self.cube(f['link_path']+'/Shape',f['offset'],f['size'],f['color'],True)
                # Large unobstructed handles facilitate future finger controllers.
                if k in ('privacy','case') and n not in ('cover','lid'):
                    self.cylinder(f['link_path']+'/Handle',(0,0,.023),.017,.035,'yellow',True)
                if k=='album':
                    self.cube(f['link_path']+'/Photo',(.14,0,.0026),(.21,.23,.001),'blue' if n=='leaf0' else 'orange')
                    for j in range(int(n[-1])+1):self.sphere(f['link_path']+f'/Mark{j}',(.08+j*.05,.02,.004),(.024,.024,.004),'cream')
        if k=='album':
            self.cube('/World/AlbumBase',(0,0,.737),(.66,.38,.03),'brown',True)
            self.cylinder('/World/Spine',(0,0,.761),.013,.36,'metal',False,axis='Y')
        elif k=='privacy':
            self.cube('/World/Form',(0,0,.741),(.61,.42,.02),'white',True)
            for i,y in enumerate([-.08,.08]):
                self.cube('/World/Field'+str(i),(.04,y,.752),(.20,.083,.001),'pink' if i==0 else 'teal')
                for j in range(5):self.cube(f'/World/Field{i}/Ink{j}',(-.035+j*.036,y,.001),(.015,.036,.001),'black')
            self.cube('/World/Name',(.04,-.17,.753),(.18,.04,.001),'green')
        elif k=='strategy':
            self.cube('/World/Board',(0,0,.731),(.43,.43,.02),'wood',True)
            for x in range(5):
                for y in range(5):self.cube(f'/World/Square{x}{y}',((x-2)*.08,(y-2)*.08,.742),(.078,.078,.001),'cream' if (x+y)%2 else 'metal')
            for n,p,color in [('Guard',[0,-.16],'green'),('Advance',[0,.16],'yellow')]:self.cylinder('/World/'+n,(*p,.744),.026,.001,color)
            self.box_open_top('/World/CaptureWell',(.4,.23,.740),(.10,.10,.04),.008,'red')
            self.cylinder('/World/ContextPiece',(-.16,-.16,.765),.025,.04,'purple',True)
        elif k=='domino':
            for lane,x in enumerate([-.26,0,.26]):self.cube('/World/Lane'+str(lane),(x,0,.721),(.10,.58,.001),['blue','orange','green'][lane])
        elif k=='marble':
            # Broad incline feeding three separated cups; the deflector is physical.
            self.cube('/World/Ramp',(0,-.03,.794),(.67,.56,.018),'cream',True,pitch=-18)
            for x,n in [(-.335,'Left'),(.335,'Right')]:self.cube('/World/Ramp'+n,(x,-.02,.824),(.016,.56,.075),'metal',True,pitch=-18)
            for i,x in enumerate([-.23,0,.23]):
                self.box_open_top('/World/Cup'+str(i),(x,.30,.724),(.20,.16,.065),.012,['blue','green','orange'][i])
                self.stage.RemovePrim('/World/Cup'+str(i)+'/Front')
            self.cube('/World/BackStop',(0,-.29,.914),(.66,.018,.09),'metal',True)
        elif k=='seeds':
            self.cube('/World/SoilBase',(.16,0,.732),(.45,.65,.026),'brown',True)
            for i,p in enumerate(c['cells']):self.ring('/World/Cell'+str(i),(p[0],p[1],.753),.027,.016,'terracotta',segments=12,thickness=.005)
            self.box_open_top('/World/SeedTray',(-.315,-.03,.742),(.15,.34,.025),.008,'green')
        elif k=='case':
            self.box_open_top('/World/Case',(0,0,.742),(.49,.38,.056),.018,'teal')
            for n,x in [('left',-.17),('right',.17)]:self.cube('/World/BoltGuide'+n,(x,-.215,.80),(.07,.13,.015),'metal',True)
        elif k=='bank':
            self.cube('/World/Rink',(0,0,.732),(.86,.69,.022),'teal',True)
            # Low-friction playing surface; walls provide a rebound contact.
            mat=UsdShade.Material.Define(self.stage,'/World/Looks/Ice');m=UsdPhysics.MaterialAPI.Apply(mat.GetPrim());m.CreateStaticFrictionAttr(.025);m.CreateDynamicFrictionAttr(.018);m.CreateRestitutionAttr(.82)
            for n in ('/World/Rink','/World/Objects/puck/Shape'):
                UsdShade.MaterialBindingAPI(self.stage.GetPrimAtPath(n)).Bind(mat,materialPurpose='physics')
            for n,x in [('Left',-.425),('Right',.425)]:
                q=self.cube('/World/'+n,(x,0,.78),(.018,.70,.09),'cream',True)
                UsdShade.MaterialBindingAPI(q.GetPrim()).Bind(mat,materialPurpose='physics')
            self.cube('/World/Back',(0,-.345,.78),(.84,.018,.09),'metal',True)
            # The whole far boundary is the target; no narrow goal obstacles.
            self.cube('/World/Front',(0,.345,.78),(.84,.018,.09),'yellow',True)
        elif k=='balance':
            pivot=c['fixtures']['beam']['link_initial_position']
            # An articulation needs a fixed root body, with the beam as its child.
            # A world-to-beam revolute root alone is fixed by the reduced-coordinate solver.
            anchor='/World/Fixtures/beam/Anchor'
            self.rigid(anchor,pivot,.01)
            fixed=UsdPhysics.FixedJoint.Define(self.stage,'/World/Fixtures/beam/AnchorJoint')
            fixed.CreateBody1Rel().SetTargets([anchor])
            fixed.CreateLocalPos0Attr(Gf.Vec3f(*pivot))
            fixed.CreateLocalPos1Attr(Gf.Vec3f(0,0,0))
            joint=UsdPhysics.RevoluteJoint(self.stage.GetPrimAtPath(c['fixtures']['beam']['joint_path']))
            joint.CreateBody0Rel().SetTargets([anchor])
            joint.CreateLocalPos0Attr(Gf.Vec3f(0,0,0))
            # The two visible bearing posts flank the beam without intersecting it.
            self.cube('/World/Pedestal',(0,0,.75),(.10,.25,.06),'metal',True)
            for side in (-1,1):
                self.cube('/World/Bearing'+('Left' if side<0 else 'Right'),(0,side*.1035,(.78+pivot[2])/2),(.045,.027,pivot[2]-.78),'metal',True)
            self.cylinder('/World/Axle',pivot,.017,.245,'metal',False,axis='Y')
            for x in [-.30,-.2,-.1,0,.1,.2,.3]:self.cube('/World/Fixtures/beam/Link/Tick'+str(round((x+.3)*100)),(x,0,.018),(.003,.12,.002),'white')
        # Contact reports are requested on every task body; policy cannot inject events.
        for prim in self.stage.Traverse():
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                prim.AddAppliedSchema('PhysxContactReportAPI')
                prim.CreateAttribute('physxContactReport:threshold',Sdf.ValueTypeNames.Float).Set(0.)

    def compose_robot(self):
        super().compose_robot()
        stage=Usd.Stage.Open(str(self.out/(self.config['scene_name']+'_g1.usda')))
        for prim in stage.Traverse():
            if prim.HasAPI(UsdPhysics.RigidBodyAPI) and prim.GetPath().HasPrefix('/World/Robot'):
                prim.AddAppliedSchema('PhysxContactReportAPI')
                prim.CreateAttribute('physxContactReport:threshold',Sdf.ValueTypeNames.Float).Set(0.)
        stage.GetRootLayer().Save()

    def build_all(self):self.build(self.scene)
