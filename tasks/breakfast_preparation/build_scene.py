"""Build the shared kitchen table, ready-to-eat foods and serving plate."""
import sys
from pathlib import Path
from pxr import Sdf, UsdGeom
ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT.parents[1]), str(ROOT.parent)]
from scripts import persona_scene_builder as b


def environment(stage):
    b.table(stage, '/World/Worktable', (0,.05,0), 1.2,.9,.8)
    for name,item in b.CONFIG['objects'].items():
        path = item['prim_path']
        body = b.rigid(stage,path,item['initial_position'],item['mass'])
        body.GetPrim().AddAppliedSchema('PhysxContactReportAPI')
        body.GetPrim().CreateAttribute('physxContactReport:threshold',Sdf.ValueTypeNames.Float).Set(0.)
        if name == 'muffin':
            b.cylinder(stage,path+'/Wrapper',(0,0,-.015),.031,.05,'brown',True)
            b.sphere(stage,path+'/Crown',(0,0,.016),(.075,.075,.048),'wood',True)
            for i,(x,y) in enumerate([(-.015,-.008),(.013,-.012),(0,.014)]):
                b.sphere(stage,path+'/Chip'+str(i),(x,y,.037),(.007,.007,.004),'brown')
        elif name == 'cookie':
            b.cylinder(stage,path+'/Body',(0,0,0),.0375,item['size'][2],'wood',True)
            for i,(x,y) in enumerate([(-.018,-.012),(.016,-.015),(0,.014),(.023,.007),(-.021,.012)]):
                b.cylinder(stage,path+'/Chip'+str(i),(x,y,item['size'][2]/2+.0001),.004,.001,'brown')
        else:
            b.cube(stage,path+'/Crust',(0,0,0),item['size'],'brown',True)
            b.cube(stage,path+'/Crumb',(0,0,.0176),(.066,.086,.001),'wood')
    plate = b.CONFIG['serving_plate']
    x,y = plate['center_xy']; w,d = plate['size_xy']; h=plate['thickness']
    b.cube(stage,'/World/ServingPlate/Base',(x,y,plate['surface_z']-h/2),(w,d,h),'white',True)
    rim = plate['rim_width']
    for label,px,py,sx,sy in [('Left',x-w/2+rim/2,y,rim,d),('Right',x+w/2-rim/2,y,rim,d),
                              ('Front',x,y-d/2+rim/2,w,rim),('Back',x,y+d/2-rim/2,w,rim)]:
        b.cube(stage,'/World/ServingPlate/'+label,(px,py,plate['surface_z']+.003),(sx,sy,.006),'white',True)


def apply_reference(stage,persona):
    b.configure(ROOT)
    b.apply_reference(stage,persona)

if __name__ == '__main__':
    b.build(ROOT,environment)
