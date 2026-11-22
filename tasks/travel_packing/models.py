"""Recognizable suitcase and travel items, modeled as portable USD geometry."""
import math
from pxr import Gf, UsdGeom, UsdPhysics
from geometry import rounded_box, rounded_outline, loft, mesh, rod, tube, outline_tube, garment


def shell(stage, path, center, size, depth, material):
    """Open rounded shell with a continuous rim; the interior remains hollow."""
    w, d = size
    rings = []
    for inset, z in ((.012, 0), (0, .018), (0, depth-.012), (.010, depth),
                     (.026, depth), (.035, depth-.012), (.035, .018)):
        rings.append([(x+center[0], y+center[1], z+center[2])
                      for x, y in rounded_outline(w-2*inset, d-2*inset, .065-inset)])
    return loft(stage, path, rings, material, collision=True)


def suitcase(stage):
    root = '/World/Bag'
    UsdGeom.Xform.Define(stage, root)
    # The base and liner sit on four wheels on the luggage stand.
    rounded_box(stage, root+'/Bottom', (0, .40, .529), (.90, .58, .038), 'navy', radius=.065, bevel=.012, collision=True)
    rounded_box(stage, root+'/Lining', (0, .40, .553), (.83, .51, .014), 'lining', radius=.035, bevel=.003, collision=True)
    shell(stage, root+'/Shell', (0, .40, .52), (.90, .58), .16, 'navy')
    outline_tube(stage, root+'/ZipperTape', (0, .40, .681), (.887, .567), .060, .005, 'black')
    outline_tube(stage, root+'/ZipperTeeth', (0, .40, .686), (.887, .567), .060, .0017, 'silver')
    outline_tube(stage, root+'/InnerPiping', (0, .40, .679), (.843, .523), .040, .003, 'lining')
    for i, x in enumerate((-.36, .36)):
        for j, y in enumerate((.20, .60)):
            rounded_box(stage, root+f'/WheelMount{i}_{j}', (x, y, .509), (.07, .055, .035), 'black')
            rod(stage, root+f'/Wheel{i}_{j}', (x-.022, y, .475), (x+.022, y, .475), .035, 'black', True)
            rod(stage, root+f'/Hub{i}_{j}', (x+.022, y, .475), (x+.024, y, .475), .015, 'silver')
    for i, x in enumerate((-.10, .10)):
        rounded_box(stage, root+f'/HandleMount{i}', (x, .108, .605), (.035, .025, .04), 'black')
    tube(stage, root+'/CarryHandle', [(-.10, .103, .605), (-.09, .075, .605),
         (.09, .075, .605), (.10, .103, .605)], .012, 'black')
    # A stowed telescopic handle and molded shell ribs on the right end.
    for i, y in enumerate((.31, .49)):
        rod(stage, root+f'/PullRail{i}', (.437, y, .61), (.49, y, .61), .008, 'silver')
    rod(stage, root+'/PullGrip', (.49, .30, .61), (.49, .50, .61), .015, 'black')
    for i, x in enumerate((-.30, -.20, .20, .30)):
        rounded_box(stage, root+f'/FrontRib{i}', (x, .111, .60), (.015, .012, .10), 'shell_edge', radius=.005)
    for i, x in enumerate((-.28, .28)):
        rod(stage, root+f'/Hinge{i}', (x-.05, .683, .665), (x+.05, .683, .665), .014, 'black')
    # Real clamshell proportions: a second equally sized half rotated at its hinge.
    lid = UsdGeom.Xform.Define(stage, root+'/Lid')
    lid.AddTranslateOp().Set(Gf.Vec3d(0, .685, .667))
    lid.AddRotateXOp().Set(65)
    rounded_box(stage, root+'/Lid/Back', (0, .29, -.019), (.90, .58, .038), 'navy', radius=.065, bevel=.01, collision=True)
    shell(stage, root+'/Lid/Rim', (0, .29, -.025), (.90, .58), .060, 'navy')
    rounded_box(stage, root+'/Lid/Liner', (0, .29, .005), (.822, .502, .010), 'lining', radius=.035)
    outline_tube(stage, root+'/Lid/Zipper', (0, .29, .036), (.885, .565), .058, .0025, 'silver')
    # Sewn mesh organizer, zipper and fabric edge binding inside the lid.
    rounded_box(stage, root+'/Lid/PocketBacking', (0, .28, .012), (.68, .32, .007), 'mesh', radius=.02)
    outline_tube(stage, root+'/Lid/PocketSeam', (0, .28, .017), (.69, .33), .020, .0025, 'black')
    for i in range(33):
        x = -.32 + i*.020
        tube(stage, root+f'/Lid/MeshVertical{i}', [(x, .13, .017), (x, .43, .017)], .0007, 'lining')
    for i in range(16):
        y = .13 + i*.020
        tube(stage, root+f'/Lid/MeshHorizontal{i}', [(-.32, y, .017), (.32, y, .017)], .0007, 'lining')
    rod(stage, root+'/Lid/PocketZip', (-.32, .446, .020), (.32, .446, .020), .002, 'silver')
    rounded_box(stage, root+'/Lid/ZipPull', (.29, .436, .025), (.012, .026, .004), 'silver', radius=.004)
    for i, x in enumerate((-.395, .395)):
        tube(stage, root+f'/LidStay{i}', [(x, .58, .662), (x, .73, .86)], .006, 'black')
    # Flat compression straps stay at the sides, clear of the placement areas.
    for i, x in enumerate((-.392, .392)):
        rounded_box(stage, root+f'/CompressionStrap{i}', (x, .40, .562), (.023, .41, .004), 'black', radius=.003)
        rounded_box(stage, root+f'/Buckle{i}', (x, .40, .568), (.030, .035, .010), 'silver', radius=.006)


SHIRT = [(-.29,-.5),(.29,-.5),(.29,.02),(.42,-.02),(.50,.24),(.28,.43),
         (.15,.5),(.12,.37),(0,.33),(-.12,.37),(-.15,.5),(-.28,.43),(-.50,.24),(-.42,-.02),(-.29,.02)]
JACKET = [(-.27,-.5),(.27,-.5),(.27,.03),(.37,-.34),(.50,-.28),(.45,.19),
          (.29,.42),(.14,.5),(.10,.39),(0,.35),(-.10,.39),(-.14,.5),(-.29,.42),
          (-.45,.19),(-.50,-.28),(-.37,-.34),(-.27,.03)]
PANTS = [(-.50,.5),(.50,.5),(.48,.13),(.40,-.50),(.055,-.50),(0,.05),
         (-.055,-.50),(-.40,-.50),(-.48,.13)]


def clothes(stage, root, kind, size):
    w, d, h = size
    material = {'shirt':'cotton', 'pants':'denim', 'jacket':'jacket_fabric'}[kind]
    shape = {'shirt':SHIRT, 'pants':PANTS, 'jacket':JACKET}[kind]
    garment(stage, root+'/Fabric', shape, size, material)
    z = h/2+.0006
    def seam(name, points, color='stitch', width=.0008):
        tube(stage, root+'/'+name.replace('-', 'Minus'), [(x*w, y*d, z) for x,y in points], width, color)
    if kind == 'shirt':
        seam('RibbedNeck', [(-.15,.47),(-.12,.35),(0,.31),(.12,.35),(.15,.47)], 'cotton_dark', .003)
        seam('Hem', [(-.27,-.46),(.27,-.46)], 'cotton_dark')
        seam('LeftCuff', [(-.48,.23),(-.41,.005)], 'cotton_dark', .0018)
        seam('RightCuff', [(.48,.23),(.41,.005)], 'cotton_dark', .0018)
        rounded_box(stage, root+'/ChestPocket', (.13*w,.13*d,z), (.052,.046,.002), 'cotton_dark', radius=.003, bevel=.0005)
        seam('PocketStitch', [(.04,.18),(.22,.18)], 'cotton')
    elif kind == 'pants':
        seam('Waistband', [(-.46,.42),(.46,.42)], 'stitch', .0012)
        seam('Fly', [(0,.40),(0,.16),(.055,.11)])
        seam('LeftPocket', [(-.40,.36),(-.23,.28),(-.13,.36)])
        seam('RightPocket', [(.40,.36),(.23,.28),(.13,.36)])
        for side in (-1,1):
            seam('Cuff'+str(side), [(side*.07,-.46),(side*.37,-.46)])
            seam('Inseam'+str(side), [(side*.04,.06),(side*.085,-.43)], 'denim_light')
            for i in range(3):
                x = side*(.15+i*.13)
                seam(f'BeltLoop{side}_{i}', [(x,.39),(x,.48)], 'denim_light', .0013)
        rod(stage, root+'/Button', (0,.43*d,z), (0,.43*d,z+.001), .003, 'silver')
    else:
        seam('ZipperTape', [(0,-.46),(0,.34)], 'black', .003)
        for i in range(24):
            y = -.45*d+i*.78*d/23
            rod(stage, root+f'/ZipperTooth{i}', (-.002,y,z+.001), (.002,y,z+.001), .0006, 'silver')
        rounded_box(stage, root+'/ZipperPull', (0,.16*d,z+.003), (.007,.016,.003), 'silver', radius=.002)
        for side in (-1,1):
            points = [(side*.02*w,.34*d,z+.001), (side*.14*w,.48*d,z+.001),
                      (side*.24*w,.30*d,z+.003), (side*.10*w,.22*d,z+.003)]
            mesh(stage, root+'/Collar'+('Left' if side < 0 else 'Right'), points, [(0,1,2,3)], 'jacket_trim')
            seam('Pocket'+str(side), [(side*.09,-.19),(side*.22,-.13)], 'black', .002)
            seam('Cuff'+str(side), [(side*.38,-.30),(side*.48,-.25)], 'jacket_trim', .003)
        seam('BottomBand', [(-.25,-.46),(.25,-.46)], 'jacket_trim', .002)


def wallet(stage, root, size):
    w,d,h = size
    rounded_box(stage, root+'/LeatherBody', (0,0,-.001), (w,d,h-.002), 'leather', radius=.009, bevel=.003, collision=True)
    outline_tube(stage, root+'/Stitching', (0,0,h/2-.001), (w-.012,d-.012), .006, .0006, 'stitch')
    tube(stage, root+'/Fold', [(-w/2+.002,-d*.32,0),(-w/2+.002,d*.32,0)], .002, 'leather_light')
    rounded_box(stage, root+'/Closure', (.031,0,h/2), (.035,.022,.003), 'leather_light', radius=.003)
    rod(stage, root+'/Snap', (.038,0,h/2), (.038,0,h/2+.001), .004, 'silver')


def charger(stage, root, size):
    # A two-pin wall adapter with a separate, coiled USB lead in the same rigid item.
    rounded_box(stage, root+'/Adapter', (-.022,0,-.0025), (.066,.062,.04), 'white', radius=.009, bevel=.006, collision=True)
    for i, y in enumerate((-.014,.014)):
        rounded_box(stage, root+f'/Prong{i}', (-.062,y,-.002), (.016,.004,.011), 'silver', radius=.001, bevel=.0005)
    rounded_box(stage, root+'/USBPort', (.011,0,.005), (.0015,.018,.007), 'black', radius=.0007, bevel=.0002)
    for turn in range(3):
        tube(stage, root+f'/CoiledCable{turn}', [(.041+.022*math.cos(a*math.tau/60),
             .027*math.sin(a*math.tau/60), -.018+turn*.004) for a in range(60)], .0017, 'white', True)
    tube(stage, root+'/Lead', [(.011,0,.005),(.025,-.017,-.014),(.050,-.03,-.014)], .0017, 'white')
    rounded_box(stage, root+'/USBPlug', (.05,-.030,-.014), (.019,.009,.007), 'silver', radius=.001)


def bottle(stage, root, center, radius, height, material, pump=False):
    x,y,z = center
    rings = []
    for r, level in ((radius*.85,0),(radius,.006),(radius,height*.72),
                     (radius*.62,height*.87),(radius*.48,height*.88)):
        rings.append([(x+r*math.cos(a*math.tau/48),y+r*math.sin(a*math.tau/48),z+level) for a in range(48)])
    body = loft(stage, root+'/Body', rings, material, cap=True, collision=True)
    UsdPhysics.MeshCollisionAPI.Apply(body.GetPrim()).CreateApproximationAttr('convexHull')
    rod(stage, root+'/Cap', (x,y,z+height*.86), (x,y,z+height), radius*.56, 'white')
    rounded_box(stage, root+'/Label', (x,y-radius-.0005,z+height*.44), (radius*1.30,.002,height*.33), 'ivory', radius=.0008)
    for i in range(3):
        rounded_box(stage, root+f'/LabelLine{i}', (x,y-radius-.0017,z+height*(.39+i*.065)),
                    (radius*.75,.0005,.0015), 'teal', radius=.0002, bevel=.0001)
    if pump:
        rod(stage, root+'/PumpStem', (x,y,z+height), (x,y,z+height+.012), .004, 'silver')
        rounded_box(stage, root+'/PumpHead', (x,y-.007,z+height+.014), (.026,.035,.008), 'white', radius=.004)


def toiletries(stage, root, size):
    # One rigid toiletry kit: a low open pouch, lotion pump, cosmetic bottle and tube.
    w,d,h = size
    bottom = -h/2
    rounded_box(stage, root+'/PouchBase', (0,0,bottom+.015), (w,d,.030), 'pouch', radius=.017, bevel=.005, collision=True)
    for i, y in enumerate((-d/2+.004,d/2-.004)):
        rounded_box(stage, root+f'/PouchWall{i}', (0,y,bottom+.030), (w-.008,.008,.036), 'pouch', radius=.003, collision=True)
    for i,x in enumerate((-w/2+.004,w/2-.004)):
        rounded_box(stage, root+f'/PouchEnd{i}', (x,0,bottom+.030), (.008,d-.01,.036), 'pouch', radius=.003)
    outline_tube(stage, root+'/PouchZipper', (0,0,bottom+.049), (w-.008,d-.008), .014, .0012, 'silver')
    bottle(stage, root+'/Lotion', (-.046,.003,bottom+.025), .026, .127, 'bottle_teal', True)
    bottle(stage, root+'/Cosmetic', (.014,-.015,bottom+.025), .021, .098, 'peach')
    rounded_box(stage, root+'/SunscreenTube', (.050,.024,bottom+.080), (.034,.022,.10), 'ivory', radius=.009, bevel=.007, collision=True)
    rounded_box(stage, root+'/SunscreenCap', (.050,.024,bottom+.027), (.031,.022,.015), 'peach', radius=.004)
    rounded_box(stage, root+'/TubeLabel', (.050,.011,bottom+.082), (.023,.002,.030), 'peach', radius=.0008)
