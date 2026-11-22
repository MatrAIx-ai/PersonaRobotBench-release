from pathlib import Path
import sys

sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from scripts.persona_scene_builder import configure, build, tool_pegboard_setup

configure(Path(__file__).resolve().parent)


def build_pegboard(stage):
    """Use the visible tool parts as colliders, leaving the handle graspable."""
    from pxr import Gf, UsdGeom, UsdPhysics
    from scripts.persona_scene_builder import CONFIG

    tool_pegboard_setup(stage)
    # The staging markers are children of the translated workbench.
    for marker, position in [('HookStaging', (-.78, .15, .703)),
                             ('ToolStaging', (.44, .12, .703))]:
        stage.GetPrimAtPath('/World/Workbench/' + marker).GetAttribute(
            'xformOp:translate').Set(Gf.Vec3d(*position))
    for cfg in CONFIG['objects'].values():
        if cfg['role'] != 'tool':
            continue
        path = cfg['prim_path']
        # A solid outer bounding box fills the empty space next to a handle,
        # pushing the fingers away before they can grasp the rendered tool.
        stage.RemovePrim(path + '/Collider')
        for part in stage.GetPrimAtPath(path).GetChildren():
            if part.IsA(UsdGeom.Gprim):
                UsdPhysics.CollisionAPI.Apply(part)


if __name__ == '__main__':
    build(Path(__file__).resolve().parent, scene_builder=build_pegboard)
