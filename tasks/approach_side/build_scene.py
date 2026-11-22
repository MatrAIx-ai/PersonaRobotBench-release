"""Home office: a user seated at a desk (static mannequin), a side table with a coaster on the user's right,
and a water bottle on a cabinet about 2.5 m behind the chair."""
from pathlib import Path
import sys
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from scripts.task_kit_scene import Builder

HERE = Path(__file__).resolve().parent
builder = Builder(HERE)


def scene(b):
    cfg = b.config
    # Desk against the wall (top 0.74 m), x -0.5..0.5, y 0.75..1.35, with keyboard and monitor.
    b.table("/World/Desk", (0, 1.05, 0), 1.0, 0.6, 0.74, "wood", "metal")
    b.xform("/World/DeskItems")
    b.cube("/World/DeskItems/Keyboard", (0, 0.92, 0.75), (0.44, 0.14, 0.02), "black", True)
    b.cube("/World/DeskItems/MonitorStand", (0, 1.24, 0.80), (0.06, 0.06, 0.12), "metal", True)
    b.cube("/World/DeskItems/Monitor", (0, 1.22, 1.02), (0.56, 0.03, 0.34), "black", True)
    b.cube("/World/DeskItems/Webcam", (0, 1.21, 1.205), (0.08, 0.04, 0.03), "metal", False)
    b.cube("/World/Walls/Front", (0.3, 1.43, 1.2), (4.4, 0.06, 2.4), "cream", True)
    b.cube("/World/Walls/Back", (0.3, -2.52, 1.2), (4.4, 0.06, 2.4), "cream", True)
    # Desk chair facing +Y with the seated user (static mannequin with colliders).
    b.xform("/World/Chair")
    b.cube("/World/Chair/Seat", (0, 0.30, 0.44), (0.50, 0.48, 0.06), "black", True)
    b.cube("/World/Chair/Back", (0, 0.04, 0.76), (0.50, 0.04, 0.58), "black", True)
    b.cylinder("/World/Chair/Post", (0, 0.30, 0.22), 0.03, 0.38, "metal", True)
    b.cube("/World/Chair/BaseX", (0, 0.30, 0.03), (0.56, 0.05, 0.04), "metal", True)
    b.cube("/World/Chair/BaseY", (0, 0.30, 0.03), (0.05, 0.56, 0.04), "metal", True)
    u = "/World/User"
    b.xform(u)
    b.cube(u+"/Torso", (0, 0.20, 0.78), (0.36, 0.22, 0.60), "blue", True)
    b.sphere(u+"/Head", (0, 0.22, 1.22), (0.22, 0.22, 0.24), "pink", True)
    for i, x in enumerate((-0.10, 0.10)):
        b.cube(u+f"/Thigh{i}", (x, 0.42, 0.53), (0.14, 0.42, 0.13), "grey", True)
        b.cube(u+f"/Shin{i}", (x, 0.64, 0.25), (0.11, 0.11, 0.48), "grey", True)
        b.cube(u+f"/Foot{i}", (x, 0.70, 0.03), (0.10, 0.22, 0.06), "black", True)
    for i, x in enumerate((-0.22, 0.22)):
        b.cube(u+f"/UpperArm{i}", (x, 0.25, 0.92), (0.08, 0.10, 0.28), "blue", True)
        b.cube(u+f"/Forearm{i}", (x * 0.9, 0.45, 0.80), (0.08, 0.36, 0.07), "pink", True)
    # Side table on the user's right, level with the shoulder line (top 0.78 m), with a coaster at (0.64, 0.30).
    b.table("/World/SideTable", (0.64, 0.30, 0), 0.36, 0.36, 0.78, "wood", "darkwood")
    b.cylinder("/World/Coaster", (0.64, 0.30, 0.7825), 0.05, 0.005, "terracotta", True)
    # Cabinet about 2.5 m behind the chair (top 0.90 m), x 0.0..0.8, y -2.45..-2.05.
    b.xform("/World/Cabinet")
    b.cube("/World/Cabinet/Body", (0.4, -2.25, 0.44), (0.8, 0.4, 0.88), "white", True)
    b.cube("/World/Cabinet/Top", (0.4, -2.25, 0.89), (0.82, 0.42, 0.02), "darkwood", True)
    for name, obj in cfg["objects"].items():
        q = obj["prim_path"]
        b.rigid(q, obj["initial_position"], obj["mass"], obj.get("initial_orientation_wxyz", (1, 0, 0, 0)))
        b.cylinder(q+"/Body", (0, 0, -0.025), 0.035, 0.17, "glass", True)
        b.cylinder(q+"/Shoulder", (0, 0, 0.075), 0.026, 0.03, "glass", True)
        b.cylinder(q+"/Cap", (0, 0, 0.1), 0.02, 0.02, "blue", True)
        b.cylinder(q+"/Label", (0, 0, -0.03), 0.036, 0.07, "teal", False)


def apply_reference(stage, persona):
    builder.apply_reference(stage, persona)


if __name__ == "__main__":
    builder.build(scene)
