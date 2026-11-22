"""Physical primitive scenes for transfer-route, label, support, and cup-grasp tasks."""
from pxr import Sdf, UsdGeom
from scripts.task_kit_scene import Builder


class TransferBuilder(Builder):
    def scene(self, b):
        cfg = self.config
        surface = cfg["transfer"]["surface_z"]
        b.table("/World/Worktable", (0, 0, 0), 1.2, .9, surface)
        for name, color in (("Start", "blue"), ("Target", "green")):
            key = "initial_position" if name == "Start" else "target_position"
            p = next(iter(cfg["objects"].values()))[key]
            # Thin visual markers: no raised collider that would obstruct sliding.
            for suffix, offset, size in (
                ("Left", (-.105, 0), (.008, .2, .0005)),
                ("Right", (.105, 0), (.008, .2, .0005)),
                ("Front", (0, -.1), (.218, .008, .0005)),
                ("Back", (0, .1), (.218, .008, .0005)),
            ):
                b.cube("/World/Markers/"+name+suffix, (p[0]+offset[0], p[1]+offset[1], surface+.0004), size, color)
        if "obstacle" in cfg:
            obstacle = cfg["obstacle"]
            b.cube("/World/Obstacle", obstacle["center"], obstacle["size"], "orange", True)
        obj = next(iter(cfg["objects"].values()))
        body = b.rigid(obj["prim_path"], obj["initial_position"], obj["mass"], obj["initial_orientation_wxyz"])
        body.GetPrim().AddAppliedSchema("PhysxContactReportAPI")
        body.GetPrim().CreateAttribute("physxContactReport:threshold", Sdf.ValueTypeNames.Float).Set(0.)
        for path, collider in cfg["contact_colliders"].items():
            color = "teal" if collider["region"] == "body" else "blue"
            if collider["shape"] == "box":
                shape = b.cube(path, collider["center"], collider["size"], color, True, yaw=collider.get("yaw_deg", 0))
            else:
                shape = b.cylinder(path, collider["center"], collider["radius"], collider["height"], color, True)
            shape.GetPrim().CreateAttribute("persona:graspRegion", Sdf.ValueTypeNames.String).Set(collider["region"])
        if cfg["task_type"] == "transport_orientation":
            path = obj["prim_path"]
            b.cube(path+"/Label", (0, -.0504, 0), (.075, .0008, .055), "white")
            # High-contrast bars make the user-facing surface visible in camera observations.
            for i in range(5):
                b.cube(path+f"/LabelBar{i}", (-.026+i*.013, -.051, 0), (.005, .0006, .032), "black")
        # The user marker establishes left/right and label facing without blocking the workspace.
        b.cylinder("/World/UserPositionMarker", (0, -.9, .001), .14, .002, "purple")

    def build(self):
        super().build(self.scene)
