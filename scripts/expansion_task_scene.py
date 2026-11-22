"""Configuration-authored compound rigid objects for tasks 95–107."""
from scripts.setup_task_scene import SetupBuilder


class ExpansionBuilder(SetupBuilder):
    def primitive(self, path, spec):
        kind = spec.get("kind", "cube")
        if kind == "ring":
            self.xform(path)
            self.ring(path, spec.get("position", [0, 0, 0]), spec["radius"],
                      spec["height"], spec.get("color", "metal"),
                      segments=spec.get("segments", 24), thickness=spec.get("thickness", .006),
                      collision=spec.get("collision", True))
        elif kind == "cone":
            self.cone(path, spec.get("position", [0, 0, 0]), spec["radius"],
                      spec["height"], spec.get("color", "metal"),
                      spec.get("collision", True), spec.get("axis", "Z"))
        else:
            super().primitive(path, spec)

    def object_shape(self, path, obj):
        if "geometry" not in obj:
            return super().object_shape(path, obj)
        for index, part in enumerate(obj["geometry"]):
            self.primitive(path + "/Part" + str(index), part)
        if obj.get("label"):
            self.label(path, obj["label"], obj["size"])
