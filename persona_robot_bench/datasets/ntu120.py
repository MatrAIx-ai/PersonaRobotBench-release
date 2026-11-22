from .base import ManifestDataset
from pathlib import Path

class NTU120Dataset(ManifestDataset):
    name = "ntu120"
    display_names = ("NTU RGB+D 120",)
    route = "C"

    @staticmethod
    def read_skeleton(path):
        """Strict one-actor Kinect parser; fail rather than invent actor association."""
        lines = iter(Path(path).read_text().splitlines())
        positions, tracking = [], []
        body_id = None
        try:
            frames = int(next(lines))
            if not 4 <= frames <= 100000:
                raise ValueError("Unexpected skeleton frame count")
            for _ in range(frames):
                if int(next(lines)) != 1:
                    raise ValueError("Pilot parser requires one body per frame")
                body = next(lines).split()
                if len(body) != 10:
                    raise ValueError("Malformed Kinect body information")
                if body_id is not None and body[0] != body_id:
                    raise ValueError("Changing body ID requires explicit actor association")
                body_id = body[0]
                if int(next(lines)) != 25:
                    raise ValueError("Expected 25 Kinect joints")
                joints, states = [], []
                for _ in range(25):
                    fields = [float(x) for x in next(lines).split()]
                    if len(fields) != 12:
                        raise ValueError("Expected twelve fields per Kinect joint")
                    joints.append(fields[:3])
                    states.append(int(fields[-1]))
                positions.append(joints)
                tracking.append(states)
            if any(line.strip() for line in lines):
                raise ValueError("Unexpected trailing skeleton data")
        except StopIteration as error:
            raise ValueError("Truncated skeleton file") from error
        return positions, tracking
