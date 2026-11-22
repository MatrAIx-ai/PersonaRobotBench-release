"""Native PhysX actor-pair observations for temporal task adapters.

Only contact reports produce observations. A policy cannot submit events here.
The report keeps measured positions, normals and impulse/dt rather than inferring
contacts from object proximity or authored goal poses.
"""
from __future__ import annotations

import math


def finite_vector(value):
    result = [float(value[i]) for i in range(3)]
    if not all(math.isfinite(x) for x in result):
        raise ValueError('Non-finite PhysX contact vector')
    return result


def norm(value):
    return math.sqrt(sum(x * x for x in value))


def matching_path(path, prefix):
    return path == prefix or path.startswith(prefix.rstrip('/') + '/')


class ActorContactLedger:
    """Subscribe once, retain per-step raw contacts and surface decoding errors."""

    def __init__(self, stage, observed_paths, physics_dt):
        from pxr import PhysicsSchemaTools, PhysxSchema
        import omni.physx
        self.dt = float(physics_dt)
        if not math.isfinite(self.dt) or self.dt <= 0:
            raise ValueError('Positive physics timestep required')
        self.paths = tuple(observed_paths)
        self.decode_path = PhysicsSchemaTools.intToSdfPath
        self.contacts = []
        self.error = None
        self.report_count = 0
        self.step_index = 0
        self.time_s = 0.
        if not self.paths:
            raise ValueError('At least one measured actor is required')
        for path in self.paths:
            prim = stage.GetPrimAtPath(path)
            if not prim or not prim.IsValid():
                raise ValueError(f'Missing measured contact actor: {path}')
            PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.)
        self.subscription = omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(self._on_contact)
        if self.subscription is None:
            raise RuntimeError('PhysX contact subscription is unavailable')

    def begin_step(self, step_index):
        if self.error:
            raise RuntimeError(self.error)
        self.step_index = int(step_index)
        self.time_s = self.step_index * self.dt
        self.contacts = []

    def _on_contact(self, headers, data):
        try:
            for header in headers:
                a = str(self.decode_path(header.actor0))
                b = str(self.decode_path(header.actor1))
                if not any(matching_path(p, wanted) for wanted in self.paths for p in (a, b)):
                    continue
                first, count = int(header.contact_data_offset), int(header.num_contact_data)
                for contact in data[first:first + count]:
                    impulse = finite_vector(contact.impulse)
                    normal = finite_vector(contact.normal)
                    position = finite_vector(contact.position)
                    length = norm(normal)
                    if length <= 1e-9:
                        raise ValueError('Zero PhysX contact normal')
                    self.contacts.append({'actor0': a, 'actor1': b, 'position': position,
                                          'normal': [x / length for x in normal],
                                          'impulse_ns': impulse, 'force_n': norm(impulse) / self.dt,
                                          'normal_force_n': abs(sum(impulse[i] * normal[i] / length
                                                                    for i in range(3))) / self.dt,
                                          'step': self.step_index, 'time_s': self.time_s})
                    self.report_count += 1
        except Exception as error:
            self.error = f'PhysX contact decoding failed: {type(error).__name__}: {error}'

    def observations(self):
        if self.error:
            raise RuntimeError(self.error)
        return [dict(row) for row in self.contacts]

    def between(self, body, other):
        return [row for row in self.observations()
                if ((matching_path(row['actor0'], body) and matching_path(row['actor1'], other))
                    or (matching_path(row['actor1'], body) and matching_path(row['actor0'], other)))]

    @staticmethod
    def normal_towards(row, position):
        """Resolve normal sign towards a measured body's centre, without changing its axis."""
        direction = [float(position[i]) - row['position'][i] for i in range(3)]
        sign = 1 if sum(a * b for a, b in zip(row['normal'], direction)) >= 0 else -1
        return [sign * v for v in row['normal']]

    def status(self):
        return {'source': 'native_physx_actor_pair_contact_report', 'subscription_attached': True,
                'physics_dt': self.dt, 'reports_observed': self.report_count,
                'decoding_error': self.error}
