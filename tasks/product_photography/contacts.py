"""Native camera contact lifecycle, retaining pairs while PhysX sleeps."""
from tasks.beverage_selection._support.global_contacts import GlobalRobotContacts

class CameraContactPairs:
    def __init__(self):
        self.pairs = {}

    def update(self, events):
        for event in events:
            actors = event['actors']
            if '/World/Objects/camera' not in actors:
                continue
            key = tuple(sorted(zip(actors, event['colliders'])))
            if event['type'] == 'lost':
                self.pairs.pop(key, None)
            elif event['type'] in ('found', 'persist'):
                self.pairs[key] = actors

    def grasped(self):
        from tasks.product_photography.execution_evidence import bilateral
        return bilateral([{'actors': actors, 'impulse_Ns': 1.} for actors in self.pairs.values()])

class CameraContacts(GlobalRobotContacts):
    def __init__(self):
        self.lifecycle = []
        self.pairs = CameraContactPairs()
        super().__init__()

    def begin(self, phase, step):
        super().begin(phase, step)
        self.lifecycle = []

    def receive(self, headers, data):
        super().receive(headers, data)
        from omni.physx.bindings._physx import ContactEventType
        from pxr import PhysicsSchemaTools
        names = {ContactEventType.CONTACT_FOUND: 'found', ContactEventType.CONTACT_PERSIST: 'persist',
                 ContactEventType.CONTACT_LOST: 'lost'}
        events = []
        for header in headers:
            actors = [str(PhysicsSchemaTools.intToSdfPath(a)) for a in (header.actor0, header.actor1)]
            if '/World/Objects/camera' not in actors or not any(a.startswith('/World/Robot/') for a in actors):
                continue
            event_type = names.get(header.type)
            if event_type is not None:
                events.append({'type': event_type, 'actors': actors,
                               'colliders': [str(header.collider0), str(header.collider1)]})
        self.lifecycle.extend(events)
        self.pairs.update(events)
