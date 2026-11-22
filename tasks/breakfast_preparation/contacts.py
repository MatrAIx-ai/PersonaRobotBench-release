"""Persistent robot-food collider pairs, including sleeping contacts."""
class FoodContacts:
    def __init__(self, food_paths):
        self.food_paths = set(food_paths)
        self.pairs = {}
        self.subscription = None

    def update(self, event, actor0, actor1, collider0, collider1):
        actors = (actor0, actor1)
        food = next((a for a in actors if a in self.food_paths), None)
        if food is None or not any(a.startswith('/World/Robot/') for a in actors):
            return
        pair = tuple(sorted(((actor0, str(collider0)), (actor1, str(collider1)))))
        if event == 'lost':
            self.pairs.pop(pair, None)
        elif event in ('found', 'persist'):
            self.pairs[pair] = food

    def touching(self, food_path):
        return food_path in self.pairs.values()

    def connect(self):
        from omni.physx import get_physx_simulation_interface
        self.subscription = get_physx_simulation_interface().subscribe_contact_report_events(self._on_report)

    def _on_report(self, headers, data):
        from omni.physx.bindings._physx import ContactEventType
        from pxr import PhysicsSchemaTools
        names = {ContactEventType.CONTACT_FOUND: 'found', ContactEventType.CONTACT_PERSIST: 'persist',
                 ContactEventType.CONTACT_LOST: 'lost'}
        for header in headers:
            self.update(names.get(header.type),
                        str(PhysicsSchemaTools.intToSdfPath(header.actor0)),
                        str(PhysicsSchemaTools.intToSdfPath(header.actor1)),
                        header.collider0, header.collider1)
