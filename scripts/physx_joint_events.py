"""Measured PhysX joint-break events; no joint or object state edits."""
class JointBreakObserver:
    def __init__(self):
        import omni.physx
        from omni.physx.bindings._physx import SimulationEvent
        from pxr import PhysicsSchemaTools
        self.events=[];self.clock=0.;self.errors=[]
        self.stream=omni.physx.get_physx_interface().get_simulation_event_stream_v2()
        def callback(event):
            if event.type!=int(SimulationEvent.JOINT_BREAK):return
            try:
                pair=event.payload['jointPath'];path=str(PhysicsSchemaTools.decodeSdfPath(pair[0],pair[1]))
                self.events.append({'t':self.clock,'joint_path':path})
            except Exception as error:self.errors.append(repr(error))
        self.callback=callback;self.subscription=self.stream.create_subscription_to_pop(callback)
    def pump(self,clock):
        self.clock=float(clock);self.stream.pump()
        if self.errors:raise RuntimeError('Invalid joint-break telemetry: '+str(self.errors))
    def close(self):self.subscription=None
