"""Measured benchmark bridge for the whiteboard eraser and marks."""
from .runtime import MeasuredTask


class BenchmarkTask(MeasuredTask):
    def reset(self, persona=None, reset_objects=True):
        super().reset(persona, reset_objects)
        # IsaacBackend records time zero after its reset writes, before scored steps.
        self.trace, self.contacts, self.elapsed = [], [], 0.

    def before_step(self, dt):
        self.begin_step(dt)

    def record_step(self, dt, targets=None):
        super().record_step(dt)
