"""Shared offline geometry checks for drafts; not an infra_core interface."""
import math
from scripts.persona_task_logic import TaskLogic, rotation, edge_distance

class DraftTask(TaskLogic):
    def validate_state(self, state):
        boxes = {}
        for name, cfg in self.config['objects'].items():
            pose = state[name]
            p = pose['position']
            if len(p) != 3 or not all(math.isfinite(float(x)) for x in p):
                raise ValueError('Invalid position: ' + name)
            r = rotation(pose['orientation_wxyz'])
            half = [sum(abs(r[i][j])*cfg['size'][j]/2 for j in range(3)) for i in range(3)]
            boxes[name] = ([p[i]-half[i] for i in range(3)], [p[i]+half[i] for i in range(3)])
        return boxes

    def matches(self, state, name, target):
        cfg = self.config['evaluation']
        distance = math.dist(state[name]['position'], target['position'])
        a, b = rotation(state[name]['orientation_wxyz']), rotation(target['orientation_wxyz'])
        cosine = (sum(a[i][j]*b[i][j] for i in range(3) for j in range(3))-1)/2
        return distance <= cfg['position_tolerance_m'] and cosine >= math.cos(math.radians(cfg['orientation_tolerance_deg']))

    def layout(self, state, persona):
        return all(self.matches(state, n, pose) for n, pose in self.reference_state(persona).items())

    def layout_progress(self, state):
        initial = self.initial_state()
        scores = []
        for persona in self.personas:
            targets = self.reference_state(persona)
            changed = [n for n in targets if not self.matches(initial, n, targets[n])]
            scores.append(sum(self.matches(state, n, targets[n]) for n in changed)/max(1, len(changed)))
        return max(scores)

    def supported_separate(self, state, boxes):
        for name, box in boxes.items():
            cfg = self.config['objects'][name]
            if abs(box[0][2] - cfg.get('support_z', .8)) > .015:
                return False
            if any(box[0][i] < self.config['table']['min_xy'][i] or box[1][i] > self.config['table']['max_xy'][i] for i in range(2)):
                return False
        names = list(boxes)
        return all(edge_distance(boxes[a], boxes[b]) > .001 for i, a in enumerate(names) for b in names[i+1:])

    def result(self, persona, checks, progress, scope):
        return {'success': all(checks.values()), 'persona': persona, 'checks': checks,
                'metrics': {'progress': max(0., min(1., progress))}, 'evaluation_scope': scope}

    def invalid(self, exc):
        return {'success': False, 'checks': {'valid_state': False}, 'metrics': {'progress': 0.}, 'error': str(exc)}
