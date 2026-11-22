"""Run a contract's scripted controls on the kinematic emulator (joints follow targets exactly; CPU only).

usage (from the worktree root): python scripts/tools/emulate_controls.py <contract.json> <new scene dir> [mode ...]
Checks skill and checker logic only; physical controls and Astra episodes run in Isaac.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path.cwd() / 'scripts'))
import components_sign_humanoid as H  # noqa: E402
from components_sign_humanoid_kinematics import HandModel, forward, joint_graph  # noqa: E402
from components_sign_humanoid_metrics import measurements, score, score_contact, score_contact_motion, score_contact_sequence, score_index_stroke, score_neutral_twist, score_swing, score_two_hand_opening, score_two_hand_shake, score_circle, score_location_hold, score_face_stroke, score_two_hand_rest, score_two_hand_circle, score_two_hand_orbit_land, score_two_hand_depart, score_two_hand_forearm_pass, score_two_hand_alternate, score_two_hand_forearm_rest, score_two_hand_high_rest, score_two_hand_palm_stroke, score_two_hand_arc_meet  # noqa: E402
from components_sign_humanoid_metrics import score_handshape_face_stroke, score_site_squeeze, score_site_turn_away  # noqa: E402
from components_sign_humanoid_metrics import score_lateral_shake, score_palm_offer, score_site_carry, score_two_hand_lower  # noqa: E402
from components_sign_humanoid_metrics import score_point_stroke_down, score_two_hand_wrist_cross  # noqa: E402
from components_sign_humanoid_metrics import score_neutral_stroke_down, score_two_hand_site_palm_stroke  # noqa: E402
from components_sign_humanoid_metrics import score_two_hand_book  # noqa: E402
from components_sign_humanoid_scene import build_scene  # noqa: E402

SCORERS = {'thumb_contact': score_contact, 'thumb_contact_sequence': score_contact_sequence, 'index_stroke': score_index_stroke,
           'contact_motion': score_contact_motion, 'site_contact': score_contact,
           'neutral_swing': score_swing, 'neutral_twist': score_neutral_twist, 'two_hand_opening': score_two_hand_opening,
           'two_hand_shake': score_two_hand_shake, 'location_circle': score_circle, 'location_hold': score_location_hold,
           'face_stroke': score_face_stroke, 'two_hand_rest': score_two_hand_rest,
           'two_hand_circle': score_two_hand_circle, 'two_hand_orbit_land': score_two_hand_orbit_land,
           'two_hand_depart': score_two_hand_depart, 'two_hand_forearm_pass': score_two_hand_forearm_pass,
           'two_hand_alternate': score_two_hand_alternate, 'two_hand_forearm_rest': score_two_hand_forearm_rest,
           'two_hand_high_rest': score_two_hand_high_rest, 'two_hand_palm_stroke': score_two_hand_palm_stroke,
           'two_hand_arc_meet': score_two_hand_arc_meet, 'site_turn_away': score_site_turn_away,
           'handshape_face_stroke': score_handshape_face_stroke, 'site_squeeze': score_site_squeeze,
           'neutral_shake': score_lateral_shake, 'site_offer': score_palm_offer, 'two_hand_lower': score_two_hand_lower,
           'site_carry': score_site_carry, 'point_stroke_down': score_point_stroke_down,
           'two_hand_wrist_cross': score_two_hand_wrist_cross, 'two_hand_site_palm_stroke': score_two_hand_site_palm_stroke,
           'neutral_stroke_down': score_neutral_stroke_down, 'two_hand_book': score_two_hand_book}


class Emulator:
    """Same stand-in as tests/test_sign_humanoid.py: one sample every 8 ticks at 240 Hz."""

    def __init__(self, spec, model, hz=240):
        self.spec, self.model, self.hz = spec, model, hz
        self.names = list(model.model['limits'])
        self.q = np.zeros(len(self.names))
        self.clock, self.tick, self.phase = 0., 0, 'initial_settle'
        self.trace, self.measured = [], []
        self.paths = set(spec['links'].values())

    def sample(self):
        poses = forward(self.model.model, dict(zip(self.names, self.q.tolist())))
        bodies = {p: {'position': m[:3, 3].tolist(), 'quaternion_wxyz': Rotation.from_matrix(m[:3, :3]).as_quat()[[3, 0, 1, 2]].tolist()}
                  for p, m in poses.items() if p in self.paths}
        frame = {'t': self.clock, 'phase': self.phase, 'joint_positions_rad': self.q.tolist(), 'bodies': bodies}
        if not self.trace or self.clock > self.trace[-1]['t'] + 1e-9:
            self.trace.append(frame)
            if self.phase != 'initial_settle':
                self.measured.append(measurements(frame, self.spec))
        return frame

    def advance(self, command, label):
        self.phase, self.q = label, np.asarray(command, float).copy()
        self.clock += 1 / self.hz
        self.tick += 1
        if self.tick % 8 == 0:
            self.sample()


def main():
    contract_path, scene = Path(sys.argv[1]), Path(sys.argv[2])
    contract = json.loads(contract_path.read_text())
    scene.mkdir(parents=True, exist_ok=False)
    spec = build_scene(scene / 'initial.usda', two_hands=contract.get('hands') in ('mirrored', 'two'),
                       face_visor=contract.get('scene', {}).get('face_visor'), extra_sites=contract.get('scene', {}).get('extra_sites'))
    from pxr import Usd
    model = HandModel(joint_graph(Usd.Stage.Open(str(scene / 'initial.usda')), spec['links']['pelvis']), spec['links'])
    scorer = SCORERS.get(contract.get('family'), score)
    probe = H.SignHumanoidEnvironment(Emulator(spec, model).names, lambda: np.zeros(len(model.model['limits'])), None, None,
                                      spec, model, contract, scene, 240)
    bad = 0
    for mode in sys.argv[3:] or list(probe.controls):
        emu = Emulator(spec, model)
        for _ in range(emu.hz):
            emu.advance(emu.q, 'initial_settle')
        emu.sample()
        env = H.SignHumanoidEnvironment(emu.names, lambda: emu.q, emu.advance, emu.sample, spec, model, contract, scene, emu.hz)
        H.run_scripted(env, mode, lambda: emu.clock)
        s = scorer(emu.measured, contract['criteria'], [model.model['limits'][n] for n in emu.names])
        want = contract['controls_required'][mode]
        bad += s['outcome'] != want
        failed_actions = [f"{e['action']['skill']}:{e['action']['object']}:{e['result'].get('reason', '')[:50]}"
                          for e in env.events if e['result']['status'] != 'success']
        contacts = [(c.get('site', contract['criteria'].get('contact_site')), round(c['start_s'], 2), round(c['min_normal_m'] * 1000, 1))
                    for c in s.get('contacts', [])]
        print(f"{mode:24s} {s['outcome']:5s} want {want:4s} {'OK' if s['outcome'] == want else 'MISMATCH'} "
              f"failed_checks={[k for k, v in s.get('checks', {}).items() if not v]} contacts={contacts} "
              f"step_events={[(e['site'], len(e['events'])) for e in s.get('step_events', [])]} "
              f"strokes={[(round(x['start_y_m'], 3), round(x['end_y_m'], 3), round(x['max_surface_gap_m'] * 1000, 1)) for x in s.get('strokes', [])]} handshape={s.get('fraction_handshape')} depth={s.get('min_hand_hull_distance_m', 0) * 1000:.1f}mm failed_actions={failed_actions}",
              flush=True)
    print('EMULATOR', 'ALL AS REQUIRED' if not bad else f'{bad} MISMATCHES')
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
