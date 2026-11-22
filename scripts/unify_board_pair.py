"""Build a common physical initial state for 177/197; retain source provenance.

The two authored references use different item orders. Neither replays or
claims manipulation success for the immutable source demonstration.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import shutil


def build(root):
    base = root / 'motion_player/interaction'
    canonical = base / '177_fixture'
    common = json.loads((canonical / 'scene.json').read_text())
    fields = ['initial_joint_positions_rad', 'locked_joint_names',
              'robot_grounding_translation_z_m', 'robot_base_orientation',
              'source_root_quaternion_wxyz', 'objects', 'supports', 'regions',
              'goals', 'initial_furniture_clearance', 'cutting_board', 'residue']
    for number in (177, 197):
        source = base / f'{number}_fixture'
        target = base / f'{number}_board_shared_v5'
        assert not (target/'scene.json').exists(), 'Do not overwrite an existing candidate'
        target.mkdir(exist_ok=True)
        spec = json.loads((source / 'scene.json').read_text())
        original_config = copy.deepcopy(spec['config'])
        for name in ['initial.usda', 'criteria.json', 'criteria.txt',
                     'criteria.html', 'motion.npz', 'bound_config.json']:
            shutil.copyfile((canonical if name == 'initial.usda' else source) / name, target / name)
        for key in fields:
            spec[key] = copy.deepcopy(common[key])
        spec['contact_transfer'] = copy.deepcopy(common['contact_transfer'])
        spec['contact_transfer'].pop('validation_metadata_note', None)
        spec['contact_transfer']['validation'] = 'UNTESTED_SHARED_INITIAL_STATE'
        if number == 197:
            spec['contact_transfer']['plans'].reverse()
        spec['scene_revision'] = 5
        spec['shared_initial_state'] = {
            'pair': [177, 197], 'canonical_physical_scene': '177_fixture',
            'robot_and_objects_exact_same_usd': True,
            'item_order': [p['object'] for p in spec['contact_transfer']['plans']],
            'scope': 'Authored contact reference, not original source-motion execution'}
        spec['assumptions'].append('177 and 197 share byte-identical physical initial USD, object orientations, base pose and joint positions. Authored contact references differ in item order; original source motion and success thresholds remain unchanged.')
        spec['scene_sha256'] = hashlib.sha256((target / 'initial.usda').read_bytes()).hexdigest()
        assert spec['config'] == original_config
        assert (target/'motion.npz').read_bytes() == (source/'motion.npz').read_bytes()
        spec['shared_initial_state']['packaged_motion_sha256'] = hashlib.sha256((target/'motion.npz').read_bytes()).hexdigest()
        (target/'scene.json').write_text(json.dumps(spec, indent=2)+'\n')
        print(number, spec['scene_sha256'], spec['shared_initial_state']['item_order'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    build(parser.parse_args().root.resolve())
