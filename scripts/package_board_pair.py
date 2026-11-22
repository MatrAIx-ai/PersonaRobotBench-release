"""Stage the verified pair; preserve previous frozen releases and source motions."""
import argparse
import gzip
import json
from pathlib import Path
import shutil
import tarfile


def main(root, output):
    report = json.loads((root/'outputs/board_shared_v5_verification.json').read_text())
    assert report['passed_count'] == 2, 'Both paired references must pass for this publication route'
    output.mkdir(exist_ok=False)
    for n in (177, 197):
        relative = Path(f'motion_player/interaction/{n}_board_shared_v5')
        scene = root/relative
        destination = output/relative
        destination.mkdir(parents=True)
        for source in scene.iterdir():
            if source.is_file():
                shutil.copyfile(source, destination/source.name)
        for tag in [f'{n}_board_shared_v5', f'{n}_board_shared_v5_no_action']:
            source_folder = root/'outputs/contact_transfer'/tag
            target = destination/'evidence'/tag
            for source in source_folder.rglob('*'):
                if not source.is_file() or source.suffix == '.log' or 'review_overrides' in source.as_posix():
                    continue
                if source.name in ['preview.gif', 'scene_tested.usda', 'review_session.json']:
                    continue
                dest = target/source.relative_to(source_folder)
                dest.parent.mkdir(parents=True, exist_ok=True)
                if source.name in ['trace.json', 'measurements.json', 'scorer_input.json']:
                    with source.open('rb') as src, gzip.open(str(dest)+'.gz', 'wb', compresslevel=6) as dst:
                        shutil.copyfileobj(src, dst)
                else:
                    shutil.copyfile(source, dest)
        spec = json.loads((destination/'scene.json').read_text())
        spec['contact_transfer']['validation'] = 'CS01_PAIRED_CONTACT_VERIFIED'
        spec['contact_transfer']['validation_evidence'] = (relative/'evidence'/f'{n}_board_shared_v5').as_posix()
        spec['contact_transfer']['validation_metadata_note'] = 'Post-test status only; evidence/scene_tested.json freezes the runtime input. Physics, thresholds and controller plans are unchanged.'
        (destination/'scene.json').write_text(json.dumps(spec, indent=2)+'\n')
    destination = output/'reports/board_shared_v5_verification.json'
    destination.parent.mkdir(parents=True)
    shutil.copyfile(root/'outputs/board_shared_v5_verification.json', destination)
    for name in ['unify_board_pair.py', 'verify_board_pair.py', 'package_board_pair.py']:
        dest = output/'scripts'/name
        dest.parent.mkdir(exist_ok=True)
        shutil.copyfile(root/'scripts'/name, dest)
    archive = output.with_suffix('.tar.gz')
    with tarfile.open(archive, 'w:gz', compresslevel=3) as tar:
        for source in sorted(output.rglob('*')):
            if source.is_file():
                tar.add(source, arcname=source.relative_to(output), recursive=False)
    print(archive, archive.stat().st_size, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    main(a.root.resolve(), a.output.resolve())
