"""Download the optional studio character using the recorded NVIDIA URLs and hashes.

Run before replaying or auditing the Astra demo suite. Vendor files are ignored
by Git; the recorded manifest, source URL and license URL remain in the checkout.
"""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    folder = ROOT / 'assets/character'
    manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
    for entry in manifest['files']:
        relative = Path(entry['path'].replace('\\', '/'))
        target = (ROOT / relative).resolve()
        if not target.is_relative_to(folder.resolve()):
            raise ValueError('Character path escapes the asset directory')
        if not target.exists():
            if args.check_only:
                raise FileNotFoundError(target)
            with urllib.request.urlopen(entry['url'], timeout=120) as response:
                data = response.read()
            if len(data) != entry['bytes'] or hashlib.sha256(data).hexdigest() != entry['sha256']:
                raise ValueError('Downloaded asset does not match the recorded manifest: ' + str(relative))
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        if hashlib.sha256(target.read_bytes()).hexdigest() != entry['sha256']:
            raise ValueError('Existing asset differs from the recorded manifest: ' + str(relative))
        print('Verified', relative.as_posix())
    print('License information:', manifest['license_url'])


if __name__ == '__main__':
    main()
