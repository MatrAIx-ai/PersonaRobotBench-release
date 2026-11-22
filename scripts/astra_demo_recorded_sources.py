"""Resolve recorded source digests without relabeling historical code as current.

The publication's original reports and archives remain immutable. Captured blobs
are data only; the native auditors still execute the current scoring code.
"""
import hashlib
import json
from pathlib import Path

from scripts.repository_paths import repository_path


class RecordedSources:
    def __init__(self, root, overrides=None):
        self.root = Path(root).resolve()
        self.overrides = overrides
        self.expected = {}
        self.checked = {}
        self.captured = self.root / 'docs/astra_demo_captured_sources'
        manifest = json.loads((self.captured / 'manifest.json').read_text())
        self.entries = {(item['path'], item['sha256']): item for item in manifest['files']}

    def configure(self, expected):
        self.expected = dict(expected)
        self.checked = {}

    @staticmethod
    def digest(data):
        return hashlib.sha256(data).hexdigest()

    def sha(self, path):
        path = Path(path)
        try:
            relative = path.relative_to(self.root).as_posix()
        except ValueError:
            return self.digest(path.read_bytes())
        expected = self.expected.get(relative)
        current = repository_path(relative, self.root)
        current_data = current.read_bytes() if current.is_file() else None
        if expected is None:
            return self.digest(current.read_bytes())
        if current_data is not None and self.digest(current_data) == expected:
            self.checked[relative] = 'current'
            return expected
        alternate = self.overrides / relative if self.overrides else None
        if alternate and alternate.is_file():
            data = alternate.read_bytes()
            if self.digest(data) == expected:
                equivalent = (current_data is not None and
                              current_data.replace(b'\r\n', b'\n') == data.replace(b'\r\n', b'\n'))
                self.checked[relative] = 'current_line_endings' if equivalent else 'historical'
                return expected
        item = self.entries.get((relative, expected))
        if item:
            blob = self.captured / item['file']
            if blob.name != expected + '.txt' or self.digest(blob.read_bytes()) != expected:
                raise ValueError('Captured source digest mismatch: ' + relative)
            equivalent = (current_data is not None and
                          current_data.replace(b'\r\n', b'\n') == blob.read_bytes().replace(b'\r\n', b'\n'))
            self.checked[relative] = 'current_line_endings' if equivalent else 'historical'
            return expected
        raise ValueError('Recorded source unavailable or changed: ' + relative)

    def summary(self):
        historical = sorted(name for name, status in self.checked.items() if status == 'historical')
        return {'recorded_source_hashes_match': True,
                'current_source_hashes_match': not historical,
                'historical_source_files': historical,
                'current_native_scorer_used': True}
