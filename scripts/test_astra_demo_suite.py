"""Regression checks for extraction of published robot evidence archives."""
import hashlib
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest

from scripts.validate_astra_demo_suite import unpack
from scripts.astra_demo_recorded_sources import RecordedSources


class EvidenceExtractionTests(unittest.TestCase):
    def test_recorded_bytes_are_preserved(self):
        data = b'{"recorded":true}\r\n'
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            archive = root / 'run.tar.gz'
            member = tarfile.TarInfo('evidence/run/report.json')
            member.size = len(data)
            with tarfile.open(archive, 'w:gz') as stream:
                stream.addfile(member, io.BytesIO(data))
            manifest = [{'path': member.name, 'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()}]
            unpack(archive, manifest, root / 'out')
            self.assertEqual((root / 'out' / member.name).read_bytes(), data)

    def test_changed_content_is_rejected(self):
        data = b'changed'
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            archive = root / 'run.tar.gz'
            member = tarfile.TarInfo('evidence/run/report.json')
            member.size = len(data)
            with tarfile.open(archive, 'w:gz') as stream:
                stream.addfile(member, io.BytesIO(data))
            manifest = [{'path': member.name, 'bytes': len(data), 'sha256': hashlib.sha256(b'correct').hexdigest()}]
            with self.assertRaisesRegex(ValueError, 'digest mismatch'):
                unpack(archive, manifest, root / 'out')

    def test_paths_and_links_cannot_escape_destination(self):
        for path, kind in [('../outside', tarfile.REGTYPE), ('/outside', tarfile.REGTYPE),
                           ('C:/outside', tarfile.REGTYPE), ('evidence/link', tarfile.SYMTYPE),
                           ('evidence/hardlink', tarfile.LNKTYPE)]:
            with self.subTest(path=path, kind=kind), tempfile.TemporaryDirectory() as name:
                root = Path(name)
                archive = root / 'run.tar.gz'
                member = tarfile.TarInfo(path)
                member.type = kind
                member.linkname = '../outside' if kind != tarfile.REGTYPE else ''
                member.size = 0
                with tarfile.open(archive, 'w:gz') as stream:
                    stream.addfile(member, io.BytesIO(b''))
                manifest = [{'path': path, 'bytes': 0, 'sha256': hashlib.sha256(b'').hexdigest()}]
                with self.assertRaisesRegex(ValueError, 'Unsafe'):
                    unpack(archive, manifest, root / 'out')
                self.assertFalse((root / 'outside').exists())

    def test_preexisting_symlink_cannot_redirect_writes(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            archive = root / 'run.tar.gz'
            member = tarfile.TarInfo('evidence/report.json')
            member.size = 0
            with tarfile.open(archive, 'w:gz') as stream:
                stream.addfile(member, io.BytesIO(b''))
            outside = root / 'outside'
            outside.mkdir()
            destination = root / 'out'
            destination.mkdir()
            (destination / 'evidence').symlink_to(outside, target_is_directory=True)
            manifest = [{'path': member.name, 'bytes': 0, 'sha256': hashlib.sha256(b'').hexdigest()}]
            with self.assertRaisesRegex(ValueError, 'Unsafe'):
                unpack(archive, manifest, destination)
            self.assertFalse((outside / 'report.json').exists())

    def test_equivalent_member_paths_are_rejected(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            archive = root / 'run.tar.gz'
            member = tarfile.TarInfo('evidence/./report.json')
            member.size = 0
            with tarfile.open(archive, 'w:gz') as stream:
                stream.addfile(member, io.BytesIO(b''))
            manifest = [{'path': member.name, 'bytes': 0, 'sha256': hashlib.sha256(b'').hexdigest()}]
            with self.assertRaisesRegex(ValueError, 'Unsafe'):
                unpack(archive, manifest, root / 'out')


class RecordedSourceTests(unittest.TestCase):
    def prepare(self, root, current, recorded):
        path = root / 'scripts/runtime.py'
        path.parent.mkdir(parents=True)
        path.write_bytes(current)
        captured = root / 'docs/astra_demo_captured_sources'
        captured.mkdir(parents=True)
        digest = hashlib.sha256(recorded).hexdigest()
        (captured / (digest + '.txt')).write_bytes(recorded)
        (captured / 'manifest.json').write_text(json.dumps({'files': [
            {'path': 'scripts/runtime.py', 'sha256': digest, 'file': digest + '.txt'}]}))
        source = RecordedSources(root)
        source.configure({'scripts/runtime.py': digest})
        return source, path, captured / (digest + '.txt'), digest

    def test_changed_runtime_remains_historical(self):
        with tempfile.TemporaryDirectory() as name:
            source, path, blob, digest = self.prepare(Path(name), b'new runtime', b'old runtime')
            self.assertEqual(source.sha(path), digest)
            self.assertFalse(source.summary()['current_source_hashes_match'])
            self.assertEqual(source.summary()['historical_source_files'], ['scripts/runtime.py'])

    def test_line_endings_do_not_change_runtime_classification(self):
        with tempfile.TemporaryDirectory() as name:
            source, path, blob, digest = self.prepare(Path(name), b'unchanged\n', b'unchanged\r\n')
            self.assertEqual(source.sha(path), digest)
            self.assertTrue(source.summary()['current_source_hashes_match'])

    def test_changed_archive_is_rejected(self):
        with tempfile.TemporaryDirectory() as name:
            source, path, blob, digest = self.prepare(Path(name), b'new runtime', b'old runtime')
            blob.write_bytes(b'tampered runtime')
            with self.assertRaisesRegex(ValueError, 'digest mismatch'):
                source.sha(path)

    def test_missing_recorded_bytes_are_rejected(self):
        with tempfile.TemporaryDirectory() as name:
            source, path, blob, digest = self.prepare(Path(name), b'new runtime', b'old runtime')
            source.entries.clear()
            with self.assertRaisesRegex(ValueError, 'unavailable or changed'):
                source.sha(path)


if __name__ == '__main__':
    unittest.main()
