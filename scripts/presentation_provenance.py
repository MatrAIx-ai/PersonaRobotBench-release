from pathlib import Path
import hashlib
ROOT=Path(__file__).resolve().parents[1]
def add_presentation_sources(result):
    paths=list((ROOT/'presentation').rglob('*.usda'))
    paths+=list((ROOT/'assets/character').rglob('*'))
    paths+=[ROOT/'scripts'/n for n in ('polished_scenes.py','presentation_provenance.py')]
    for p in paths:
        if p.is_file() and p.suffix!='.txt':result[p.relative_to(ROOT).as_posix()]=hashlib.sha256(p.read_bytes()).hexdigest()
