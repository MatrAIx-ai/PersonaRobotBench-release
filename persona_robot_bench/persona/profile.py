"""Partially observed persona; empty fields carry no demographic assumptions."""
from copy import deepcopy
from functools import lru_cache
import json
from pathlib import Path
import posixpath
import xml.etree.ElementTree as ET
import zipfile


def empty_persona():
    return {"physical": {}, "handedness": None, "expertise": {}, "preferences": {},
            "culture": {}, "demographics": {}}


def explicit_profile(sample):
    # Latent style, identity and temporary conditions intentionally remain elsewhere.
    return deepcopy(sample.user["explicit_persona"])


def leaf_items(value, prefix=()):
    """Yield exact nested paths; empty dictionaries and nulls remain observable."""
    if isinstance(value, dict) and value:
        for key, item in value.items():
            yield from leaf_items(item, prefix + (str(key),))
    else:
        yield prefix, value


def pointer(path):
    return '/' + '/'.join(str(x).replace('~', '~0').replace('/', '~1') for x in path)


def set_leaf(target, path, value):
    current = target
    for key in path[:-1]:
        current = current.setdefault(key, {})
        if not isinstance(current, dict):
            raise ValueError('Conflicting explicit profile structure')
    if path[-1] in current and current[path[-1]] != value:
        raise ValueError(f'Conflicting explicit persona leaf: {pointer(path)}')
    current[path[-1]] = deepcopy(value)


def verified_leaf_profile(profile, evidence, subject_id, *, synthetic=False, allowed=None):
    """Strict model-input boundary; legacy archival profiles remain importable.

    Evidence keys are RFC6901 JSON pointers, not a parent-key permission that
    could silently bless newly nested demographics. Missing leaves need source
    evidence too. A disabled field is retained in the archival bundle only.
    """
    result, accepted = {}, {}
    allowed = None if allowed is None else set(allowed)
    for path, value in leaf_items(profile):
        if not path or value == {}:
            continue
        key = pointer(path)
        if allowed is not None and key not in allowed:
            continue
        item = evidence.get(key, {})
        if synthetic:
            if item.get('mapping') != 'authored_persona':
                raise ValueError(f'Authored persona leaf lacks evidence: {key}')
        else:
            if item.get('mapping') != 'participant_id' or item.get('scope') != 'participant':
                raise ValueError(f'Persona leaf lacks participant-level evidence: {key}')
            if str(item.get('source_subject_id')) != str(subject_id):
                raise ValueError(f'Persona leaf belongs to another participant: {key}')
        if not item.get('source_file') or len(item.get('source_sha256', '')) != 64:
            raise ValueError(f'Persona leaf needs a hash-bound source file: {key}')
        if not item.get('source_url') or not item.get('locator'):
            raise ValueError(f'Persona leaf needs source URL and exact locator: {key}')
        if 'source_value' in item:
            raw = item['source_value']
            normalized = None if raw == '#N/A' and item.get('missing_reason') else raw
            if value != normalized:
                raise ValueError(f'Persona leaf differs from its released source value: {key}')
        set_leaf(result, path, value)
        accepted[key] = deepcopy(item)
    return result, accepted


@lru_cache(maxsize=16)
def _source_contents(path, content_hash):
    """Read actual JSON/XLSX evidence using the standard library only.

    The caller verifies content_hash before this cache lookup. XLSX cached
    numeric/error/string values match the data-only acquisition convention.
    """
    if Path(path).suffix.lower()=='.json':
        return json.loads(Path(path).read_text())
    if Path(path).suffix.lower()!='.xlsx':
        raise ValueError('Explicit persona leaf requires supported JSON or XLSX evidence')
    ns={'x':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
    rn='{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id'
    with zipfile.ZipFile(path)as z:
        shared=[]
        if 'xl/sharedStrings.xml' in z.namelist():
            shared=[''.join(e.itertext()) for e in ET.fromstring(z.read('xl/sharedStrings.xml')).findall('x:si',ns)]
        rels={e.attrib['Id']:e.attrib['Target']for e in ET.fromstring(z.read('xl/_rels/workbook.xml.rels'))}
        result={}
        for sheet in ET.fromstring(z.read('xl/workbook.xml')).findall('x:sheets/x:sheet',ns):
            target=rels[sheet.attrib[rn]]
            target=target.lstrip('/') if target.startswith('/') else posixpath.normpath(posixpath.join('xl',target))
            cells={}
            for c in ET.fromstring(z.read(target)).findall('.//x:sheetData/x:row/x:c',ns):
                kind=c.attrib.get('t');v=c.find('x:v',ns)
                if kind=='inlineStr':
                    inline=c.find('x:is',ns);value=''.join(inline.itertext())if inline is not None else None
                elif v is None or v.text is None:value=None
                elif kind=='s':value=shared[int(v.text)]
                elif kind in ('str','e'):value=v.text
                elif kind=='b':value=v.text=='1'
                else:
                    number=float(v.text);value=int(number)if number.is_integer()else number
                cells[c.attrib['r']]=value
            result[sheet.attrib['name']]=cells
        return result


def verify_source_leaf(value, evidence, path):
    source=_source_contents(str(Path(path).resolve()),evidence['source_sha256'])
    locator=evidence['locator']
    if isinstance(locator,str):locator={'json_pointer':locator}
    if 'worksheet' in locator:
        cells=source[locator['worksheet']]
        actual=cells.get(locator['cell'])
        if cells.get(locator.get('subject_cell'))!=evidence.get('source_subject_id'):
            raise ValueError('XLSX evidence cell maps to another participant')
        if locator.get('header_cell') and 'source_label' in evidence and cells.get(locator['header_cell'])!=evidence['source_label']:
            raise ValueError('XLSX field label/column mapping changed')
    elif 'json_pointer' in locator:
        actual=source
        for part in locator['json_pointer'].strip('/').split('/'):
            part=part.replace('~1','/').replace('~0','~')
            actual=actual[int(part)] if isinstance(actual,list) else actual[part]
    else:raise ValueError('Unknown explicit persona source locator')
    if 'source_value' in evidence and actual!=evidence['source_value']:
        raise ValueError('Persona evidence source_value differs from actual source cell')
    normalized=None if actual=='#N/A' and evidence.get('missing_reason') else actual
    if value!=normalized:
        raise ValueError('Explicit persona value differs from actual source cell')
