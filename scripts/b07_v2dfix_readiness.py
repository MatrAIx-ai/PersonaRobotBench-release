"""Derive data readiness from explicit v2d-fix acceptance reviews.

Historical model outcomes and evidence-delivery counts are intentionally unused.
Gate PASS is a reviewer decision, supported by immutable measured artifacts; this
module validates that decision's required provenance, not the physics itself.
"""
import hashlib
import pathlib

GATES = (
    'source_package', 'scene_asset_and_interface',
    'task_semantics_and_frozen_criteria', 'correct_reference_actual',
    'stationary_negative_actual', 'wrong_goal_negative_actual',
    'scoped_physical_quality', 'reproduction_package',
)
ACTUAL = {'correct_reference_actual', 'stationary_negative_actual',
          'wrong_goal_negative_actual'}


def bound(ref, verify_files):
    path, digest = ref.get('path'), ref.get('sha256')
    if not path or not isinstance(digest, str) or len(digest) != 64:
        return False
    try:
        bytes.fromhex(digest)
    except ValueError:
        return False
    p = pathlib.Path(path)
    return not verify_files or (p.is_file() and
        hashlib.sha256(p.read_bytes()).hexdigest() == digest)


def derive(row, *, verify_files=True):
    """Return status/reasons, rejecting unsupported PASS claims as missing evidence.

    Use verify_files=False only in isolated schema tests. Acceptance callers must
    use the default: every PASS reference is rehashed at the moment of review.
    """
    reviews = row.get('gates', {})
    problems = []
    repair, blocked = False, False
    for name in GATES:
        g = reviews.get(name, {})
        status = g.get('status')
        if status == 'NEEDS_REPAIR':
            repair = True
        if status == 'BLOCKED':
            blocked = True
        if status != 'PASS':
            problems.append(name + ': acceptance review pending (' + str(status) + ')')
            continue
        if not g.get('reviewer') or not g.get('scope'):
            problems.append(name + ': missing reviewer or scope')
        refs = g.get('evidence', [])
        if not refs:
            problems.append(name + ': missing evidence')
        for ref in refs:
            if not bound(ref, verify_files):
                problems.append(name + ': missing, invalid or changed evidence')
        if name in ACTUAL:
            if g.get('actual_measurement_qualified') is not True:
                problems.append(name + ': actual measurement unqualified')
            if g.get('source_or_model_success_claimed') is not False:
                problems.append(name + ': reference role not explicitly separated')
    persona = row.get('persona_status')
    if persona == 'N/A':
        if not row.get('persona_reason_codes') or not bound(
                row.get('persona_specific_reason_ref', {}), verify_files):
            problems.append('persona: N/A needs specific reasons and provenance')
    elif persona == 'QUALIFIED':
        pq = row.get('persona_behavioral_qualification_review', {})
        count = pq.get('qualified_criteria_count')
        if (pq.get('reviewed') is not True or not pq.get('reviewer') or
                not pq.get('scope') or type(count) is not int or count <= 0 or
                not bound(pq.get('evidence', {}), verify_files)):
            problems.append('persona: qualified behavior review missing')
    else:
        problems.append('persona: unresolved applicability')
    # A definite repair remains actionable even when other evidence is absent.
    status = ('NEEDS_REPAIR' if repair else 'BLOCKED' if blocked else
              'NEEDS_EVIDENCE' if problems else
              'READY_TASK_ONLY' if persona == 'N/A' else 'READY_PERSONALIZED')
    return {'data_status': status, 'reasons': problems}
