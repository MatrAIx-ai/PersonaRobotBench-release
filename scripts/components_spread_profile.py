"""Reviewed Cartesian spreading configurations; no source-rheology claim.

The profile fixes scene/material/tool parameters only. It supplies no reference
trajectory, stroke order or controller actions to the evaluated policy.
"""
from pathlib import Path
import hashlib
import json
import math

PROFILE='adhesive_fixture_v1'
CCD_PROFILE='adhesive_ccd_fixture_v2'
FRICTION_PROFILE='adhesive_ccd_friction_fixture_v3'
CCD_PROFILES=(CCD_PROFILE,FRICTION_PROFILE)
PROFILES=(PROFILE,*CCD_PROFILES)
PROFILE_CLIPS=(138,139,142,143,155,156,178,179)
SOURCE_SCENE='motion_player/task_models/groups/spread_jelly/material_initial.usda'
SOURCE_SCENE_SHA256='f790f212954c29d3977b7c14529276be9dfb2c6d2b08a7a55472de54d414596e'
VALUES=dict(spread_resolution_scale=2,spread_particle_rest_offset_m=.0015,
    spread_particle_adhesion_scale=10.,spread_adhesion_offset_scale=.5,
    spread_tool_length_m=.05,spread_stroke_extent_m=.055,spread_clearance_m=.0044,
    spread_viscosity=50.,spread_cohesion=2.)


def profile_args(profile):
    if profile not in PROFILES:raise ValueError('Unknown spreading profile')
    args=['--spread-profile',profile,'--spread-material-phase','adhesive-particles',
          '--spread-confinement','--spread-cross-axis','--spread-outward','--spread-diagonal']
    if profile in CCD_PROFILES:args.append('--spread-particle-ccd')
    if profile==FRICTION_PROFILE:args.extend(['--spread-release-substeps','4','--spread-particle-friction-scale','2.0'])
    for key,value in VALUES.items():args.extend(['--'+key.replace('_','-'),str(value)])
    return args


def validate_sources(root):
    root=Path(root)
    if hashlib.sha256((root/SOURCE_SCENE).read_bytes()).hexdigest()!=SOURCE_SCENE_SHA256:
        raise ValueError('Spreading profile scene changed; physical controls must be reviewed again')
    material=json.loads((root/'motion_player/task_models/groups/spread_jelly/material_scene.json').read_text())['material_model']
    if material['count']!=440 or not math.isclose(material['initial_amount_ml'],45.):
        raise ValueError('Spreading profile initial material amount changed')
    for key,value in [('particle_mass_kg',.0001125),('particle_volume_ml',45/440)]:
        if not math.isclose(material[key],value,rel_tol=1e-7):
            raise ValueError('Spreading profile mass/volume changed')


def validate_arguments(args):
    if args.spread_profile not in PROFILES or args.clip not in PROFILE_CLIPS or args.embodiment!='fixture':
        raise ValueError('Spreading profile requires a supported B03 clip and the Cartesian fixture')
    if args.spread_material_phase!='adhesive-particles':raise ValueError('Spreading profile phase mismatch')
    friction=getattr(args,'spread_particle_friction_scale',None)
    if args.spread_profile==FRICTION_PROFILE:
        if friction is None or not math.isfinite(friction) or friction!=2.:
            raise ValueError('Spreading friction profile requires particle friction scale2')
    elif friction is not None:
        raise ValueError('Existing spreading profiles do not include the particle friction scale diagnostic')
    if getattr(args,'spread_rigid_contact_offset_m',None) is not None:
        raise ValueError('Existing spreading profiles do not include the rigid contact offset diagnostic')
    if getattr(args,'spread_solver_position_iterations',None) is not None:
        raise ValueError('Existing spreading profiles do not include the solver diagnostic')
    expected_substeps=4 if args.spread_profile==FRICTION_PROFILE else 1
    if getattr(args,'spread_release_substeps',1)!=expected_substeps:
        raise ValueError('Spreading profile release-substep mismatch')
    if getattr(args,'spread_particle_ccd',False)!=(args.spread_profile in CCD_PROFILES):
        raise ValueError('Spreading profile particle CCD option mismatch')
    for key in ['spread_confinement','spread_cross_axis','spread_outward','spread_diagonal']:
        if not getattr(args,key):raise ValueError('Spreading profile requires '+key)
    for key in ['spread_plowing','spread_corner_transfers']:
        if getattr(args,key):raise ValueError('Spreading profile does not include '+key)
    if args.spread_friction is not None and not math.isclose(args.spread_friction,.5,rel_tol=1e-7):
        raise ValueError('Spreading profile friction mismatch')
    for key,value in VALUES.items():
        actual=getattr(args,key)
        if actual is None or not math.isfinite(actual) or not math.isclose(actual,value,rel_tol=1e-7):
            raise ValueError('Spreading profile parameter mismatch: '+key)
    if args.mode=='astra' and args.spread_diagonal_first:
        raise ValueError('Reference stroke order cannot be supplied to the evaluated policy')


def validate_material_readback(meta,profile=PROFILE):
    if profile not in PROFILES:raise ValueError('Unknown spreading profile')
    if meta['source_scene_sha256']!=SOURCE_SCENE_SHA256:
        raise ValueError('Spreading profile source scene changed during preparation')
    material=meta['material_parameters'];phase=material['constitutive_diagnostic']
    if material['particle_solver']!={'position_iterations':8,'authored_override':False}:
        raise ValueError('Spreading profile particle solver readback mismatch')
    contact=material['particle_rigid_contact']
    for key,value in [('contact_offset_m',.00125),('rest_offset_m',.00075),('particle_contact_offset_m',.00125)]:
        if not math.isclose(contact[key],value,rel_tol=1e-6):
            raise ValueError('Spreading profile contact readback mismatch: '+key)
    if contact['authored_override']:raise ValueError('Spreading profile has an unreviewed rigid contact override')
    if material['particle_ccd']['enabled']!=(profile in CCD_PROFILES):
        raise ValueError('Spreading profile particle CCD changed; physical controls must be reviewed again')
    if profile in CCD_PROFILES and material['particle_ccd'].get('authored_override') is not True:
        raise ValueError('Spreading CCD profile requires an explicit solver override')
    checks=dict(friction=(material['friction'],.5),adhesion=(phase['adhesion'],.1),
        particle_friction_scale=(phase['particle_friction_scale'],2. if profile==FRICTION_PROFILE else 1.),
        particle_adhesion_scale=(phase['particle_adhesion_scale'],10.),
        adhesion_offset_scale=(phase['adhesion_offset_scale'],.5))
    for key,(actual,expected) in checks.items():
        if not math.isfinite(actual) or not math.isclose(actual,expected,rel_tol=1e-6):
            raise ValueError('Spreading profile material readback mismatch: '+key)
    if phase['fluid'] or material['count']!=28160:
        raise ValueError('Spreading profile particle representation mismatch')
    return dict(name=profile,scope='Authored Cartesian mounted-tool adhesive-particle proxy',
        source_rheology_calibrated=False,source_motion_replayed=False,
        source_persona_validated=False,reference_actions_supplied=False,
        evidence_scope='One physical positive, a 215s no-work record, 20s no-action/wrong-action controls, and an offline wrong-persona check; not a source-reconstruction or population-level success claim')
