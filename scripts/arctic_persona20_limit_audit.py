"""Read-only source433 versus inherited ArtiGrasp limit provenance receipt."""
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import arctic_persona_pilot as common


def audit(out):
    root=Path(__file__).resolve().parents[1];s=Path('/home/haichao/code/persona_pilot_staging')
    raw=s/'data/raw/arctic_artigrasp/rsc/arctic/ketchup/ketchup.urdf'
    native=s/'data/v2d/arctic_authorized_pilot/human_motion_data/arctic/object_assets/urdfs/arctic/ketchup.urdf'
    p=s/'data/raw/arctic_artigrasp/authorized_pilot_objects_provenance.json'
    provenance=next(x for x in json.loads(p.read_text()) if x['source_path']=='rsc/arctic/ketchup/ketchup.urdf')
    common.require(common.sha(raw)==provenance['sha256'],'Upstream asset hash changed')
    old={x.tag:x.attrib for x in ET.parse(raw).getroot().find('joint')}
    new={x.tag:x.attrib for x in ET.parse(native).getroot().find('joint')}
    common.require(old==new,'Derived native joint attributes differ from upstream')
    source=s/'data/raw/arctic_authorized/raw_seqs/s04/ketchup_grab_01.object.npy'
    angles=np.load(source,allow_pickle=False)[:,0]
    common.require(angles[0]==2.5791964530944824,'Different released source pose')
    meta=s/'data/raw/arctic_authorized/meta/object_vtemplates/ketchup/object_params.json'
    objmeta=s/'data/raw/arctic_authorized/meta/object_meta.json'
    value={'source':433,'status':'BLOCKED_UNRESOLVED_SOURCE_VS_UPSTREAM_SIMULATION_LIMIT',
        'source_id':'s04/ketchup_grab_01','new_model_calls':0,'new_simulations':0,
        'upstream_origin':provenance,'native_joint_attributes_identical':old,
        'released_raw_angle_column':0,'source_frames':len(angles),'first_angle_rad':float(angles[0]),
        'source_range_rad':[float(angles.min()),float(angles.max())],
        'frames_above_upstream_limit':int((angles>2.5).sum()),
        'source_unit_convention':'Original object_articulation imported without scaling/offset; URDF revolute joint in radians; inherited axis [0,0,-1].',
        'coordinate_correction_demonstrated':False,
        'dataset_object_params_keys':list(json.loads(meta.read_text())),
        'dataset_object_meta':json.loads(objmeta.read_text())['ketchup'],
        'documented_CAD_physical_stop':None,
        'interpretation':'2.5 rad is an upstream ArtiGrasp simulation asset limit, not a generic PersonaRobotBench authored cap. Local released ARCTIC metadata describes marker/bbox/keypoint geometry and diameter but does not certify the physical hinge stop. Exceeding that asset limit is real; an axis sign/degree-unit conversion has not been evidenced. No value is selected from this query to expand the cap. A separately versioned range repair requires independent physical/asset convention evidence and fresh controls.',
        'original_raw_source_arrays_changed':False,'criteria_or_limit_changed':False,
        'inputs':[common.artifact(x) for x in (raw,native,p,source,meta,objmeta,root/'scripts/arctic_pilot10.py',Path(__file__))]}
    common.write(out,value)
    print(json.dumps({k:value[k] for k in ('status','source_frames','first_angle_rad','source_range_rad','frames_above_upstream_limit')}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args();audit(a.out.resolve())
