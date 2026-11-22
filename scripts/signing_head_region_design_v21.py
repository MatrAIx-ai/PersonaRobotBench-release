"""Independent released-mesh landmark design; no signing/query inputs.

These are explicitly authored ROBOT shell landmarks, not asserted human eyes,
mouth or demographic anatomy. Nearest actual mesh vertices anchor each point;
labels describe robot geometry. A later class must disclose its source-role map.
"""
import json,hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'outputs/claims/full_plan_20261022';SOURCE=BASE/'body_surface_v8/mesh_map.json'
def main():
 data=json.loads(SOURCE.read_text());mesh=next(m for m in data['meshes'] if '/head_link/' in m['path']);points=np.asarray(mesh['points_in_rigid_parent_m']);assert mesh['rigid_parent']=='torso_link'
 # Manually inspected released shell outline: front lower rim around torso Z
 # .335m, side rim around .38m, upper lateral shell around .43m. The neck/base
 # below .33m is excluded. Coordinates select actual surface vertices, not a
 # free-floating guessed human facial organ.
 queries={'front_lower_rim':[.05,0,.335],'right_lower_rim':[.05,-.025,.35],'left_lower_rim':[.05,.025,.35],'right_lateral_rim':[.05,-.047,.385],'left_lateral_rim':[.05,.047,.385],'right_upper_shell':[.01,-.055,.435],'left_upper_shell':[.01,.055,.435],'front_upper_rim_right':[.05,-.025,.435],'front_upper_rim_left':[.05,.025,.435]}
 selected={}
 for name,query in queries.items():
  valid=np.flatnonzero(points[:,2]>=.33);i=int(valid[np.argmin(np.linalg.norm(points[valid]-query,axis=1))]);selected[name]=dict(vertex_index=i,point_in_torso_m=points[i].tolist(),selection_query_m=query,selection_method='Nearest released upper-shell vertex to visually annotated structural rim; not a motion-derived landmark',selection_offset_m=float(np.linalg.norm(points[i]-query)))
 result=dict(version='AUTHORED-ROBOT-SHELL-REGIONS-21.0-CANDIDATE',source_mesh=str(SOURCE.relative_to(ROOT)),source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),mesh_path=mesh['path'],actual_rigid_parent='torso_link',head_transform='Released head mesh is rigidly carried by torso; no separate measured head articulation exists. Transform these exact local points using actual torso rigid state.',landmarks=selected,scope='Robot shell structural landmarks only. No human eye/mouth/chin identity is certified. Any source anatomical-role proxy requires explicit per-class disclosure and physical reach/contact validation.',semantic_sufficiency=False,physical_calibration='PENDING')
 out=BASE/'head_regions_v21/landmarks_candidate.json';out.write_text(json.dumps(result,indent=2));print({k:v['point_in_torso_m'] for k,v in selected.items()})
if __name__=='__main__':main()
