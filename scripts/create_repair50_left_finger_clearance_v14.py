"""Reverse geometry projection of unobserved left fingers, fixed body/wrists."""
from pathlib import Path
import hashlib,json
root=Path(__file__).resolve().parents[1]
base=root/'scripts/fit_repair50_thumb_clearance_v13_cs01.py'
target=root/'scripts/fit_repair50_left_finger_clearance_v14_cs01.py'
s=base.read_text(encoding='utf-8')
changes=[("NAMES=['left_hand_thumb_'+str(i)+'_joint' for i in range(3)]", "NAMES=[name for name in fingers[0] if name.startswith('left_hand_')]"),
    ("if '/left_hand/left_hand_thumb_' in shape['owner']", "if '/left_hand/' in shape['owner'] and 'palm_link' not in shape['owner']"),
    ("values={n:[] for n in NAMES}","values={n:[None]*len(times) for n in NAMES}"),
    ('for k,t in enumerate(times):','for k in reversed(range(len(times))):\n    t=times[k]'),
    ('6*(t-times[k-1])','6*(times[k+1]-t)'),
    ('values[n].append(float(previous[j]))','values[n][k]=float(previous[j])'),
    ('completed_frames=k+1','completed_frames=len(times)-k'),
    ('record=finger_record.copy()',"audit.sort(key=lambda row:row['frame'])\nassert all(v is not None for series in values.values() for v in series)\nrecord=finger_record.copy()"),
    ('Independent unobserved left-thumb clearance projection','Independent unobserved left-finger clearance projection in reverse geometry search'),
    ('Cross-hand/hand-body plus left-thumb nonadjacent hand links','Cross-hand/hand-body plus left-finger nonadjacent hand links')]
for a,b in changes:
    assert s.count(a)>=1,a;s=s.replace(a,b)
compile(s,str(target),'exec');target.write_text(s,encoding='utf-8',newline='\n')
print(json.dumps(dict(baseline_sha256=hashlib.sha256(base.read_bytes()).hexdigest(),derived_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),source_edits=False,original_output_order_preserved=True,source_right_categories_preserved=True),indent=2))
