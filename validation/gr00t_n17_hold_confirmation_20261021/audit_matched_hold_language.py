from pathlib import Path
import json,hashlib,numpy as np
r=Path("/run/user/1761608726/personarobotbench_gr00t_20261019");out=r/"matched_hold_language_probe_20261021";summary=json.loads((out/"summary.json").read_text());source=Path(summary["source_episode"]);rows=[]
for row in summary["rows"]:
 index=row["source_input_index"]
 with np.load(source/"policy/inferences"/f"sensors_{index:05d}.npz") as z:base={k:z[k].copy() for k in z.files}
 for label,details in row["details"].items():
  d=out/f"input{index}_{label}";receipt=json.loads((d/"inference_00000.json").read_text());errors=[]
  if receipt["inference_seed"]!=3000+index or receipt["instruction"]!=details["prompt"]:errors.append("prompt/seed mismatch")
  if receipt["model_revision"]!="2fc962b973bccdd5d8ce4f67cc63b264d6886495" or receipt["code_revision"]!="dac54b313160c201c450f97df0fd74ebd379c892":errors.append("model/code pin mismatch")
  for kind in ["sensors","actions"]:
   if hashlib.sha256((d/receipt[kind+"_file"]).read_bytes()).hexdigest()!=receipt[kind+"_sha256"]:errors.append(kind+" hash")
  with np.load(d/"sensors_00000.npz") as z:
   if set(z.files)!=set(base) or any(not np.array_equal(z[k],v) for k,v in base.items()):errors.append("non-language input changed")
  rows.append({"index":index,"label":label,"errors":errors})
result={"passed":all(not x["errors"] for x in rows),"model_queries":len(rows),"scope":"Paired language-only counterfactuals with duplicate-prompt repeat controls; no physical rollout or task-success credit","rows":rows};(out/"audit.json").write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!="rows"},indent=2));assert result["passed"]
