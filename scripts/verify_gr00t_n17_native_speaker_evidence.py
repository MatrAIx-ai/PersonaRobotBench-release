from pathlib import Path
import argparse,json,hashlib,subprocess,sys
r=Path("/run/user/1761608726/personarobotbench_gr00t_20261019");repo=Path(__file__).resolve().parents[1];sys.path[:0]=[str(repo),str(repo/"tasks")]
from painter_speaker_volume.task_logic import evaluate
from persona_robot_bench.gr00t_n17.identity import CHECKPOINT_SHA256
parser=argparse.ArgumentParser();parser.add_argument("--episode",type=Path,required=True);parser.add_argument("--out",type=Path,required=True);args=parser.parse_args();d=args.episode;p=json.loads((d.parents[1]/"protocol.json").read_text());t=next(x for x in p["trials"] if x["id"]==d.name);rep=json.loads((d/"report.json").read_text());score=json.loads((d/"native_score.json").read_text());trace=[json.loads(x) for x in (d/"native_trace.jsonl").read_text().splitlines()];persona=t["persona"];wrong="A" if persona=="B" else "B";criteria=json.loads((repo/"tasks/painter_speaker_volume/config/success_criteria.json").read_text())
assert rep["status"]=="completed" and rep["task_id"]==87 and rep["persona"]==persona and rep["native_task_success"] and rep["model_actions_applied"] and not rep["sensor_smoke"]
assert rep["physics_steps"]==round(t["seconds"]*120) and len(trace)==rep["physics_steps"]+1 and abs(rep["measured_physics_elapsed_s"]-t["seconds"])<1e-6 and all(abs(x["time_s"]-i/120)<1e-7 for i,x in enumerate(trace))
fresh=evaluate(trace,persona,criteria);negative=evaluate(trace,wrong,criteria);assert fresh["success"] and all(fresh["checks"].values()) and fresh["checks"]==score["checks"] and score["success"] and not negative["success"] and not score["wrong_persona_success"] and not json.loads((d/"initial_native_score.json").read_text())["success"]
for name,digest in rep["evidence_sha256"].items():assert hashlib.sha256((d/name).read_bytes()).hexdigest()==digest
sampler_steps=p["effective_denoising_steps"];assert sampler_steps in (4,8,16,32) and t["effective_denoising_steps"]==sampler_steps
meta=json.loads((d/"policy/inferences/model_receipt.json").read_text());assert meta["effective_denoising_steps"]==sampler_steps and meta["loaded_default_denoising_steps"]==4 and meta["model_revision"]==p["model_revision"] and all(meta["files_sha256"][name]==digest for name,digest in CHECKPOINT_SHA256.items())
receipts=[json.loads(f.read_text()) for f in sorted((d/"policy/inferences").glob("inference_*.json"))];assert len(receipts)==rep["model_inferences"]>0;ids=[]
for i,x in enumerate(receipts):
 assert x["inference_seed"]==t["seed"]+i and x["inference_wall_s"]>0 and x["instruction"]==t["prompt"] and x["model_revision"]==p["model_revision"] and x["code_revision"]=="dac54b313160c201c450f97df0fd74ebd379c892" and x["effective_denoising_steps"]==sampler_steps
 for field in ["sensors","actions"]:assert hashlib.sha256((d/"policy/inferences"/x[field+"_file"]).read_bytes()).hexdigest()==x[field+"_sha256"]
 ids.append(x["request_id"])
assert len(ids)==len(set(ids));adapter=json.loads((d/"policy/adapter.json").read_text());budget=t["inference_budget"]
assert isinstance(budget,int) and budget>=0 and adapter["pose_joint_blend_weight"]==t["pose_weight"] and adapter["inference_budget_chunks"]==budget
budget_audit={"declared_chunks":budget,"mode":"unlimited"}
if budget:
 stop=json.loads((d/"policy/inference_budget.json").read_text())
 assert adapter["execute_steps"]==t["execute_steps"]==40 and adapter["sample_rate_hz"]==30
 assert stop["budget_chunks"]==stop["model_inferences"]==len(receipts)==budget
 expected_stop=2/3+budget*t["execute_steps"]/30
 assert abs(stop["complete_chunks_exhausted_at_s"]-expected_stop)<1e-6 and expected_stop<t["seconds"]
 held=stop["held_last_applied_targets_rad"]
 # Trace timestamps follow each physics step: the last model command is sampled at the budget boundary, before the first held step.
 before=[x for x in trace if x["time_s"]<=expected_stop+1e-7]
 after=[x for x in trace if x["time_s"]>=expected_stop+1/120-1e-7]
 assert before and before[-1]["joint_targets_rad"]==held
 assert len(after)==round((t["seconds"]-expected_stop)*120) and all(x["joint_targets_rad"]==held for x in after)
 budget_audit={"declared_chunks":budget,"mode":"hold last already applied model targets after whole chunks", "exhausted_at_s":expected_stop,"unchanged_remaining_physics_samples":len(after),"no_early_physics_termination":True}
else:
 assert not (d/"policy/inference_budget.json").exists()

source_resolution={}
for name,digest in p["source_sha256"].items():
 current=repo/name
 if hashlib.sha256(current.read_bytes()).hexdigest()==digest:
  source_resolution[name]="current file matches pinned bytes"
 elif name.startswith("tasks/"):
  raise AssertionError("Current native evaluator/task source differs; use the frozen grading workspace: "+name)
 else:
  # Producer code is not executed to grade saved traces. Verify its exact frozen
  # bytes in Git, while current native grading code remains strictly pinned.
  found=None
  for revision in subprocess.check_output(["git","rev-list","--all","--",name],cwd=repo,text=True).splitlines():
   raw=subprocess.check_output(["git","show",revision+":"+name],cwd=repo)
   if hashlib.sha256(raw).hexdigest()==digest:found=revision;break
  assert found,"Pinned producer source cannot be resolved: "+name
  source_resolution[name]="frozen Git object "+found+":"+name

for name,digest in p["derived_source_sha256"].items():assert hashlib.sha256((r/name).read_bytes()).hexdigest()==digest
for name,digest in json.loads((d.parents[1]/"native_dependency_manifest.json").read_text())["files_sha256"].items():assert hashlib.sha256((repo/name).read_bytes()).hexdigest()==digest
assert not subprocess.check_output(["git","status","--porcelain"],cwd=r/"Isaac-GR00T",text=True).strip();assert subprocess.check_output(["git","rev-parse","HEAD"],cwd=r/"Isaac-GR00T",text=True).strip()==meta["code_revision"]
frozen="d4b317d4d706ebc3de909bbcd1ddb5263a109ad5";assert not subprocess.check_output(["git","diff","--name-only",frozen,"--","tasks/painter_speaker_volume"],cwd=repo,text=True).strip();scene=repo/"tasks/painter_speaker_volume/scenes/painter_speaker_volume_g1.usda";original=subprocess.check_output(["git","show",frozen+":"+str(scene.relative_to(repo))],cwd=repo);assert hashlib.sha256(scene.read_bytes()).digest()==hashlib.sha256(original).digest()
result={"scope":"Independent full original native87 success audit for one fresh exploratory live episode; no persona-fidelity/generalization/100task-rate/full-goal-completion claim.","passed":True,"episode":str(d),"persona":persona,"native_success":True,"wrong_persona_success":False,"native_checks":fresh["checks"],"metrics":fresh["metrics"],"physics_steps":rep["physics_steps"],"native_duration_s":rep["measured_physics_elapsed_s"],"effective_denoising_steps":sampler_steps,"live_calls":len(receipts),"inference_budget_audit":budget_audit,"all_pinned_checkpoint_digests_match":True,"pinned_checkpoint_files":len(CHECKPOINT_SHA256),"source_task_and_scene_exact_original_frozen_benchmark":True,"producer_source_resolution":source_resolution,"native_trace_sha256":hashlib.sha256((d/"native_trace.jsonl").read_bytes()).hexdigest(),"scene_sha256":hashlib.sha256(original).hexdigest()};args.out.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
