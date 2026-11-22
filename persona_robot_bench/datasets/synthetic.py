"""Read existing synthetic task configs without modifying task logic or assets."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from scripts.repository_paths import repository_path
from .base import PersonaDataset
from persona_robot_bench.persona.schema import PersonaSample
from persona_robot_bench.persona.profile import leaf_items, pointer
from persona_robot_bench.evaluation.synthetic_evaluator import TASK_PACKAGES, synthetic_contract, load_task_logic


class SyntheticDataset(PersonaDataset):
    def __init__(self, root="."):
        self.root = Path(root).resolve()
        self.samples = {}

    def prepare(self):
        self.samples = {}
        # Only registered native predicates have a validated pilot goal contract.
        # New upstream task packages remain available through their native runners.
        for task_package in sorted(TASK_PACKAGES):
            config = repository_path(Path(task_package) / "config/task.json", self.root)
            if not config.exists():
                continue
            task_root = config.parent.parent
            persona_file = config.with_name("personas.json")
            goals_file = config.with_name("reference_goals.json")
            if not persona_file.exists() or not goals_file.exists():
                continue
            task = json.loads(config.read_text())
            personas = json.loads(persona_file.read_text())
            goals = json.loads(goals_file.read_text())
            # Preserve the native articulated state (e.g. laundry fold angles).
            initial = load_task_logic(task_root.name, self.root).initial_state()
            contract = synthetic_contract(task_root.name, self.root)
            for persona_id, profile in personas.items():
                # A/B in different task folders have no documented shared human identity.
                user_id = f"{task_root.name}:{persona_id}"
                sample_id = f"synthetic:{user_id}"
                if persona_id not in goals:
                    raise ValueError(f"Missing reference goal for {sample_id}")
                persona_relative = str(persona_file.relative_to(self.root))
                persona_sha256 = hashlib.sha256(persona_file.read_bytes()).hexdigest()
                leaf_evidence = {pointer(path): {
                    "mapping": "authored_persona", "scope": "benchmark_authored",
                    "source_file": persona_relative, "source_sha256": persona_sha256,
                    "source_url": "repository:" + persona_relative,
                    "locator": pointer((persona_id,) + path),
                } for path, value in leaf_items(profile) if path and value != {}}
                sample = PersonaSample(
                    sample_id=sample_id, source_dataset="synthetic",
                    user={"user_id": user_id, "explicit_persona": deepcopy(profile), "history": []},
                    task={"instruction": task["instruction"], "semantic_action": task["task_id"],
                          "personalization": "what_to_do"},
                    observation={"modalities": ["simulator_state"], "files": {}, "objects": deepcopy(initial)},
                    target={"behavior": deepcopy(goals[persona_id]), "motion": {}},
                    metadata={"source_kind": "synthetic", "source_subject_id": persona_id,
                              "task_package": task_root.name, "reference_is_robot_execution": False,
                              "goal_contract": deepcopy(contract),
                              "persona_leaf_evidence": leaf_evidence,
                              "source_context": {"recording_groups": ["authored_fixture:" + sample_id],
                                                 "clock": None},
                              "target_scope": "authored_example_goal; evaluator_only; not_unique_valid_state",
                              "provenance": {"files": {str(p.relative_to(self.root)): hashlib.sha256(p.read_bytes()).hexdigest()
                                                        for p in (config, persona_file, goals_file)}}})
                self.samples[sample_id] = sample
        return self

    def list_users(self):
        return sorted(s.user_id for s in self.samples.values())

    def get_user_metadata(self, user_id):
        return deepcopy(next(s.user["explicit_persona"] for s in self.samples.values() if s.user_id == user_id))

    def get_user_history(self, user_id):
        # These configs are authored outcomes, not recorded past demonstrations.
        return []

    def get_sample(self, sample_id):
        return self.samples[sample_id]

    def export_sample(self, sample_id):
        return self.get_sample(sample_id).to_dict()
