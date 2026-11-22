"""Fresh own-source laptop-v2 gate; legacy native gate checks are retained."""
from __future__ import annotations
from pathlib import Path
import types

import arctic_persona20_laptop_cross_part as cross


def gate_controls(controls):
    import arctic_g1_grasp_run as physical
    import arctic_g1_astra_policy as original
    cross.require(isinstance(controls, list) and len(controls) == 3, "Three fresh own-source controls required")
    for row in controls:
        job, candidate = physical.load_job(Path(row["job"]))
        cross.require(candidate["number"] in (413, 418, 432, 447), "This prospective producer only admits the four exact laptop sources")
        cross.binding_from_spec(job["sensors"])
        cross.require(job.get("cross_part_laptop_v2") is True, "Old single-part control qualification cannot be reused")
    # Reuse every original healthy-runtime/source/guard/raw-trace/outcome gate.
    # Only its explicit scorer dependency is substituted in a private function
    # namespace; the imported legacy module and default gate are never mutated.
    context = dict(original.gate_controls.__globals__)
    context["sensors"] = types.SimpleNamespace(score_trace=cross.score_trace)
    gate = types.FunctionType(original.gate_controls.__code__, context,
                              "fresh_laptop_cross_part_gate", original.gate_controls.__defaults__)
    gate.__kwdefaults__ = original.gate_controls.__kwdefaults__
    result = gate(controls)
    result.update(schema_version="arctic.laptop_cross_part_physical_gate/2",
                  contract_sha256=cross.digest(cross.CONTRACT),
                  qualification_inherited=False, original_numeric_thresholds_changed=False)
    return result
