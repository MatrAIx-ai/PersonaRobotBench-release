"""Counterfactual identity/history intervention holding action/candidates fixed."""
from itertools import combinations
from statistics import fmean


def counterfactual_pairs(retrieval_result):
    pairs = []
    for a, b in combinations(retrieval_result["episodes"], 2):
        if (a["semantic_action"] != b["semantic_action"] or a["candidate_ids"] != b["candidate_ids"]
                or a["user_id"] == b["user_id"]):
            continue
        out_a, out_b = a["ranking"][0], b["ranking"][0]
        pairs.append({"semantic_action": a["semantic_action"], "candidate_ids": a["candidate_ids"],
            "users": [a["user_id"], b["user_id"]], "outputs": [out_a, out_b],
            "changed": out_a != out_b,
            "both_personalized_correctly": out_a in a["relevant_ids"] and out_b in b["relevant_ids"]})
    return {"status": "PASS" if pairs else "NOT_APPLICABLE", "pair_count": len(pairs),
            "metric_role": "auxiliary_counterfactual_retrieval",
            "output_change_rate": fmean(p["changed"] for p in pairs) if pairs else None,
            "joint_personalized_accuracy": fmean(p["both_personalized_correctly"] for p in pairs) if pairs else None,
            "intervention": "user identity selects that user's observed history; action and candidate observation set fixed",
            "limitation": "Retrieval intervention only; does not validate generated robot behavior or causal persona effects",
            "pairs": pairs}
