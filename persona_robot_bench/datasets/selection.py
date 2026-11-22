"""Deterministic bounded selection emphasizing user/action overlap."""
from collections import Counter


def select_pilot(rows, limit=10):
    if type(limit) is not int or not 0 < limit <= 100:
        raise ValueError("Pilot limit must be an integer between 1 and 100; default is 10")
    pool = sorted(rows, key=lambda row: str(row["sample_id"]))
    ids = [str(r["sample_id"]) for r in pool]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate source sample IDs")
    if any(not r.get("user_id") or not r.get("action") or not r.get("provenance") for r in pool):
        raise ValueError("Identity, action and source evidence are required before selection")
    selected = []
    users, actions, pairs = Counter(), Counter(), Counter()
    while pool and len(selected) < limit:
        def score(row):
            u, a = str(row["user_id"]), row["action"]
            # A second user on the same action, then new actions for selected users.
            return (4 * (actions[a] > 0 and pairs[u, a] == 0)
                    + 3 * (users[u] > 0 and pairs[u, a] == 0)
                    + 2 * (users[u] == 0) - users[u] - pairs[u, a])
        best = max(pool, key=score)
        pool.remove(best)
        selected.append(best)
        u, a = str(best["user_id"]), best["action"]
        users[u] += 1
        actions[a] += 1
        pairs[u, a] += 1
    return selected
