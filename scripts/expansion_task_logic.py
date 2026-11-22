"""Endpoint and measured-stationarity evaluation for tasks 95–107."""
from scripts.setup_task_logic import SetupTaskLogic, stationary
from scripts.task_kit import AXES


class ExpansionTaskLogic(SetupTaskLogic):
    def predicate(self, item, state, bb):
        if item["check"] == "fully_on_object":
            top, base = bb[item["object"]], bb[item["other"]]
            tolerance = item.get("tolerance", .018)
            return (all(top[0][i] >= base[0][i] - 1e-6 and
                        top[1][i] <= base[1][i] + 1e-6 for i in range(2))
                    and abs(top[0][2] - base[1][2]) <= tolerance)
        region_name = item.get("region")
        if isinstance(region_name, str):
            region = self.config.get("regions", {}).get(region_name, {})
            fixture_name = region.get("fixture_relative_to")
            if fixture_name:
                fixture = self.config["fixtures"][fixture_name]
                if fixture["type"] != "prismatic" or fixture.get("parent_fixture"):
                    raise ValueError("Moving regions require a world-axis prismatic fixture")
                # Score in the joint-zero frame, without changing the caller's state.
                offset = [x * state[fixture_name]["joint_position"] for x in AXES[fixture["axis"]]]
                name = item["object"]
                local_bb = dict(bb)
                local_bb[name] = [[value[i] - offset[i] for i in range(3)] for value in bb[name]]
                local_state = dict(state)
                local_state[name] = dict(state[name], position=[state[name]["position"][i] - offset[i] for i in range(3)])
                return super().predicate(item, local_state, local_bb)
        return super().predicate(item, state, bb)

    def setup_progress(self, state, require_stationary=False):
        """Best fraction completed toward one coherent persona layout.

        Evaluate every alternative independently, excluding units already at
        that alternative's goal initially. Taking their maximum makes progress
        independent of the currently selected persona without granting credit
        merely for leaving unselected objects at their initial poses.
        """
        initial = self.initial_state()
        initial_bb = {n: self.bounds(n, initial[n]) for n in self.config["objects"]}
        bb = {n: self.bounds(n, state[n]) for n in self.config["objects"]}
        best = 0.0
        for items in self.criteria.values():
            units = {}
            for item in items:
                name = item.get("fixture") or item["object"]
                units.setdefault(name, []).append(item)
            needed = {name: checks for name, checks in units.items()
                      if not all(self.predicate(c, initial, initial_bb) for c in checks)}
            if needed:
                completed = sum(all(self.predicate(c, state, bb) for c in checks)
                                and (not require_stationary or stationary(state[name]))
                                for name, checks in needed.items())
                best = max(best, completed / len(needed))
        return best
