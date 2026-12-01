"""CPU checks for the gateway model-fleet adapter and the decision comparison."""

import io
import json
import os
from pathlib import Path
import random
import tempfile
import unittest
from unittest import mock
from urllib.error import HTTPError, URLError

from persona_bridge.fleet import (
    REGISTRY, ChatResult, FleetError, GatewayClient, build_request_body,
    model_spec, parse_chat_response, resolve_api_key, _normalize_base_url,
)
from persona_bridge.fleet_compare import (
    EQUIVALENCE_ALIASES, SCORING_VERSION, DecisionError, equivalence_aliases,
    evaluate_reply, extract_json, field_matches, load_cases, markdown_table,
    match_rule, run_case, score_case, _literal_match,
)


SECRET = "sk-test-not-a-real-key"


def _http_error(code, body, *, headers=None):
    return HTTPError("http://gateway.test/v1/chat/completions", code, "error",
                     headers or {}, io.BytesIO(body.encode()))


def _ok_body(text, model="zai/glm-5.3", usage=None):
    payload = {"id": "resp_1", "model": model,
               "choices": [{"index": 0, "finish_reason": "stop",
                            "message": {"role": "assistant", "content": text}}],
               "usage": usage if usage is not None else
               {"prompt_tokens": 120, "completion_tokens": 40, "total_tokens": 160}}
    return json.dumps(payload).encode()


class RecordingResponse(io.BytesIO):
    def __init__(self, body, headers=None):
        super().__init__(body)
        self.headers = headers or {}


class RegistryTests(unittest.TestCase):
    def test_required_models_are_registered(self):
        for name in ("gpt-6.2-sol", "gpt-6.2-astra", "claude-opus-5-5"):
            spec = model_spec(name)
            self.assertEqual(spec.name, name)
            self.assertTrue(spec.candidates, name)
            self.assertEqual(spec.gateway_class, "pro-zdr")

    def test_registry_has_served_baselines(self):
        for name in ("zai/glm-5.3", "zai/glm-5.3-flash"):
            self.assertIn(name, REGISTRY)

    def test_unknown_model_is_refused(self):
        with self.assertRaises(FleetError):
            model_spec("gpt-6.2-astra/../../etc/passwd")

    def test_base_url_normalization(self):
        self.assertEqual(_normalize_base_url("http://127.0.0.1:8320"), "http://127.0.0.1:8320/v1")
        self.assertEqual(_normalize_base_url("https://gw.example.com/v1/"),
                         "https://gw.example.com/v1")
        for bad in ("ftp://gw", "https://user:pass@gw/v1", "https://gw/v1?x=1", "not-a-url"):
            with self.assertRaises(FleetError, msg=bad):
                _normalize_base_url(bad)


class KeyResolutionTests(unittest.TestCase):
    def setUp(self):
        self._saved = {name: os.environ.get(name) for name in
                       ("PRB_GATEWAY_API_KEY", "AGENT_GATEWAY_API_KEY", "PRB_GATEWAY_KEY_FILE")}
        for name in self._saved:
            os.environ.pop(name, None)

    def tearDown(self):
        for name, value in self._saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value

    def test_env_key_wins(self):
        os.environ["PRB_GATEWAY_API_KEY"] = "env-key"
        self.assertEqual(resolve_api_key(), "env-key")

    def test_key_file_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "team.key"
            path.write_text("file-key\n", encoding="utf-8")
            os.environ["PRB_GATEWAY_KEY_FILE"] = str(path)
            self.assertEqual(resolve_api_key(), "file-key")

    def test_missing_key_is_loud(self):
        os.environ["PRB_GATEWAY_KEY_FILE"] = "/nonexistent/key/file"
        with self.assertRaises(FleetError):
            resolve_api_key()


class RequestBodyTests(unittest.TestCase):
    def test_body_is_deterministic(self):
        messages = [{"role": "user", "content": "hi"}]
        first = build_request_body("zai/glm-5.3", messages)
        second = build_request_body("zai/glm-5.3", messages)
        self.assertEqual(first, second)
        body = json.loads(first)
        self.assertEqual(body["temperature"], 0.0)
        self.assertEqual(body["seed"], 20261123)
        self.assertFalse(body["stream"])
        self.assertEqual(list(body), sorted(body))

    def test_empty_messages_refused(self):
        with self.assertRaises(FleetError):
            build_request_body("zai/glm-5.3", [])


class ResponseParsingTests(unittest.TestCase):
    def test_valid_response(self):
        text, model, usage, finish = parse_chat_response(_ok_body("hello"))
        self.assertEqual((text, model, finish), ("hello", "zai/glm-5.3", "stop"))
        self.assertEqual(usage["total_tokens"], 160)

    def test_malformed_json(self):
        with self.assertRaises(FleetError):
            parse_chat_response(b"{not json")

    def test_error_object(self):
        with self.assertRaises(FleetError):
            parse_chat_response(json.dumps({"error": {"message": "nope"}}).encode())

    def test_missing_choices(self):
        with self.assertRaises(FleetError):
            parse_chat_response(json.dumps({"model": "x"}).encode())

    def test_non_text_content(self):
        payload = {"choices": [{"message": {"content": [1, 2]}}]}
        with self.assertRaises(FleetError):
            parse_chat_response(json.dumps(payload).encode())

    def test_null_content_becomes_empty(self):
        payload = {"choices": [{"message": {"content": None}}], "usage": {}}
        text, _, usage, finish = parse_chat_response(json.dumps(payload).encode())
        self.assertEqual(text, "")
        self.assertEqual(usage, {})
        self.assertEqual(finish, "")


class ClientTests(unittest.TestCase):
    def setUp(self):
        self.client = GatewayClient(base_url="http://gw.test", api_key=SECRET,
                                    max_retries=0, timeout_s=5.0)

    def test_success_records_served_model(self):
        response = RecordingResponse(_ok_body("OK"))
        with mock.patch("persona_bridge.fleet.request.urlopen", return_value=response) as opened:
            result = self.client.chat("zai/glm-5.3", [{"role": "user", "content": "hi"}])
        self.assertIsInstance(result, ChatResult)
        self.assertEqual(result.text, "OK")
        self.assertEqual(result.candidate, "zai/glm-5.3")
        self.assertEqual(result.usage["prompt_tokens"], 120)
        self.assertEqual(len(result.request_sha256), 64)
        sent = opened.call_args[0][0]
        self.assertEqual(sent.full_url, "http://gw.test/v1/chat/completions")
        self.assertEqual(sent.get_header("Authorization"), "Bearer " + SECRET)

    def test_candidate_chain_falls_through_on_404(self):
        body = json.dumps({"error": {"message": "model 'gpt-6.2-sol' is not served",
                                     "code": "model_not_found"}}).encode()
        responses = [_http_error(404, body.decode()), RecordingResponse(_ok_body("OK"))]
        with mock.patch("persona_bridge.fleet.request.urlopen", side_effect=responses):
            result = self.client.chat("gpt-6.2-sol", [{"role": "user", "content": "hi"}])
        self.assertEqual(result.candidate, "vexcloud/gpt-6.2-sol")
        self.assertEqual([a["status"] for a in result.attempts], [404, 200])

    def test_all_candidates_unavailable_is_loud_and_keyless(self):
        body = json.dumps({"error": {"message": "vexcloud: Invalid token"}}).encode()
        with mock.patch("persona_bridge.fleet.request.urlopen",
                        side_effect=[_http_error(401, body.decode()),
                                     _http_error(401, body.decode())]):
            with self.assertRaises(FleetError) as caught:
                self.client.chat("claude-opus-5-5", [{"role": "user", "content": "hi"}])
        message = str(caught.exception)
        self.assertIn("401", message)
        self.assertIn("not reachable", message)
        self.assertNotIn(SECRET, message)

    def test_network_failure_recorded(self):
        with mock.patch("persona_bridge.fleet.request.urlopen", side_effect=URLError("down")):
            with self.assertRaises(FleetError) as caught:
                self.client.chat("zai/glm-5.3", [{"role": "user", "content": "hi"}])
        self.assertIn("network", str(caught.exception))


class ScoringTests(unittest.TestCase):
    def test_field_matcher_is_token_subset(self):
        self.assertTrue(field_matches("right_sofa", "the sofa on the right"))
        self.assertTrue(field_matches("left", "left"))
        self.assertFalse(field_matches("right_sofa", "sofa"))
        self.assertFalse(field_matches("coffee_table", "table"))

    def test_list_match_is_order_free(self):
        self.assertTrue(field_matches(["chopsticks", "spoon"], ["spoon", "chopsticks"]))
        self.assertFalse(field_matches(["chopsticks", "spoon"], ["fork", "knife"]))

    def test_score_outcomes(self):
        expected = {"a": "left", "b": "right"}
        self.assertEqual(score_case(expected, {"a": "on the left", "b": "right"})["outcome"], "PASS")
        self.assertEqual(score_case(expected, {"a": "left", "b": "left"})["outcome"], "PARTIAL")
        self.assertEqual(score_case(expected, {})["outcome"], "FAIL")

    def test_extract_json_variants(self):
        self.assertEqual(extract_json('{"decisions": {"a": "left"}}'), {"a": "left"})
        self.assertEqual(extract_json('```json\n{"a": "left"}\n```'), {"a": "left"})
        self.assertEqual(extract_json('Sure: {"a": "left"} done'), {"a": "left"})
        with self.assertRaises(DecisionError):
            extract_json("no json here")
        with self.assertRaises(DecisionError):
            extract_json("")

    def test_evaluate_reply_error_outcome(self):
        case = {"expected": {"a": "left"}}
        scored = evaluate_reply(case, "I cannot answer")
        self.assertEqual(scored["outcome"], "ERROR")
        self.assertEqual(scored["total"], 1)


class CaseMatrixTests(unittest.TestCase):
    def test_matrix_is_deterministic(self):
        first = load_cases((1, 18), ("A", "B"))
        second = load_cases((1, 18), ("A", "B"))
        self.assertEqual([c["prompt_sha256"] for c in first],
                         [c["prompt_sha256"] for c in second])
        self.assertEqual([c["messages"] for c in first], [c["messages"] for c in second])
        self.assertEqual([c["case_id"] for c in first],
                         ["task-1/A", "task-1/B", "task-18/A", "task-18/B"])

    def test_prompt_carries_task_persona_and_objects(self):
        case = load_cases((18,), ("A",))[0]
        user = json.loads(case["messages"][1]["content"])
        self.assertEqual(user["task_id"], 18)
        self.assertEqual(user["persona_case"], "A")
        self.assertIn("beverage", user["decision_keys"])
        self.assertIn("sparkling_water", user["scene_object_ids"])
        self.assertEqual(case["expected"], {"beverage": "sparkling_water"})

    def test_unknown_persona_refused(self):
        with self.assertRaises(DecisionError):
            load_cases((18,), ("Z",))


class FakeClient:
    def __init__(self, text):
        self.text = text

    def chat(self, model, messages, *, max_tokens=700):
        return ChatResult(model=model, served_model="zai/glm-5.3", text=self.text,
                          latency_s=0.5, usage={"prompt_tokens": 10, "completion_tokens": 5},
                          attempts=({"candidate": "zai/glm-5.3", "status": 200,
                                     "error": "", "latency_s": 0.5},),
                          request_sha256="0" * 64, candidate="zai/glm-5.3")


class RunCaseTests(unittest.TestCase):
    def test_scored_record_and_table(self):
        case = load_cases((18,), ("A",))[0]
        client = FakeClient('{"decisions": {"beverage": "sparkling_water"}}')
        record = run_case(client, case, "zai/glm-5.3")
        self.assertEqual(record["outcome"], "PASS")
        self.assertEqual(record["matched"], 1)
        self.assertEqual(record["prompt_sha256"], case["prompt_sha256"])
        self.assertEqual(record["scoring_version"], SCORING_VERSION)
        self.assertTrue(SCORING_VERSION.startswith("2."))
        table = markdown_table([record])
        self.assertIn("| model | task | persona | outcome |", table)
        self.assertIn("zai/glm-5.3", table)
        self.assertIn("1/1", table)


class EquivalenceRuleTests(unittest.TestCase):
    """The v2 equivalence table: one check per authored rule, plus its guards."""

    @classmethod
    def setUpClass(cls):
        cls.cases = load_cases()

    def _authored(self):
        authored = {}
        for case in self.cases:
            for field, value in case["expected"].items():
                authored.setdefault(field, set()).add(json.dumps(value, sort_keys=True))
        return authored

    def test_table_only_names_authored_fields_and_values(self):
        authored = self._authored()
        for field, values in EQUIVALENCE_ALIASES.items():
            self.assertIn(field, authored, f"{field} is not a decision key of the compared tasks")
            for value, aliases in values.items():
                self.assertIn(json.dumps(value), authored[field],
                              f"{field}={value} is not an authored value")
                self.assertTrue(aliases, f"{field}={value} has no alias")
                for alias in aliases:
                    self.assertTrue(alias.strip())

    def test_every_alias_is_accepted_and_names_its_rule(self):
        for field, values in EQUIVALENCE_ALIASES.items():
            for value, aliases in values.items():
                for alias in aliases:
                    with self.subTest(field=field, value=value, alias=alias):
                        self.assertTrue(field_matches(value, alias, field=field))
                        self.assertEqual(match_rule(field, value, alias),
                                         f"equivalence:{field}={value}")

    def test_aliases_are_inert_outside_their_field(self):
        for field, values in EQUIVALENCE_ALIASES.items():
            for value, aliases in values.items():
                for alias in aliases:
                    with self.subTest(field=field, value=value, alias=alias):
                        self.assertFalse(field_matches(value, alias))
                        self.assertFalse(field_matches(value, alias, field="drink_side"))
                        self.assertFalse(field_matches(value, alias, field="handle"))

    def test_field_1_mug_away_from_electronics_accepts_the_observed_answer(self):
        """zai/glm-5.3-flash, task-1/A, run 2026-11-23: 'far from keyboard and monitor'."""
        answer = "far from keyboard and monitor, at desk edge"
        self.assertFalse(field_matches("away_from_electronics", answer))
        self.assertTrue(field_matches("away_from_electronics", answer, field="mug_placement"))

    def test_field_1_mug_away_from_electronics_rejects_the_other_placement(self):
        answer = "upper right corner of the desk"
        self.assertFalse(field_matches("away_from_electronics", answer, field="mug_placement"))
        self.assertTrue(field_matches("upper_right_corner", answer, field="mug_placement"))

    def test_field_1_mug_away_from_electronics_needs_both_appliances(self):
        """The authored constraint keeps the mug out of the keyboard AND the monitor."""
        for partial in ("away from monitor", "away from the monitor",
                        "away from keyboard", "far from the monitor", ""):
            with self.subTest(answer=partial):
                self.assertFalse(field_matches("away_from_electronics", partial,
                                               field="mug_placement"))
        for full in ("away from keyboard and monitor", "clear of the keyboard and monitor"):
            with self.subTest(answer=full):
                self.assertTrue(field_matches("away_from_electronics", full,
                                              field="mug_placement"))

    def test_task_11_handle_has_no_equivalence(self):
        """zai/glm-5.3 answered 'mug' for `handle`; that is an object, not an orientation."""
        self.assertEqual(equivalence_aliases("handle", "left"), ())
        for answer in ("mug", "the mug", "handle"):
            self.assertFalse(field_matches("left", answer, field="handle"))
        self.assertFalse(field_matches("right", "mug", field="handle"))
        self.assertTrue(field_matches("left", "left side of the mug", field="handle"))

    def test_side_fields_stay_strict(self):
        for field in ("side", "mouse_side", "notebook_side", "drink_side"):
            for value in ("left", "right"):
                with self.subTest(field=field, value=value):
                    other = "right" if value == "left" else "left"
                    self.assertFalse(field_matches(value, other, field=field))
                    self.assertTrue(field_matches(value, f"on the {value}", field=field))

    def test_score_case_reports_the_rule_per_field(self):
        scored = score_case({"mug_placement": "away_from_electronics",
                             "mouse_side": "left"},
                            {"mug_placement": "far from keyboard and monitor",
                             "mouse_side": "left"})
        self.assertEqual(scored["outcome"], "PASS")
        self.assertEqual(scored["rules"]["mug_placement"],
                         "equivalence:mug_placement=away_from_electronics")
        self.assertEqual(scored["rules"]["mouse_side"], "literal")


class ScoringRegressionPropertyTests(unittest.TestCase):
    """An exact-token answer can never score lower under v2 than under v1."""

    VOCABULARY = (
        "left", "right", "on", "the", "side", "of", "keyboard", "monitor", "mouse",
        "notebook", "mug", "handle", "desk", "edge", "upper", "corner", "top",
        "cabinet", "rack", "glass", "sparkling", "water", "orange", "juice",
        "chopsticks", "spoon", "fork", "knife", "far", "from", "away", "electronics",
        "clear", "pick", "up", "hand", "over", "at", "near",
    )

    def _corpus(self):
        rng = random.Random(20261123)
        pairs = []
        cases = load_cases()
        for case in cases:
            for field, expected in case["expected"].items():
                wanted = expected if isinstance(expected, list) else [expected]
                pairs.append((field, expected, expected))
                pairs.append((field, expected, list(reversed(wanted))))
                pairs.append((field, expected, f"please use {expected} now"))
                for alias in equivalence_aliases(field, expected):
                    pairs.append((field, expected, alias))
        fields = sorted({field for case in cases for field in case["expected"]})
        for _ in range(3000):
            field = rng.choice(fields + ["unseen_field"])
            expected = rng.choice(["left", "right", "mug", "away_from_electronics",
                                   "upper_right_corner", ["chopsticks", "spoon"], ""])
            actual = " ".join(rng.sample(self.VOCABULARY, rng.randint(0, 8)))
            pairs.append((field, expected, actual))
        pairs.append(("mug_placement", "away_from_electronics", None))
        pairs.append(("mug_placement", "away_from_electronics", ""))
        return pairs

    def test_no_verdict_moves_down(self):
        lowered = []
        for field, expected, actual in self._corpus():
            old = _literal_match(expected, actual)
            new = field_matches(expected, actual, field=field)
            if old and not new:
                lowered.append((field, expected, actual))
        self.assertEqual(lowered, [])

    def test_case_score_never_loses_a_field(self):
        reached_alias = 0
        for field, expected, actual in self._corpus():
            with self.subTest(field=field, expected=expected, actual=actual):
                old = _literal_match(expected, actual)
                new = score_case({field: expected}, {field: actual})
                self.assertGreaterEqual(new["matched"], int(old))
                if new["rules"][field] and not old:
                    reached_alias += 1
        # Canary: the corpus must actually reach the alias branch, otherwise the
        # assertion above is trivially equality and proves nothing about v2.
        self.assertGreater(reached_alias, 0)

    def test_v1_call_signature_is_unchanged(self):
        self.assertTrue(field_matches("left", "on the left"))
        self.assertTrue(field_matches(["chopsticks", "spoon"], ["spoon", "chopsticks"]))
        self.assertFalse(field_matches("away_from_electronics",
                                       "far from keyboard and monitor"))


if __name__ == "__main__":
    unittest.main()
