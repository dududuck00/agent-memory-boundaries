"""Mock-only tests for sequencing, durable receipts, retries and shared-prefix branching."""
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import episode


class Domain:
    ID_FIELD = "case_id"
    GETTER_NAME = "get_taxpayer_case"
    OUTPUT_SCHEMA = 'Return {"total": number}.'

    @staticmethod
    def get_instance(task):
        return {"case_id": task["id"], "input": 6}

    @staticmethod
    def list_manual_sections(snapshot):
        return [{"section_id": "x", "title": "Example", "page_count": 1}]

    @staticmethod
    def read_manual_page(snapshot, section_id, page):
        if (section_id, page) != ("x", 1):
            raise ValueError("Page unavailable")
        return {"section_id":section_id, "page":page, "text":"Test manual text.\n| A | B |"}

    @staticmethod
    def score(task, snapshot, prediction):
        return {"status": "PASS" if prediction.get("total") == 6 else "FAIL"}


def retry_select(cells, latest, used, *, explicitly_requested=False):
    unknown = [c for c in cells if latest(c)["correct"] is None]
    if len(unknown) > 10 and not explicitly_requested:
        return [], unknown
    return [c for c in unknown if used(c) < 3], [c for c in unknown if used(c) >= 3]


def answer(text):
    return {"role": "assistant", "content": text}


def action(name, arguments):
    return {"role": "assistant", "content": None, "tool_calls": [
        {"id": "action", "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}]}


class FakeClient:
    def __init__(self, script):
        self.script = list(script)
        self.requests = []
        self.checks = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))
        self.models = SimpleNamespace(retrieve=self.diagnose)

    def diagnose(self, model):
        self.checks.append(model)
        return SimpleNamespace(id=model)

    def create(self, **payload):
        self.requests.append(copy.deepcopy(payload))
        emitted = self.script.pop(0)
        if isinstance(emitted, Exception):
            raise emitted
        reason = "tool_calls" if emitted.get("tool_calls") else "stop"
        body = {"choices": [{"finish_reason": reason, "message": emitted}],
                "usage": {"prompt_tokens": 93, "completion_tokens": 8}}
        return SimpleNamespace(model_dump=lambda mode: body, _request_id=str(len(self.requests)))


def job(task_id="anon01", arm="no_card", **extras):
    return dict(task={"id": task_id, "split": "C", "stratum": "C3"}, snapshot="TY1", arm=arm, seed=4, **extras)


class RunnerTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.directory = Path(self.tmp.name)

    def batch(self, jobs, script, name="batch", *, authorized=False, backoff=0.0):
        fake = FakeClient(script)
        rows = episode.run_batch(self.directory / name, jobs, Domain, workers=1,
                                 _transport=(fake, "mock"), _retry_round=retry_select,
                                 authorized_network_retries=authorized, _retry_backoff_sec=backoff)
        return rows, fake

    def test_safe_math(self):
        self.assertEqual(episode.eval_math("0.9235 * 0.153 * 10000"), "1412.9550000")
        self.assertEqual(episode.eval_math("max(1, 2) + round(3.456, 2)"), "5.46")
        self.assertEqual(episode.eval_math("round_half_up(1.005, 2)"), "1.01")
        self.assertEqual(episode.eval_math("-7 // 2"), "-4")
        self.assertEqual(episode.eval_math("-7 % 2"), "1")
        self.assertEqual(episode.eval_math("floor(40225.7513625/50)*50+25"), "40225")
        self.assertEqual(episode.eval_math("floor(-3.0001)"), "-4")
        self.assertEqual(episode.eval_math("ceil(-3.0001)"), "-3")
        self.assertEqual(episode.eval_math("ceil(1.000001)"), "2")
        for attack in ["floor(2,3)", "ceil()", "a.b", "1 / 0", "10**1000", "(1).__class__", "True", "__import__('os')", "4[1]", "abs(1,2)"]:
            with self.subTest(attack=attack), self.assertRaises((ValueError, SyntaxError)):
                episode.eval_math(attack)

    def test_single_action_and_receipts(self):
        j = job(card="Remember.", instruction="Notice.")
        rows, fake = self.batch([j], [action("get_taxpayer_case", {"case_id": "other"}),
                                     action("get_taxpayer_case", {"case_id": "anon01"}),
                                     action("read_manual_page", {"section_id": "x", "page": 99}),
                                     action("read_manual_page", {"section_id": "x", "page": 1}),
                                     answer('{"total":6}')])
        r = rows[0]
        self.assertEqual(r["status"], "PASS")
        self.assertEqual(r["stratum"], "C3")
        self.assertEqual(r["tools"], ["get_taxpayer_case"] * 2 + ["read_manual_page"] * 2)
        self.assertEqual(r["pages"], [{"section_id": "x", "page": 1}])
        self.assertEqual(r["first_turn_prompt_tokens"], 93)
        for payload in fake.requests:
            self.assertIs(payload["parallel_tool_calls"], False)
            self.assertEqual(payload["model"], episode.MODEL)
            self.assertEqual(payload["reasoning_effort"], episode.PARAMETERS["reasoning_effort"])
        self.assertEqual(fake.requests[0]["messages"][-1]["content"], 'case_id: anon01\nReturn {"total": number}.')
        self.assertIn("Remember.", fake.requests[0]["messages"][0]["content"])
        self.assertEqual(fake.requests[-1]["messages"][-1]["content"], "Test manual text.\n| A | B |")
        path = Path(r["messages_path"]).parent
        for p in path.glob("step-*"):
            req, rec = episode.load(p/"request.json"), episode.load(p/"receipt.json")
            self.assertEqual(req["request_sha256"], episode.digest(req["request"]))
            self.assertEqual(rec["request_sha256"], req["request_sha256"])
            self.assertEqual(rec["response_sha256"], episode.digest(rec["response"]))
        same, replay = self.batch([j], [])
        self.assertEqual(same, rows)
        self.assertEqual(replay.requests, [])
        with self.assertRaises(ValueError):
            self.batch([dict(j, card="changed")], [])

    def test_synthetic_capability_probe(self):
        import probe_model
        client = FakeClient([action("eval_math", {"expression":"17*23"}), answer('{"answer":391}')])
        parameters = episode.request_parameters({"RULEARENA_MODEL":"alternate", "RULEARENA_REASONING_EFFORT":"low"})
        self.assertTrue(probe_model.probe(self.directory/"ok", client, "mock", parameters)["passed"])
        self.assertEqual([r["tool_choice"] for r in client.requests], ["auto", "none"])
        self.assertEqual(client.requests[1]["messages"][-1]["content"], '{"value":"391"}')
        self.assertEqual(client.requests[1]["reasoning_effort"], "low")
        error = ValueError("Gateway rejected this capability")
        error.status_code = 400
        error.response = SimpleNamespace(text="Authorization: Bearer synthetic-private-value")
        failure = probe_model.probe(self.directory/"bad", FakeClient([error]), "mock", parameters)
        self.assertFalse(failure["passed"])
        self.assertEqual(failure["error"]["status_code"], 400)
        receipt = episode.load(self.directory/"bad/step-01/receipt.json")
        self.assertEqual(receipt["response"]["body"], "Authorization: [redacted]")

    def test_failed_step_replayed_without_resending_completed_steps(self):
        rows, fake = self.batch([job()], [action("eval_math", {"expression": "2*3"}),
                                         TimeoutError("timeout"), answer('{"total":6}')])
        r = rows[0]
        self.assertEqual(len(fake.requests), 3)
        self.assertEqual(fake.requests[1], fake.requests[2])
        self.assertEqual(fake.checks, [episode.MODEL])
        self.assertEqual(r["replayed_prefix_steps"], 1)
        self.assertEqual(r["status"], "PASS")
        self.assertEqual(r["usage"]["prompt_tokens"], 186)
        self.assertEqual(r["tools"], ["eval_math"])
        manifest = episode.load(self.directory/"batch/retry_manifest.json")
        self.assertEqual(manifest["question_retries"], 1)
        self.assertEqual(manifest["repeated_request_intents"], 1)
        self.assertEqual(manifest["unknown"], [])
        self.assertEqual(len(list((self.directory/"batch/retries").glob("selection-*.json"))), 1)
        primary = Path(r["messages_path"]).parent.parent / "attempt-0"/"result.json"
        self.assertEqual(episode.load(primary)["status"], "UNKNOWN")
        self.assertEqual(episode.load(primary)["tools"], ["eval_math"])

    def test_branch_identical_prefix(self):
        first, _ = self.batch([job()], [answer('{"total":4}')])
        prefix = episode.load(first[0]["messages_path"])
        branches = [job(arm=kind, prefix=prefix, feedback=kind) for kind in ("F1", "F2", "F3")]
        rows, fake = self.batch(branches, [answer('{"total":6}')] * 3, name="branches")
        for row, payload, branch in zip(rows, fake.requests, branches):
            self.assertEqual(payload["messages"][:-1], prefix)
            self.assertEqual(payload["messages"][-1]["content"], branch["feedback"])
            self.assertEqual(row["prefix_sha256"], episode.digest(prefix))

    def test_thirtieth_turn_is_reserved_and_a_final_step_timeout_replays_only_that_step(self):
        self.assertEqual(episode.MAX_STEPS, 30)
        script = [action("eval_math", {"expression": "floor(99/50)"})] * (episode.MAX_STEPS - 1)
        rows, fake = self.batch([job()], script + [TimeoutError("no response"), answer('{"total":6}')])
        self.assertEqual([p["tool_choice"] for p in fake.requests],
                         ["auto"] * 29 + ["none", "none"])
        self.assertEqual(fake.requests[-1], fake.requests[-2])
        self.assertEqual(rows[0]["steps_used"], 30)
        self.assertEqual(rows[0]["max_steps"], 30)
        self.assertEqual(rows[0]["replayed_prefix_steps"], 29)
        self.assertEqual(rows[0]["status"], "PASS")
        self.assertEqual(len(rows[0]["tools"]), 29)
        self.assertEqual(episode.load(self.directory/"batch/batch_manifest.json")["max_steps"], 30)

    def test_natural_final_submission_ends_the_episode_early(self):
        rows, fake = self.batch([job()], [action("list_manual_sections", {}), answer("invalid JSON")])
        self.assertEqual(rows[0]["status"], "FAIL")
        self.assertIn("schema_error", rows[0])
        self.assertEqual(rows[0]["steps_used"], 2)
        self.assertEqual([p["tool_choice"] for p in fake.requests], ["auto", "auto"])

    def test_legacy_budget_rejected_even_on_same_prefix_branch(self):
        prefix = [{"role":"assistant","content":'{"total":4}'}]
        with self.assertRaisesRegex(ValueError, "frozen 30-turn budget"):
            self.batch([job(max_steps=16, prefix=prefix, feedback="Review.")], [])
        self.assertFalse((self.directory/"batch").exists())

    def test_nonfinite_number_scores_one_failure(self):
        rows, fake = self.batch([job()], [answer('{"total":1e400}')])
        self.assertEqual(len(fake.requests), 1)
        self.assertEqual(rows[0]["status"], "FAIL")
        self.assertIn("schema_error", rows[0])

    def test_over_threshold_and_exhaustion(self):
        jobs = [job(task_id=f"opaque{n}") for n in range(11)]
        rows, fake = self.batch(jobs, [TimeoutError()] * 11)
        self.assertEqual(sum(r["status"] == "UNKNOWN" for r in rows), 11)
        self.assertEqual(len(fake.requests), 11)
        self.assertEqual(len(episode.load(self.directory/"batch/retry_manifest.json")["review_required"]), 11)
        exhausted, fake = self.batch([job()], [TimeoutError()] * 4, name="exhausted")
        self.assertEqual(exhausted[0]["status"], "UNKNOWN")
        m = episode.load(self.directory/"exhausted/retry_manifest.json")
        self.assertEqual(m["question_retries"], 3)
        self.assertEqual(m["unknown"][0]["retries_used"], 3)

    def test_authorized_network_wave_reuses_scorable_units_and_sleeps_once(self):
        jobs = [job(task_id=f"case{n}") for n in range(13)]
        _, initial = self.batch(jobs, [TimeoutError()] * 11 + [answer('{"total":6}'), answer('{}')])
        self.assertEqual(len(initial.requests), 13)
        batch = self.directory / "batch"
        primary = {p:p.read_bytes() for p in batch.glob("attempts/*/*/*/attempt-0/**/*") if p.is_file()}
        initial_review = episode.load(batch / "retry_manifest.json")
        with patch.object(episode.time, "sleep") as sleep:
            rows, fake = self.batch(jobs, [answer('{"total":6}')] * 11, authorized=True, backoff=2.5)
            sleep.assert_called_once_with(2.5)
        self.assertEqual([r["status"] for r in rows], ["PASS"] * 12 + ["FAIL"])
        self.assertEqual(len(fake.requests), 11)
        self.assertEqual(fake.checks, [episode.MODEL])
        for p, original in primary.items():
            self.assertEqual(p.read_bytes(), original)
        selection, = (batch/"retries").glob("selection-*.json")
        self.assertTrue(episode.load(selection)["explicitly_requested"])
        self.assertEqual(episode.load(selection)["selected"], [list(episode.key(j)) for j in jobs[:11]])
        saved, = (batch/"retries").glob("settlement-*.json")
        self.assertEqual(episode.load(saved), initial_review)
        self.assertEqual(episode.load(batch/"retry_manifest.json")["question_retries"], 11)

    def test_large_mixed_or_non_network_wave_still_requires_review(self):
        jobs = [job(task_id=f"case{n}") for n in range(11)]
        for n_network in (0, 10):
            name = f"mixed{n_network}"
            with self.subTest(network=n_network):
                script = [TimeoutError()] * n_network + [ValueError("bad request")] * (11-n_network)
                rows, fake = self.batch(jobs,script,name=name,authorized=True)
                self.assertTrue(all(row["status"] == "UNKNOWN" for row in rows))
                meta = episode.load(self.directory/name/"retry_manifest.json")
                self.assertEqual(len(meta["review_required"]), 11)
                self.assertEqual(meta["question_retries"], 0)
                self.assertEqual(fake.checks, [])

    def test_large_unreachable_wave_pauses_then_resumes_with_fresh_diagnostic(self):
        jobs = [job(task_id=f"case{n}") for n in range(11)]
        with patch.object(episode, "_diagnose", return_value={"reachable": False}), patch.object(episode.time, "sleep") as sleep:
            _, fake = self.batch(jobs, [TimeoutError()] * 11, authorized=True)
            sleep.assert_not_called()
        batch = self.directory/"batch"
        self.assertEqual(len(fake.requests), 11)
        self.assertEqual(episode.load(batch/"retry_manifest.json")["question_retries"], 0)
        self.assertEqual(len(episode.load(batch/"retry_manifest.json")["review_required"]), 11)
        rows, resumed = self.batch(jobs, [answer('{}')] * 11, authorized=True)
        self.assertTrue(all(row["status"] == "FAIL" for row in rows))
        self.assertEqual(resumed.checks, [episode.MODEL])
        self.assertEqual([d["reachable"] for d in episode.load(batch/"retry_manifest.json")["connection_diagnostics"]],
                         [False, True])

    def test_large_authorized_wave_respects_each_cells_remaining_cap_on_resume(self):
        jobs = [job(task_id=f"case{n}") for n in range(11)]
        original = episode._episode

        def stop_after_first_final_retry(path, *args):
            if path.name == "attempt-3" and path.parent.parent.name != "case0":
                raise RuntimeError("interrupted wave")
            return original(path, *args)

        with patch.object(episode, "_episode", stop_after_first_final_retry), self.assertRaisesRegex(RuntimeError, "interrupted wave"):
            self.batch(jobs, [TimeoutError()] * 34, authorized=True)
        batch = self.directory/"batch"
        self.assertEqual(len(list(batch.glob("attempts/*/*/*/attempt-3/result.json"))), 1)
        rows, resumed = self.batch(jobs, [TimeoutError()] * 10, authorized=True)
        self.assertEqual(len(resumed.requests), 10)
        self.assertTrue(all(row["status"] == "UNKNOWN" for row in rows))
        meta = episode.load(batch/"retry_manifest.json")
        self.assertEqual(meta["question_retries"], 33)
        self.assertEqual({u["retries_used"] for u in meta["unknown"]}, {3})
        self.assertFalse(list(batch.glob("attempts/*/*/*/attempt-4")))
        _, exhausted = self.batch(jobs, [], authorized=True)
        self.assertEqual(exhausted.requests, [])
        self.assertEqual(exhausted.checks, [])

    def test_meta_generation_receipt(self):
        fake = FakeClient([answer("Card text")])
        args = ([{"role": "user", "content": "Write a card."}],)
        text, receipt = episode.official_text(self.directory/"meta", *args, _transport=(fake,"mock"))
        self.assertEqual(text, "Card text")
        self.assertEqual(receipt["first_turn_prompt_tokens"], 93)
        self.assertIs(fake.requests[0]["parallel_tool_calls"], False)
        self.assertEqual(episode.official_text(self.directory/"meta", *args, _transport=(fake,"mock"))[0], text)
        self.assertEqual(len(fake.requests), 1)


if __name__ == "__main__":
    unittest.main()
