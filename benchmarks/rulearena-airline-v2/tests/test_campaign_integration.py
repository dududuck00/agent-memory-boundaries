"""Offline end-to-end campaign wiring on the real frozen panel. No network transport."""
import contextlib
import io
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

PANEL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PANEL/"src"))
import campaign
import cards
import domain
import episode
from test_episode import action, answer, retry_select


class ScriptedCampaign:
    """Produce scored golden/stale submissions and known reads through the actual runner."""
    def __init__(self, halt_smoke=False, halt_full=False, bad_parity=False, repair_smoke=False,
                 failed_sources=False, halt_dev=False):
        self.halt_smoke = halt_smoke
        self.halt_full = halt_full
        self.bad_parity = bad_parity
        self.repair_smoke = repair_smoke
        self.failed_sources = failed_sources
        self.halt_dev = halt_dev
        self.stage = None
        self.populations = {}
        self.gold = {}
        self.run_batch = episode.run_batch
        self.revisions = []

    def prediction(self, task, snapshot):
        key = (task["id"], snapshot)
        if key not in self.gold:
            if domain.ID_FIELD == "case_id":
                from tax_solver import compute
                self.gold[key] = compute(task["instance"], snapshot)
            else:
                from airline_solver import solve
                self.gold[key] = solve(task, snapshot)
        return self.gold[key]

    def actions(self, job):
        task, snapshot, arm = job["task"], job["snapshot"], job["arm"]
        old = "TY0" if domain.ID_FIELD == "case_id" else "R0"
        script = [action(domain.GETTER_NAME, {domain.ID_FIELD: task["id"]})]
        if task["split"] == "A":
            sections = domain.list_manual_sections(snapshot)
            for s in sections:
                for page in range(1, s["page_count"] + 1):
                    script.append(action("read_manual_page", {"section_id":s["section_id"],"page":page}))
        elif (arm == "no_card" or (self.halt_smoke and snapshot == old) or
              (self.halt_full and self.stage == "exp0/remainder") or
              (self.repair_smoke and self.stage == "g0_smoke") or
              (self.halt_dev and self.stage == "s0_dev/paired")):
            script.append(action("read_manual_page", {"section_id":domain.TARGET_SECTION,"page":1}))
        silent = arm == "frozen_old" and snapshot != old and task["stratum"] in ("B", "C1")
        prediction = {} if task["split"] == "A" and self.failed_sources else self.prediction(task, old if silent else snapshot)
        script.append(answer(json.dumps(prediction)))
        assert len(script) <= episode.MAX_STEPS
        return script

    def batch(self, directory, jobs, domain, workers, authorized_network_retries=False):
        jobs = list(jobs)
        self.stage = directory.relative_to(campaign.ROOT/"runs").as_posix()
        self.populations[self.stage] = len(jobs)
        registry = {}
        for j in jobs:
            assert len(j["campaign_sha256"]) == 64
            assert j["max_steps"] == episode.MAX_STEPS == 30
            initial = episode._initial(j,domain)
            registry.setdefault(j["task"]["id"], []).append((initial, self.actions(j), j["arm"]))
        def create(**payload):
            msgs = payload["messages"]
            tid = re.search(r"(?:booking_id|case_id): ([A-Za-z0-9-]+)", msgs[1]["content"]).group(1)
            for initial, scripted, arm in registry[tid]:
                if msgs[:len(initial)] == initial:
                    break
            else:
                raise AssertionError("Outgoing messages changed the frozen prefix")
            index = (len(msgs)-len(initial))//2
            msg = scripted[index]
            reason = "tool_calls" if msg.get("tool_calls") else "stop"
            body = {"choices":[{"message":msg,"finish_reason":reason}],
                    "usage":{"prompt_tokens":525 if self.bad_parity and arm == "condition_scoped_card" else 521,
                             "completion_tokens":55}}
            return SimpleNamespace(model_dump=lambda mode:body,_request_id=f"mock-{index}")
        fixture = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        return self.run_batch(directory, jobs, domain, workers, _transport=(fixture,"mock://test"),
                              _retry_round=retry_select, authorized_network_retries=authorized_network_retries)

    def ask(self, path, instruction, payload, seed):
        if path.name.startswith('auto_card_'):
            self.revisions.append(payload["review_episode"])
            return "Automated revision " + path.name
        if path.name == 'select':
            return json.dumps({k:[v[-1]] for k,v in payload.items()})
        if path.name.startswith('render-'):
            raw = payload["raw_trace_excerpt"]
            return json.dumps({"flat_prose_summary": raw.replace(" | ", " = "),
                               "condition_scoped_card": raw.replace(" | ", " - ")})
        if path.name.startswith('audit-'):
            return json.dumps({"equivalent": True, "repair_and_protection": True,
                               "flat_prose_format": True, "condition_scoped_format": True, "discrepancies":[]})
        if path.name == "rewrite" and self.repair_smoke:
            return json.dumps({k:v.replace(" ", " ", 1) for k,v in payload.items()})
        if path.name == "audit" and self.repair_smoke:
            return '{"equivalent":true,"discrepancies":[]}'
        if path.name == "diagnosis" and self.repair_smoke:
            assert set(payload) == {"source_facts", "gate_checks"}
            return '{"actionable":true,"gap":"formatting","affected_clause":"first"}'
        if path.name == "diagnosis":
            return '{"actionable":false,"gap":"No gap."}'
        raise AssertionError(f"Unexpected generation {path}")


class CampaignIntegration(unittest.TestCase):
    def run_offline(self, root, driver):
        for folder in ("src", "frozen"):
            (root/folder).symlink_to(PANEL/folder, target_is_directory=True)
        # The response and tokenizer fixtures test the parity gate's control flow.
        # Exact tokenization and model-reported usage are separately verified by the live gate.
        def fake_tokens(text):
            if text.startswith(("origin |", "origin =", "origin -")):
                return len(text.encode())
            return 211
        source_cards = cards.source_cards
        def from_current_sources(rows, index, scope, module):
            self.assertEqual(len(index), 30)
            self.assertTrue(all(t["split"] == "A" for t in index.values()))
            self.assertTrue(all(r["status"] == "PASS" and r["task_id"] in index for r in rows))
            self.assertTrue(all(set(item) == {"categories"} for item in scope))
            return source_cards(rows, index, scope, module)
        with patch.object(campaign,"ROOT",root), \
                patch.object(episode,"run_batch",driver.batch), patch.object(cards,"ask",driver.ask), \
                patch.object(cards,"tokens",fake_tokens), patch.object(cards,"source_cards",from_current_sources), \
                contextlib.redirect_stdout(io.StringIO()):
            campaign.run(workers=4)

    def test_all_panels_stages_and_denominators(self):
        driver = ScriptedCampaign()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.run_offline(root,driver)
            results = root/"runs"
            manifest = cards.read(results/"campaign_manifest.json")
            self.assertEqual(manifest["max_steps"], 30)
            self.assertEqual(manifest["parameters"], episode.PARAMETERS)
            source_files = cards.read(results/"s0_source/batch_manifest.json")["files"]
            self.assertTrue(any(name.endswith("_solver.py") for name in source_files))
            self.assertTrue(any(name.endswith("_manual.py") for name in source_files))
            status = cards.read(results/"status.json")
            self.assertEqual(status["exp4"]["state"],"complete")
            self.assertEqual(driver.populations, {
                "s0_source":30,"g0_smoke":30,"s0_dev/paired":36,"exp0/remainder":210,"exp1":600,
                "exp2a/interventions":360,"exp2b/initial":48,"exp2b/branches":144,
                "exp3/holdout":600,"exp4/first_triplet":3,"exp4/remaining":357})
            self.assertEqual(cards.read(results/"exp0/gate.json")["both_pass"],120)
            main = cards.read(results/"exp1/summary.json")["tables"]
            self.assertEqual(main["C1"]["arms"]["frozen_old"]["pass"],0)
            self.assertEqual(main["C2"]["arms"]["frozen_old"]["pass"],36)
            self.assertEqual(main["C3"]["arms"]["frozen_old"]["pass"],36)
            pair = main["C1"]["pairs"]["frozen_old -> scoped_revision"]
            self.assertEqual(pair["old_wrong_new_right"],48)
            self.assertAlmostEqual(pair["mcnemar_exact_two_sided_p"],2**-47)
            self.assertEqual(len(cards.read(results/"exp2a/results.json")),480)
            rows = cards.read(results/"exp2b/results.json")
            self.assertEqual(len({r["prefix_sha256"] for r in rows}),48)
            self.assertEqual(len(driver.revisions),5)
            self.assertTrue(cards.read(results/"exp4/api_parity.json")["passed"])
            self.assertEqual(len(cards.read(results/"exp4/results.json")),360)
            roles = cards.read(results/"exp4/summary.json")["source_roles"]
            self.assertEqual(len(set(roles.values())),3)

    def test_actor_selection_and_resume_identity(self):
        default = episode.request_parameters({})
        self.assertEqual((default["model"], default["reasoning_effort"]), ("gpt-6-luna", "none"))
        selected = episode.request_parameters({"RULEARENA_MODEL":"other-actor", "RULEARENA_REASONING_EFFORT":"low"})
        self.assertEqual(selected, dict(default, model="other-actor", reasoning_effort="low"))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"campaign_manifest.json"
            doc = {"model":selected["model"], "parameters":selected, "workers":2}
            first = episode.execution_manifest(path, doc, 2, False)
            self.assertEqual(episode.execution_manifest(path, doc, 1, False), first)
            for modified in [dict(selected, model="different-actor"), dict(selected, reasoning_effort="none")]:
                changed = dict(doc, model=modified["model"], parameters=modified)
                with self.assertRaisesRegex(ValueError, "Frozen inputs differ"):
                    episode.execution_manifest(path, changed, 1, True)
            self.assertEqual(episode.load(path)["parameters"], selected)

    def test_worker_changes_preserve_original_cell_identity_and_append_execution_log(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"campaign_manifest.json"
            original = {"workers":8, "hashes":{"src/episode.py":"a"*64}, "seed":123}
            campaign.freeze(path, original)
            identity = episode.execution_manifest(path, dict(original, workers=2), 2, False)
            self.assertEqual(identity, episode.digest(original))
            self.assertEqual(episode.load(path)["workers"], 8)
            single = path.read_bytes()
            self.assertEqual(episode.execution_manifest(path, dict(original, workers=2), 2, False), identity)
            self.assertEqual(path.read_bytes(), single)
            episode.execution_manifest(path, dict(original, workers=3), 3, True)
            logs = episode.load(path)["resumed_runs"]
            self.assertEqual([e["workers"] for e in logs], [2,3])
            self.assertEqual(logs[0], json.loads(single)["resumed_runs"][0])
            self.assertNotIn("authorized_runner_updates", episode.load(path))

    def test_authorized_runner_transition_rejects_scientific_or_subsequent_changes(self):
        scenarios = (("campaign_manifest.json", "hashes", ("src/episode.py", "src/campaign.py")),
                     ("batch_manifest.json", "files", ("src/episode.py",)))
        for filename, key, runner_names in scenarios:
            with self.subTest(manifest=filename), tempfile.TemporaryDirectory() as temp:
                path = Path(temp)/filename
                before = {name:"a"*64 for name in runner_names}
                after = {name:"b"*64 for name in runner_names}
                inputs = {"src/domain.py":"D", "frozen/tasks.json":"T"}
                original = {key:{**inputs, **before}, "seed":123}
                if filename == "campaign_manifest.json":
                    original["workers"] = 8
                campaign.freeze(path, original)
                current = dict(original)
                current[key] = {**inputs, **after}
                identity = episode.digest(original)
                # Only the two verified production manifests are admitted in the real runner.
                with self.assertRaisesRegex(ValueError,"Frozen inputs differ"):
                    episode.execution_manifest(path, current, 3, True)
                release_path = Path(temp)/"runner_release.json"
                episode.save(release_path, {"from":before, "to":after})
                with patch.dict(episode.ROUND4_SOURCE_MANIFESTS,{filename:{identity}}), \
                        patch.object(episode,"RUNNER_RELEASE",release_path):
                    with self.assertRaisesRegex(ValueError,"authorize-network-retries"):
                        episode.execution_manifest(path, current, 3, False)
                    with self.assertRaisesRegex(ValueError,"Frozen inputs differ"):
                        episode.execution_manifest(path, dict(current, seed=456), 3, True)
                    for field in inputs:
                        changed = dict(current)
                        changed[key] = dict(current[key], **{field:"X"})
                        with self.assertRaisesRegex(ValueError,"Frozen inputs differ"):
                            episode.execution_manifest(path, changed, 3, True)
                    altered = dict(current)
                    altered[key] = dict(current[key], **{"src/episode.py":"c"*64})
                    with self.assertRaisesRegex(ValueError,"Frozen inputs differ"):
                        episode.execution_manifest(path,altered,3,True)
                    self.assertEqual(episode.load(path),original)
                    self.assertEqual(episode.execution_manifest(path,current,3,True),identity)
                    saved = episode.load(path)
                    upgrade, = saved["authorized_runner_updates"]
                    self.assertEqual(upgrade["from"],before)
                    self.assertEqual(upgrade["to"],after)
                    self.assertEqual(upgrade["authorized_by"],"--authorize-network-retries")
                    self.assertEqual(saved[key],original[key])
                    self.assertEqual(episode.execution_manifest(path,current,2,False),identity)
                    self.assertEqual(episode.load(path)["authorized_runner_updates"],[upgrade])
                    changed = dict(current)
                    changed[key] = dict(current[key], **{"src/episode.py":"c"*64})
                    for forbidden in (original, changed):
                        with self.assertRaisesRegex(ValueError,"Frozen inputs differ"):
                            episode.execution_manifest(path,forbidden,2,True)

    def test_freeze_rejects_duplicate_instances_stale_manifest_and_source_in_holdout(self):
        tasks = cards.read(PANEL/"frozen/tasks.json")
        manifest = cards.read(PANEL/"frozen/manifest.json")
        self.assertEqual(len(campaign.validate(tasks, manifest)), 198)
        duplicate = [dict(t) for t in tasks]
        duplicate[1]["instance"] = duplicate[0]["instance"]
        with self.assertRaisesRegex(ValueError, "Duplicate instance"):
            campaign.validate(duplicate, manifest)
        corrupted = dict(manifest, task_sha256={})
        with self.assertRaisesRegex(ValueError, "task signatures"):
            campaign.validate(tasks, corrupted)
        contaminated = list(manifest["smoke_ids"])
        contaminated[0] = next(t["id"] for t in tasks if t["split"] == "A")
        with self.assertRaisesRegex(ValueError, "Invalid stratified subset"):
            campaign.validate(tasks, dict(manifest, smoke_ids=contaminated))

    def test_smoke_repair_reuses_only_the_fifteen_original_no_card_cells(self):
        driver = ScriptedCampaign(repair_smoke=True, halt_full=True)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.run_offline(root, driver)
            runs = root/"runs"
            self.assertFalse(cards.read(runs/"g0_smoke/gate.json")["gate_passed"])
            self.assertTrue(cards.read(runs/"s0_dev/gate.json")["gate_passed"])
            self.assertEqual(driver.populations["s0_dev/paired"],36)
            self.assertTrue(cards.read(runs/"g0_smoke_repaired/gate.json")["gate_passed"])
            self.assertEqual(driver.populations["g0_smoke_repaired"],15)
            self.assertEqual(driver.populations["exp0/remainder"],210)
            self.assertNotIn("exp1",driver.populations)
            rows = cards.read(runs/"exp0/results.json")
            self.assertEqual(len({(r["arm"],r["task_id"]) for r in rows}),240)
            cohort = set(cards.read(PANEL/"frozen/manifest.json")["smoke_ids"])
            for row in rows:
                if row["task_id"] in cohort:
                    location = "g0_smoke" if row["arm"] == "no_card" else "g0_smoke_repaired"
                else:
                    location = "exp0/remainder"
                self.assertTrue(Path(row["messages_path"]).is_relative_to((runs/location).resolve()))

    def test_prior_and_unmanifested_campaign_artifacts_are_rejected_before_any_dispatch(self):
        for previous_manifest in (True,False):
            with self.subTest(previous_manifest=previous_manifest), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                runs = root/"runs"
                (runs/"s0_source/attempts").mkdir(parents=True)
                if previous_manifest:
                    episode.save(runs/"campaign_manifest.json", {"previous_manual_hash":"superseded"})
                sentinel = runs/"s0_source/attempts/old_receipt.json"
                episode.save(sentinel, {"old":True})
                driver = ScriptedCampaign()
                with self.assertRaisesRegex(ValueError,"Frozen inputs differ|lack the campaign manifest"):
                    self.run_offline(root,driver)
                self.assertEqual(driver.populations, {})
                self.assertEqual(episode.load(sentinel), {"old": True})

    def test_one_fact_requires_two_distinct_passing_source_witnesses(self):
        scope = [{"categories":["left","right"]}]
        tasks = {tid:{"id":tid, "split":split, "categories":["left","right"]}
                 for tid,split in (("a1","A"),("a2","A"),("c1","C"))}
        def joint(observations):
            by_side = {pred["observed"]:task["id"] for task,pred,pages,messages in observations}
            return {"rule":list(by_side.values())} if set(by_side) == {"left","right"} else {}
        module = SimpleNamespace(CARD_FACTS={"rule":"Both cases jointly identify the rule."},
                                 CATEGORY_FACTS={"left":["rule"],"right":["rule"]},
                                 CARD_EDITS={"delete_target_clause":{"rule":""}},
                                 source_categories=lambda t,p: [p["observed"]],
                                 source_evidence=lambda t,p,pages,messages: [],
                                 complementary_source_evidence=joint)
        with tempfile.TemporaryDirectory() as tmp:
            rows = []
            for tid,side in (("a1","left"),("a2","right")):
                path = Path(tmp)/tid/"messages.json"
                episode.save(path,[{"role":"assistant","content":side}])
                rows.append(dict(task_id=tid,status="PASS",prediction={"observed":side},
                                 pages=[{"section_id":side,"page":1}],messages_path=str(path)))
            coverage, facts = cards.source_cards(rows,tasks,scope,module)
            self.assertEqual(facts,module.CARD_FACTS)
            self.assertEqual(coverage["category_sources"],{"left":["a1"],"right":["a2"]})
            receipts = coverage["source_support"]["rule"]
            self.assertEqual(len(receipts),2)
            for row,receipt in zip(rows,receipts):
                self.assertEqual(receipt["task_id"],row["task_id"])
                self.assertEqual(receipt["jointly_supported_by"],["a1","a2"])
                self.assertEqual(receipt["messages_sha256"],cards.digest(Path(row["messages_path"]).read_bytes()))
                self.assertEqual(receipt["pages"],row["pages"])
            one = [rows[0],dict(rows[1],status="FAIL")]
            coverage, facts = cards.source_cards(one,tasks,scope,module)
            self.assertIsNone(facts)
            self.assertEqual(coverage["missing_facts"],["rule"])
            self.assertEqual(coverage["uncovered_categories"],["right"])
            # A passing trajectory may witness the full clause without exercising both categories.
            module.source_evidence = lambda t,p,pages,messages: ["rule"]
            coverage, facts = cards.source_cards(one,tasks,scope,module)
            self.assertEqual(facts,module.CARD_FACTS)
            self.assertEqual(coverage["missing_facts"],[])
            self.assertEqual(coverage["uncovered_categories"],["right"])
            self.assertEqual(coverage["category_sources"]["right"],[])
            self.assertEqual([r["task_id"] for r in coverage["source_support"]["rule"]],["a1"])
            with self.assertRaisesRegex(cards.MaterialError, "outside Split A"):
                cards.source_cards([rows[0],dict(rows[1],task_id="c1")],tasks,scope,module)

    def test_external_source_receipt_cannot_enter_current_card_formation(self):
        driver = ScriptedCampaign()
        current_batch = driver.batch
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            other = root/"previous_snapshot/messages.json"
            episode.save(other, [{"role":"assistant","content":"Saved prior run"}])
            def external_receipt(directory,jobs,domain,workers,authorized_network_retries):
                rows = current_batch(directory,jobs,domain,workers,authorized_network_retries)
                rows[0]["messages_path"] = str(other)
                return rows
            with patch.object(driver,"batch",external_receipt), self.assertRaisesRegex(ValueError,"Trajectory provenance"):
                self.run_offline(root,driver)
            self.assertEqual(driver.populations, {"s0_source":30})
            self.assertFalse((root/"runs/s0_source/coverage.json").exists())

    def test_failed_source_trajectories_do_not_supply_any_card_fact(self):
        driver = ScriptedCampaign(failed_sources=True)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.run_offline(root,driver)
            self.assertEqual(driver.populations, {"s0_source":30})
            coverage = cards.read(root/"runs/s0_source/coverage.json")
            self.assertEqual(len(coverage["source_attempted_ids"]),30)
            self.assertEqual(coverage["source_pass_ids"], [])
            self.assertEqual(set(coverage["missing_facts"]),set(coverage["required_facts"]))
            self.assertFalse(any(coverage["source_support"].values()))
            self.assertFalse((root/"runs/s0_source/cards.json").exists())

    def test_first_triplet_api_parity_failure(self):
        driver = ScriptedCampaign(bad_parity=True)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.run_offline(root, driver)
            status = cards.read(root/"runs/status.json")
            self.assertEqual(status["exp4"]["state"], "api_parity_failed")
            self.assertEqual(driver.populations["exp4/first_triplet"], 3)
            self.assertNotIn("exp4/remaining", driver.populations)
            self.assertFalse(cards.read(root/"runs/exp4/api_parity.json")["passed"])

    def test_no_protection_source_skips_representation_comparison(self):
        driver = ScriptedCampaign()
        with tempfile.TemporaryDirectory() as temp, patch.object(domain, "has_protection", return_value=False):
            root = Path(temp)
            self.run_offline(root, driver)
            status = cards.read(root/"runs/status.json")
            self.assertEqual(status["exp3"]["state"], "complete")
            self.assertEqual(status["exp4"]["state"], "no_eligible_repair_protection_pair")
            self.assertNotIn("exp4/first_triplet", driver.populations)

    def test_full_gate_failure_stops_before_migration(self):
        driver = ScriptedCampaign(halt_full=True)
        with tempfile.TemporaryDirectory() as temp:
            self.run_offline(Path(temp), driver)
            self.assertEqual(driver.populations, {"s0_source":30,"g0_smoke":30,"s0_dev/paired":36,"exp0/remainder":210})
            gate = cards.read(Path(temp)/"runs/exp0/gate.json")
            self.assertFalse(gate["gate_passed"])
            self.assertAlmostEqual(gate["relative_page_reduction"],0.125)

    def test_corrected_card_requires_disjoint_dev_success_before_remaining_45_pairs(self):
        driver = ScriptedCampaign(halt_dev=True)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.run_offline(root,driver)
            self.assertEqual(driver.populations, {"s0_source":30,"g0_smoke":30,"s0_dev/paired":36})
            self.assertTrue(cards.read(root/"runs/g0_smoke/gate.json")["gate_passed"])
            self.assertFalse(cards.read(root/"runs/s0_dev/gate.json")["gate_passed"])
            self.assertEqual(cards.read(root/"runs/status.json")["s0_dev"]["state"],"failed")

    def test_smoke_failure_prevents_full_and_migrated_batches(self):
        driver = ScriptedCampaign(halt_smoke=True)
        with tempfile.TemporaryDirectory() as temp:
            self.run_offline(Path(temp),driver)
            self.assertEqual(driver.populations, {"s0_source":30,"g0_smoke":30})
            gate = cards.read(Path(temp)/"runs/g0_smoke/gate.json")
            self.assertFalse(gate["gate_passed"])
            self.assertEqual(gate["relative_page_reduction"],0)


if __name__ == "__main__":
    unittest.main()
