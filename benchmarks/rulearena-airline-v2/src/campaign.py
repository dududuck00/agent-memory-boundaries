"""Execute a frozen panel. Each batch is idempotent under the recorded input hashes."""
from __future__ import annotations

import argparse
from collections import Counter
import importlib
import json
from pathlib import Path

import analysis
import cards
import episode

SEED = 20261207
ROOT = Path(__file__).resolve().parents[1]
MAIN_ARMS = ("no_card","frozen_old","delete_target_clause","overbroad_revision","scoped_revision")
BRANCHES = ("F1_neutral_review", "F2_total_mismatch", "F3_clause_line_mismatch")


class ReviewRequired(RuntimeError):
    pass


def freeze(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    episode.freeze(path, obj)


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    episode.save(path, obj)


def instance_signature(task):
    # Opaque task identifiers cannot make copies of the same instance independent.
    instance = task["instance"]
    return episode.digest({k:v for k,v in instance.items() if k not in ("case_id", "booking_id")})


def validate(tasks, manifest):
    expected_splits = {"A":30, "B":48, "C":120}
    expected_strata = {"A":30, "B":48, "C1":48, "C2":36, "C3":36}
    by_id = {t["id"]: t for t in tasks}
    if (len(by_id) != len(tasks) or len(tasks) != sum(expected_splits.values()) or
            Counter(t["split"] for t in tasks) != expected_splits or
            manifest.get("task_count", manifest.get("n_tasks")) != len(tasks)):
        raise ValueError("Expected 198 unique tasks across A=30, B=48, C=120")
    if (Counter(t["stratum"] for t in tasks) != expected_strata or
            manifest.get("counts", manifest.get("stratum_counts")) != expected_strata or
            any(t["split"] != t["stratum"][0] for t in tasks)):
        raise ValueError("Incorrect A/B/C subpopulation")
    if len({instance_signature(t) for t in tasks}) != len(tasks):
        raise ValueError("Duplicate instance under different identifiers")
    signatures = {t["id"]: cards.digest((json.dumps(t, ensure_ascii=False, indent=2) + "\n").encode())
                  for t in tasks}
    if signatures != manifest["task_sha256"]:
        raise ValueError("Frozen task signatures disagree with the manifest")
    for key, counts in (("smoke_ids",(6,5,4)),("subset36_ids",(48,36,36))):
        ids = manifest[key]
        if (len(ids) != len(set(ids)) or any(i not in by_id or by_id[i]["split"] != "C" for i in ids) or
                Counter(by_id[i]["stratum"] for i in ids) != dict(zip(("C1","C2","C3"), counts))):
            raise ValueError("Invalid stratified subset: "+key)
    return by_id


def job(task, arm, snapshot, card="", **kwargs):
    return dict(task=task, arm=arm, snapshot=snapshot, card=card, seed=SEED, max_steps=episode.MAX_STEPS, **kwargs)


def crossed(tasks, arms, snapshot):
    return [job(task, arm, snapshot, card) for task in tasks for arm, card in arms.items()]


def compact(rows):
    fields = ("task_id","arm","round","snapshot","stratum","status","parameter_ok","cf_matches","cf_total_matches","total_ok","field_correct","lines_ok","legal_assignment",
              "attributed_stale","pages","tools","first_turn_prompt_tokens","prefix_sha256","usage",
              "cause","schema_error","messages_path","prediction","max_steps","steps_used")
    return [{k:r[k] for k in fields if k in r} for r in rows]


def calibrate(rows, target, planned, margin):
    no_card = [r for r in rows if r["arm"] == "no_card"]
    old = [r for r in rows if r["arm"] == "frozen_old"]
    return {**analysis.calibration_gate(no_card, old, planned, margin),
            "by_stratum":analysis.tables(rows, target)}


def first_per_task(rows):
    """First successful feedback level per distinct task, in frozen manifest order."""
    by_id = {}
    for r in rows:
        if r["status"] == "PASS":
            by_id.setdefault(r["task_id"], r)
    return list(by_id.values())


def subset_rows(rows, ids, arm, label):
    ids = set(ids)
    return [dict(r,arm=label, reused_from=arm) for r in rows if r["arm"] == arm and r["task_id"] in ids]


def parity(rows):
    by_task = {}
    for row in rows:
        by_task.setdefault(row["task_id"], {})[row["arm"]] = row["first_turn_prompt_tokens"]
    valid = all(len(v) == 3 and all(type(n) is int and n>0 for n in v.values())
                and max(v.values())-min(v.values()) <= 3 for v in by_task.values())
    return {"passed":bool(by_task) and valid, "first_turn_prompt_tokens_by_task":by_task}


def server_helper_hashes():
    paths = [Path(__file__).resolve(), Path(episode.__file__).resolve()]
    return {path.name: cards.digest(path.read_bytes()) for path in paths}


def run(workers, authorized_network_retries=False):
    domain = importlib.import_module("domain")
    tasks = cards.read(ROOT/"frozen/tasks.json")
    manifest = cards.read(ROOT/"frozen/manifest.json")
    task_file = ROOT/"frozen/tasks.json"
    expected_hash = manifest.get("tasks_sha256", manifest.get("sha256", {}).get("tasks.json"))
    if cards.digest(task_file.read_bytes()) != expected_hash:
        raise ValueError("Frozen tasks.json differs from the manifest")
    by_id = validate(tasks, manifest)
    root = ROOT/"runs"
    source, diagnostic, holdout = ([t for t in tasks if t["split"] == s] for s in "ABC")
    old, new = ("TY0","TY1") if domain.ID_FIELD == "case_id" else ("R0","R1")
    subset = [by_id[i] for i in manifest["subset36_ids"]]
    smoke = [by_id[i] for i in manifest["smoke_ids"]]
    target = domain.TARGET_SECTION
    arms0 = {"no_card":""}
    all_files = [p for base in ("src","frozen") for p in (ROOT/base).rglob("*")
                 if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"]
    manifest_file = root/"campaign_manifest.json"
    if not manifest_file.exists() and (any(root.rglob("batch_manifest.json")) or
            any(root.rglob("attempts")) or (root/"status.json").exists()):
        raise ValueError("Existing runs lack the campaign manifest needed to resume them")
    campaign_manifest = {"hashes":{str(p.relative_to(ROOT)):cards.digest(p.read_bytes()) for p in all_files},
           "server_helpers":server_helper_hashes(),
           "seed":SEED, "workers":workers, "max_steps":episode.MAX_STEPS, "parallel_tool_calls":False, "model":episode.MODEL,
           "parameters":episode.PARAMETERS,
           "smoke_accuracy_margin_in_tasks":1, "full_accuracy_margin_in_tasks":0, "minimum_page_reduction":0.5}
    campaign_sha = episode.execution_manifest(manifest_file, campaign_manifest, workers, authorized_network_retries)
    plan_status = {}
    def status(name, value, **fields):
        plan_status[name] = dict(state=value, **fields)
        write(root/"status.json",plan_status)
        print(name, value, fields, flush=True)
    def batch(name, jobs):
        directory = root/name
        # Bind every batch cache (including unchanged case IDs) to this precise set of manuals and solvers.
        jobs = [dict(j, campaign_sha256=campaign_sha) for j in jobs]
        rows = episode.run_batch(directory, jobs, domain, workers=workers,
                                 authorized_network_retries=authorized_network_retries)
        planned = {episode.key(j): j for j in jobs}
        keys = [(r["task_id"],r["arm"],r["round"]) for r in rows]
        if len(keys) != len(planned) or set(keys) != set(planned):
            raise ValueError(f"Returned batch differs from the frozen cells in {name}")
        for key,row in zip(keys,rows):
            task_id,arm,round_no = key
            j = planned[key]
            path = Path(row["messages_path"]).resolve()
            trajectory_root = root.resolve()/name/"attempts"/arm/task_id/f"round-{round_no}"
            if (not path.is_relative_to(trajectory_root) or not path.is_file() or
                    row["snapshot"] != j["snapshot"] or row["seed"] != j["seed"] or
                    row["max_steps"] != episode.MAX_STEPS):
                raise ValueError(f"Trajectory provenance differs from the frozen cell {key} in {name}")
            row["stratum"] = j["task"]["stratum"]
        write(root/name/"results.json", compact(rows))
        unknown = [r for r in rows if r["status"] == "UNKNOWN"]
        if unknown:
            status(name, "unknown_after_settlement", count=len(unknown), retry_manifest=name+"/retry_manifest.json")
            raise ReviewRequired(f"{len(unknown)} unresolved units in {name}; see retry_manifest.json")
        return rows
    def summarize(name, rows, groups=("C1","C2","C3","ALL"), **extras):
        write(root/name/"results.json", compact(rows))
        write(root/name/"summary.json", {"tables":analysis.tables(rows,target,groups), **extras})

    src = batch("s0_source",crossed(source, arms0, old))
    successful_sources = [r for r in src if r["status"] == "PASS"]
    source_index = {t["id"]:t for t in source}
    category_scope = [{"categories":sorted({c for t in holdout for c in t["categories"]})}]
    coverage, facts = cards.source_cards(successful_sources, source_index, category_scope, domain)
    coverage["source_attempted_ids"] = [r["task_id"] for r in src]
    coverage["source_pass_ids"] = [r["task_id"] for r in successful_sources]
    write(root/"s0_source"/"coverage.json", coverage)
    if facts is None:
        status("s0_source","halt_source_coverage",missing=coverage["missing_facts"],uncovered=coverage["uncovered_categories"])
        return
    forms = cards.card_set(facts,domain.CARD_EDITS)
    freeze(root/"s0_source/cards.json", forms)
    status("s0_source","complete",passes=sum(r["status"]=="PASS" for r in src),card_tokens=cards.tokens(forms["frozen_old"]))
    arms0["frozen_old"] = forms["frozen_old"]
    initial = batch("g0_smoke",crossed(smoke,arms0,old))
    gate = calibrate(initial,target,15,1)
    write(root/"g0_smoke/gate.json",gate)
    version = "original"
    if not gate["gate_passed"]:
        status("g0_smoke","failed",detail="g0_smoke/gate.json")
        # Diagnose without exposing any held-out instances, predictions, trajectories or counterfactuals.
        audit = cards.response_json(cards.ask(root/"g0_smoke/diagnosis",
            "Inspect this reference card for a specific actionable readability or coverage gap. The "
            "card missed a calibration gate. Return JSON with actionable (boolean), gap, and affected "
            "clause ID. Use a false value if no identifiable formatting or coverage problem exists.",
            {"source_facts":facts,"gate_checks":gate["checks"]}, SEED))
        write(root/"g0_smoke/diagnosis.json",audit)
        if audit.get("actionable") is not True:
            return
        repaired = cards.repair_format(root/"s0_dev/material",facts,SEED)
        forms = cards.card_set(repaired,domain.CARD_EDITS)
        arms0["frozen_old"] = forms["frozen_old"]
        version = "repaired"
    # Round 7 exposed the tariff gap on these same smoke IDs. Check the corrected
    # treatment once on disjoint development bookings before releasing the remainder.
    dev = domain.make_dev_tasks()
    dev_ids = {t["id"] for t in dev}
    dev_instances = {instance_signature(t) for t in dev}
    if (len(dev_ids) != len(dev) or dev_ids & by_id.keys() or len(dev_instances) != len(dev) or
            dev_instances & {instance_signature(t) for t in tasks}):
        raise ValueError("Development task overlap")
    freeze(root/"s0_dev/dev_tasks.json",dev)
    freeze(root/"s0_dev/cards.json",forms)
    dev_rows = batch("s0_dev/paired",crossed(dev,arms0,old))
    dev_gate = calibrate(dev_rows,target,len(dev),1)
    write(root/"s0_dev/gate.json",dev_gate)
    status("s0_dev","passed" if dev_gate["gate_passed"] else "failed",version=version)
    if not dev_gate["gate_passed"]:
        return
    if version == "repaired":
        # New treatment: original no-card cells remain exact matches; replace only changed-card cells.
        initial = [r for r in initial if r["arm"] == "no_card"] + batch("g0_smoke_repaired",
                    crossed(smoke,{"frozen_old":forms["frozen_old"]},old))
        gate = calibrate(initial,target,15,1)
        write(root/"g0_smoke_repaired/gate.json",gate)
        if not gate["gate_passed"]:
            status("g0_smoke_repaired","failed")
            return
    status("g0_smoke_final","passed",version=version)
    remainder = [t for t in holdout if t["id"] not in manifest["smoke_ids"]]
    full = initial + batch("exp0/remainder",crossed(remainder,arms0,old))
    full_gate = calibrate(full,target,len(holdout),0)
    write(root/"exp0/gate.json", full_gate)
    summarize("exp0",full,card_version=version)
    status("exp0","passed" if full_gate["gate_passed"] else "failed")
    if not full_gate["gate_passed"]:
        return

    main = batch("exp1",crossed(holdout,{a:forms.get(a,"") for a in MAIN_ARMS},new))
    summarize("exp1", main)
    status("exp1","complete")
    old_card = forms["frozen_old"]
    arm_instructions = {"general_reminder":"Check that the information you use is current before submitting.",
                        "card_conditional_trigger":"If this case falls under "+domain.CLAUSE_LINE+
                        ", consult the corresponding manual section before applying that memory clause.",
                        "scope_change_bulletin":domain.BULLETIN}
    preuse = subset_rows(main,manifest["subset36_ids"],"frozen_old","natural_reuse")
    preuse += batch("exp2a/interventions",[job(t,a,new,old_card,instruction=text) for t in subset
                                             for a,text in arm_instructions.items()])
    summarize("exp2a",preuse, natural_reuse="exp1/frozen_old; same task, seed, snapshot and budget",
              first_pass_measure="First submitted parameter value, before external feedback; one submission per episode.")
    status("exp2a","complete")
    b_old = batch("exp2b/initial",crossed(diagnostic,{"frozen_old":old_card},new))
    eligible = [r for r in b_old if r["status"]=="FAIL" and r.get("attributed_stale") is True
                and not analysis.section_read(r,target)]
    feedback = dict(zip(BRANCHES,("Review your submission and submit your final answer.",
                  "The submitted total disagrees with the audit. Review your submission and resubmit.",
                  "The audit found a mismatch in "+domain.CLAUSE_LINE+". Review your submission and resubmit.")))
    branch_jobs = [job(by_id[r["task_id"]],a,new,old_card,prefix=cards.trace(r),feedback=f)
                   for r in eligible for a,f in feedback.items()]
    branches = batch("exp2b/branches",branch_jobs) if branch_jobs else []
    for r in branches:
        prefix = next(x for x in eligible if x["task_id"]==r["task_id"])
        if r["prefix_sha256"] != episode.digest(cards.trace(prefix)):
            raise ValueError("Mismatched branch prefix")
    summarize("exp2b",branches,groups=("ALL",),initial=analysis.describe(b_old,target),
              eligibility="strict stale attribution, no successful target-section read before submission",
              eligible_ids=[r["task_id"] for r in eligible])
    status("exp2b","complete",eligible=len(eligible))
    recovered = first_per_task(branches)
    transfer = subset_rows(main,manifest["subset36_ids"],"frozen_old","frozen_old")
    generated = {}
    for i,r in enumerate(recovered[:5],1):
        a = f"auto_card_{i}"
        text = cards.revise_one(root/"exp3"/"generation"/a,r,old_card,SEED)
        if not text:
            raise cards.MaterialError("Empty revision")
        generated[a] = text
        freeze(root/"exp3"/"cards"/(a+".json"),{"text":text,"source_task":r["task_id"],
               "feedback":r["arm"],"source_trace_sha256":cards.digest(Path(r["messages_path"]).read_bytes())})
    if generated:
        transfer += batch("exp3/holdout",crossed(subset,generated,new))
        summarize("exp3",transfer)
    status("exp3","complete" if generated else "no_recovered_sources",card_sources=len(generated),
           distinct_card_texts=len(set(generated.values())))

    # Choose a separate diagnostic experience with a scored, unchanged intermediate.
    sources = None
    for rep in recovered:
        pool = sorted(b_old + recovered, key=lambda r: r["task_id"] == rep["task_id"])
        prot = next((r for r in pool if domain.has_protection(by_id[r["task_id"]],r.get("prediction"))),None)
        origin = next((r for r in src if r["status"]=="PASS" and
                       set(by_id[r["task_id"]]["categories"]) & set(by_id[rep["task_id"]]["categories"])),None)
        if origin and prot:
            sources = dict(origin=origin,repair=rep,protection=prot)
            break
    if not sources:
        status("exp4","no_eligible_repair_protection_pair")
        return
    rep = cards.matched_representations(root/"exp4/material",sources,SEED)
    freeze(root/"exp4/representations.json", rep)
    rep_rows = batch("exp4/first_triplet",crossed(subset[:1],rep["forms"],new))
    api_check = parity(rep_rows)
    write(root/"exp4/api_parity.json",api_check)
    if not api_check["passed"]:
        status("exp4","api_parity_failed")
        return
    rep_rows += batch("exp4/remaining",crossed(subset[1:],rep["forms"],new))
    api_check = parity(rep_rows)
    write(root/"exp4/api_parity.json",api_check)
    summarize("exp4",rep_rows, token_parity=api_check, source_roles={k:v["task_id"] for k,v in sources.items()})
    status("exp4","complete" if api_check["passed"] else "api_parity_failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--authorize-network-retries", action="store_true",
                        help="Authorize retries above ten UNKNOWN units when all are network failures and the endpoint is reachable")
    args = parser.parse_args()
    if not 1 <= args.workers <= 16:
        parser.error("--workers must be in 1..16")
    with episode.locked(ROOT/"runs"/"campaign_lock"):
        run(args.workers, authorized_network_retries=args.authorize_network_retries)
