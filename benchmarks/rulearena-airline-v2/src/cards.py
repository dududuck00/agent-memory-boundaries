"""Source-only card formation, revision and matched four-question-panel memory materials."""
import hashlib
import json
from pathlib import Path

MIN_CARD_TOKENS = 190
MAX_CARD_TOKENS = 420


class MaterialError(RuntimeError):
    """The specified material could not be constructed from the available evidence."""


def digest(data):
    return hashlib.sha256(data).hexdigest()


def tokens(text):
    import tiktoken
    return len(tiktoken.get_encoding("o200k_base").encode(text))


def read(path):
    return json.loads(Path(path).read_text())


def trace(row):
    return read(row["messages_path"])


def messages(instruction, payload):
    return [{"role": "system", "content": instruction},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]


def source_cards(source, tasks, holdout, domain):
    """Extract only witnessed facts into the fixed English codebook, retaining per-fact support."""
    required_categories = {c for t in holdout for c in t["categories"]}
    required = {f for c in required_categories for f in domain.CATEGORY_FACTS[c]}
    support = {f: [] for f in domain.CARD_FACTS}
    category_sources = {c: [] for c in required_categories}
    source_categories = getattr(domain, "source_categories", None)
    observed, receipts = [], {}
    for row in source:
        task = tasks[row["task_id"]]
        if task["split"] != "A":
            raise MaterialError("Source extraction received a task outside Split A")
        if row["status"] != "PASS":
            continue
        categories = source_categories(task, row["prediction"]) if source_categories else task["categories"]
        for category in required_categories.intersection(categories):
            category_sources[category].append(task["id"])
        messages = trace(row)
        observed.append((task, row["prediction"], row["pages"], messages))
        receipt = {"task_id": row["task_id"], "messages_sha256":digest(Path(row["messages_path"]).read_bytes()),
                   "pages": row["pages"]}
        receipts[row["task_id"]] = receipt
        for fact in domain.source_evidence(task, row["prediction"], row["pages"], messages=messages):
            support[fact].append(receipt)
    joint_evidence = getattr(domain, "complementary_source_evidence", None)
    if joint_evidence is not None:
        for fact, task_ids in joint_evidence(observed).items():
            if support[fact]:
                continue
            group = sorted(set(task_ids))
            for task_id in group:
                support[fact].append(dict(receipts[task_id], jointly_supported_by=group))
    missing = sorted(required - {k for k, v in support.items() if v})
    uncovered = sorted(c for c,ids in category_sources.items() if not ids)
    result = {"source_support": support, "required_facts": sorted(required), "missing_facts": missing,
              "required_categories": sorted(required_categories), "uncovered_categories": uncovered,
              "category_sources": category_sources}
    if missing:
        return result, None
    facts = {k: v for k, v in domain.CARD_FACTS.items() if support[k]}
    if not set().union(*[set(v) for v in domain.CARD_EDITS.values()]).issubset(facts):
        raise MaterialError("A manipulated clause lacks source evidence")
    return result, facts


def text_forms(facts, edits, separator="\n"):
    forms = {}
    for name, override in {"frozen_old": {}, **edits}.items():
        forms[name] = separator.join(override.get(k, v) for k, v in facts.items() if override.get(k, v))
    return forms


def card_set(facts, edits):
    forms = text_forms(facts, edits)
    count = tokens(forms["frozen_old"])
    if not MIN_CARD_TOKENS <= count <= MAX_CARD_TOKENS:
        raise MaterialError(f"Old card has {count} o200k tokens (expected {MIN_CARD_TOKENS}–{MAX_CARD_TOKENS})")
    return forms


def response_json(text):
    return json.loads(text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip())


def ask(path, instruction, payload, seed):
    from episode import official_text
    output, _ = official_text(path, messages(instruction, payload), seed=seed)
    return output.strip()


def revise_one(directory, source, old, seed):
    payload = {"existing_memory": old, "review_episode": trace(source)}
    instruction = ("Update the reusable memory from this completed episode. Preserve useful unaffected rules. "
                   "Write only the updated English memory, without commentary or instructions to verify. "
                   f"Use {MIN_CARD_TOKENS} to {MAX_CARD_TOKENS} o200k_base tokens.")
    return ask(directory, instruction, payload, seed)


def repair_format(directory, facts, seed):
    """Allow a single formatting pass on the old card. Clause identities remain fixed across variants."""
    instruction = ("Improve readability of this English reference card while retaining exactly the facts, "
                   "values, units, and conditions of every entry. Keep each claim under its original JSON key. "
                   f"Use {MIN_CARD_TOKENS} to {MAX_CARD_TOKENS} o200k_base tokens for the newline-joined "
                   "values. Return JSON only; no extra facts or reminders.")
    value = response_json(ask(directory/"rewrite", instruction, facts, seed))
    if set(value) != set(facts) or not all(isinstance(v, str) and v.strip() for v in value.values()):
        raise MaterialError("Reformatted card lost clause boundaries")
    audit = response_json(ask(directory/"audit", "Compare each pair of corresponding entries for exact factual "
                              "equivalence in all conditions, units, values and scope. Return JSON with "
                              "equivalent (boolean) and discrepancies (array).", {"before": facts, "after":value}, seed))
    if audit.get("equivalent") is not True or audit.get("discrepancies") != []:
        raise MaterialError("Reformatted card failed fact-equivalence audit")
    return {k: value[k] for k in facts}


def excerpts(directory, sources, seed):
    # The observed tool/assistant strings are authoritative. An extractor may select spans, never invent them.
    evidence = {}
    for label, row in sources.items():
        evidence[label] = [m["content"] for m in trace(row)
                           if m["role"] in ("tool","assistant") and isinstance(m.get("content"), str)]
    instruction = (
        "Select short verbatim excerpts for a matched memory comparison. For each of the three roles, "
        "supply 1 to 4 (STRICTLY AT MOST 4) distinct exact contiguous spans from that role's source strings. Choose "
        "complete scope/relationship and numerical evidence: for EVERY role (origin, repair, protection), "
        "you MUST include both the input/rule condition span AND the scored outcome span (adopted_limit_lb and fee outcome). "
        "origin must show the earlier U.S. First/Business complimentary 70 lb rule and outcome; "
        "repair must show the corrected U.S. First/Business complimentary 55 lb rule and outcome; "
        "protection must show the unchanged Main Cabin (P2) paid 50 lb bag (base_fee > 0, overweight_fee > 0) and outcome (do NOT focus on P1's Business bag in protection). "
        "Include conditions that distinguish the corrected rule from the protected application. "
        "Omit unrelated fields, case IDs, and private reasoning. Use around 220-280 tokens total across all spans. "
        "Return JSON mapping each role to an array of 1 to 4 strings. Copy punctuation and whitespace exactly.")
    payload = dict(evidence)
    for attempt in (1, 2, 3):
        subdir = directory/"select" if attempt == 1 else directory/f"select-{attempt}"
        raw = response_json(ask(subdir, instruction, payload, seed))
        if set(raw) != set(sources):
            if attempt == 3:
                raise MaterialError("Missing source role in RQ4 extraction")
            payload["feedback"] = f"Keys must be exactly {sorted(sources)}"
            continue
        spans = []
        ok = True
        for role, row in sources.items():
            selected = raw[role]
            if not isinstance(selected, list) or not 1 <= len(selected) <= 4:
                ok = False
                payload["feedback"] = f"Role {role!r} had {len(selected) if isinstance(selected, list) else type(selected).__name__} items; MUST be a list of 1 to 4 strings."
                break
            for v in selected:
                i = next((i for i,msg in enumerate(evidence[role]) if isinstance(v,str) and v.strip() and v in msg), None)
                if i is None:
                    ok = False
                    payload["feedback"] = f"Span in {role!r} not found verbatim in source strings."
                    break
                spans.append({"role":role,"task_id":row["task_id"],"message_content_sha256":
                              digest(evidence[role][i].encode()), "verbatim":v})
            if not ok:
                break
        if ok:
            return spans
    raise MaterialError("Invalid raw trace excerpt selection")


def matched_representations(directory, sources, seed):
    spans = excerpts(directory, sources, seed)
    lines = [s["role"]+" | "+s["verbatim"] for s in spans]
    raw = "\n".join(lines)
    n = tokens(raw)
    payload = {"raw_trace_excerpt":raw, "target_o200k_tokens":n}
    instruction = (
        "Create a flat prose summary and a condition-scoped English card of these trace excerpts. "
        "Both must carry exactly the same factual information as the excerpts including roles, "
        "amounts, exceptions, conditions, and concrete observed values. Preserve both repair and protection. "
        "Do not add advice, verification prompts, conjectured rules or explanations. Match the stated "
        "token budget closely. Output JSON with flat_prose_summary and condition_scoped_card as strings.")
    for attempt in range(1, 9):
        generated = response_json(ask(directory/f"render-{attempt}", instruction, payload, seed))
        forms = {"raw_trace_excerpt":raw, **{k:generated[k] for k in ("flat_prose_summary","condition_scoped_card")}}
        counts = {k:tokens(v) for k,v in forms.items()}
        if (len({" ".join(s.split()).casefold() for s in forms.values()}) == 3 and
                max(counts.values())-min(counts.values()) <= 15):
            audit = response_json(ask(directory/f"audit-{attempt}", "Audit these three versions for equivalence. "
                                      "Every condition, number, outcome and exception must be present in all three. "
                                      "Check that they convey a real earlier rule use, a corrected changed rule, and "
                                      "an unaffected rule preserved under the new snapshot. Reject new reminders, "
                                      "unwarranted generalization and ambiguity about scope. Return JSON with "
                                      "equivalent and repair_and_protection booleans. Also report flat_prose_format and "
                                      "condition_scoped_format booleans: the summary must be connected sentences, "
                                      "and the card must group claims by their conditions; reject merely relabeled "
                                      "excerpts. List all discrepancies in a discrepancies array.", forms, seed))
            if (all(audit.get(key) is True for key in ("equivalent","repair_and_protection",
                        "flat_prose_format","condition_scoped_format")) and audit.get("discrepancies") == []):
                return {"forms":forms, "token_counts":counts, "spans":spans, "audit":audit}
            payload["audit"] = audit
        deltas = {k: n - counts[k] for k in ("flat_prose_summary", "condition_scoped_card")}
        payload.update(previous_rendering=generated, measured_counts=counts, token_deltas_needed=deltas,
                       length_feedback=f"Target is {n} tokens. Adjust length by {deltas} tokens without changing facts.")
    raise MaterialError("RQ4 source-only representations failed semantic or tokenizer parity")
