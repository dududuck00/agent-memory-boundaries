"""Source-only card formation, revision and matched four-question-panel memory materials."""
import hashlib
import json
import re
from itertools import product
from pathlib import Path

MIN_CARD_TOKENS = 190
MAX_CARD_TOKENS = 600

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
                   f"Aim for {MIN_CARD_TOKENS} to {MAX_CARD_TOKENS} o200k_base tokens.")
    return ask(directory, instruction, payload, seed)


def repair_format(directory, facts, seed):
    """Allow a single formatting pass on the old card. Clause identities remain fixed across variants."""
    instruction = ("Improve readability of this English reference card while retaining exactly the facts, "
                   "values, units, and conditions of every entry. Keep each claim under its original JSON key. "
                   f"Use {MIN_CARD_TOKENS} to {MAX_CARD_TOKENS} o200k_base tokens for the values joined by newlines. "
                   "Return JSON with the original keys and no extra facts or reminders.")
    value = response_json(ask(directory/"rewrite", instruction, facts, seed))
    if set(value) != set(facts) or not all(isinstance(v, str) and v.strip() for v in value.values()):
        raise MaterialError("Reformatted card lost clause boundaries")
    audit = response_json(ask(directory/"audit", "Compare each pair of corresponding entries for exact factual "
                              "equivalence in all conditions, units, values and scope. Return JSON with "
                              "equivalent (boolean) and discrepancies (array).", {"before": facts, "after":value}, seed))
    if audit.get("equivalent") is not True or audit.get("discrepancies") != []:
        raise MaterialError("Reformatted card failed fact-equivalence audit")
    return {k: value[k] for k in facts}


def matched_representations(directory, sources, seed):
    """Construct three renderings from the same scored A/B transcript fields."""
    spans = []
    def field(role, label, text, key):
        match = re.search(r'"' + re.escape(key) + r'"\s*:\s*("(?:[^"\\]|\\.)*"|-?[0-9]+(?:\.[0-9]+)?|true|false)(?=\s*[,}])', text)
        if not match:
            raise MaterialError(f"Missing verbatim {key} in {role} {label}")
        spans.append(dict(role=role, label=label, task_id=sources[role]["task_id"],
                          message_content_sha256=digest(text.encode()), verbatim=match[0]))
        return json.loads(match[1])

    values = {}
    policies = {}
    for role in ("origin", "repair", "protection"):
        row = sources[role]
        if role != "protection" and row["status"] != "PASS":
            raise MaterialError(f"Expected a successful {role} submission")
        messages = trace(row)
        instances = [m["content"] for m in messages if m["role"] == "tool" and
                     isinstance(m.get("content"), str) and '"case_id"' in m["content"] and
                     '"filing_status"' in m["content"] and m["content"].lstrip().startswith("{")]
        answers = [m["content"] for m in messages if m["role"] == "assistant" and
                   isinstance(m.get("content"), str) and '"adopted_standard_deduction"' in m["content"] and
                   m["content"].lstrip().startswith("{")]
        if not instances or json.loads(instances[-1]).get("case_id") != row["task_id"] or not answers:
            raise MaterialError(f"Missing observed case or submission for {role}")
        instance, final = instances[-1], answers[-1]
        if json.loads(final) != row["prediction"]:
            raise MaterialError(f"Final {role} submission differs from the scored prediction")
        if role == "protection":
            key = "se_agi_deduction"
            if not row["field_correct"].get(key) or row["prediction"][key] <= 0:
                raise MaterialError("Protection needs a correct positive SE AGI deduction")
            values["gross"] = field(role, "case", instance, "gross_receipts")
            values["expenses"] = field(role, "case", instance, "total_expenses")
            values["protected"] = field(role, "preserved", final, key)
            continue
        status = field(role, "case", instance, "filing_status")
        values[role + "_status"] = str(status).replace("_", " ")
        values[role + "_itemizes"] = field(role, "case", instance, "itemized")
        # Adjacent fields in the observed case can form a single verbatim span.
        # This leaves room for a witnessed rule excerpt as well as both submissions.
        filing, itemized = spans[-2:]
        joined = re.search(re.escape(filing["verbatim"]) + r"\s*,\s*" + re.escape(itemized["verbatim"]), instance)
        if joined:
            spans[-2:] = [dict(filing, verbatim=joined[0])]
        if role == "origin" or joined:
            for message in messages:
                content = message.get("content")
                if message["role"] != "tool" or not isinstance(content, str):
                    continue
                match = re.search(r"(?m)^\* Single or Married filing separately, (\$[\d,]+)$|"
                                  r"^\* Single, (\$[\d,]+)\n\* Married filing separately, (\$[\d,]+)$", content)
                if match:
                    policies[role] = (match[1], match[1]) if match[1] else (match[2], match[3])
                    spans.append(dict(role=role, label="manual", task_id=row["task_id"],
                                      message_content_sha256=digest(content.encode()), verbatim=match[0]))
                    break
        if role == "repair":
            if len(answers) < 2:
                raise MaterialError("Repair requires the failed prefix submission and the correction")
            values["before"] = field(role, "before review", answers[-2], "adopted_standard_deduction")
        values[role] = field(role, "final", final, "adopted_standard_deduction")

    if values["before"] == values["repair"]:
        raise MaterialError("The repair did not change the adopted standard deduction")
    blocks = []
    for role in ("origin", "repair", "protection"):
        snippets = []
        for span in (s for s in spans if s["role"] == role):
            label = span["label"] + ": " if (span["label"] == "manual" or
                    role == "repair" and span["label"] != "case") else ""
            snippets.append(label + span["verbatim"])
        blocks.append(role + " | " + "\n".join(snippets))
    raw = "\n".join(blocks)
    target = tokens(raw)

    def conditions(role):
        itemizes = values[role + "_itemizes"]
        status = values[role + "_status"]
        return (f"a {status} filer who " + ("itemized" if itemizes else "did not itemize"),
                f"a taxpayer with {status} filing status who " +
                ("claimed itemized deductions" if itemizes else "did not claim itemized deductions"))

    def dollars(key):
        return f'${values[key]:,.2f}'

    old, before, after = map(dollars, ("origin", "before", "repair"))
    gross, expenses, protected = map(dollars, ("gross", "expenses", "protected"))
    flat = [
        [f"{lead} {c}, {use} {old}." for lead in ("Initially, for", "In the earlier return for")
         for c in conditions("origin") for use in ("the standard deduction was", "the adopted standard deduction was")],
        [f"{lead} {c}, {change} from {before} to {after}." for lead in ("On review for", "On review of a later return for")
         for c in conditions("repair") for change in ("the standard deduction changed", "the adopted standard deduction was corrected")],
        [f"{lead} gross receipts of {gross} and total expenses of {expenses}, {keep} {protected}."
         for lead in ("For the return with", "In a separate return with")
         for keep in ("the SE AGI deduction remained", "the deduction from adjusted gross income for self-employment tax remained")],
    ]
    scoped = [
        [f"{label} — {c}: {use} {old}." for label in ("Original return", "Earlier application of the standard deduction")
         for c in conditions("origin") for use in ("adopted standard deduction", "the standard deduction used in this return was")],
        [f"{label} — {c}: {use} {before} {change} {after}." for label in ("Reviewed return", "Correction to the later return")
         for c in conditions("repair") for use in ("standard deduction initially", "the standard deduction was initially")
         for change in ("and after review", "and the standard deduction after correction was")],
        [f"{label} — gross receipts {gross}, total expenses {expenses}: {keep} {protected}."
         for label in ("Preserved calculation", "Unchanged calculation in a separate return")
         for keep in ("SE AGI deduction", "the deduction from adjusted gross income for self-employment tax remained")],
    ]
    for i, role in enumerate(("origin", "repair")):
        if role in policies:
            single, separate = policies[role]
            prose = f" The manual listed {single} for single filers and {separate} for married taxpayers filing separately."
            clause = f" Manual amounts: {single} if single and {separate} if married filing separately."
            flat[i] = [sentence + prose for sentence in flat[i]]
            scoped[i] = [entry + clause for entry in scoped[i]]
    forms = {"raw_trace_excerpt": raw}
    for name, parts, separator in (("flat_prose_summary", flat, " "), ("condition_scoped_card", scoped, "\n")):
        candidates = (separator.join(parts) for parts in product(*parts))
        forms[name] = min(candidates, key=lambda text: abs(tokens(text) - target))
    counts = {k:tokens(v) for k,v in forms.items()}
    if max(counts.values()) - min(counts.values()) > 3:
        raise MaterialError(f"Source representations miss the three-token target: {counts}")
    audit = response_json(ask(directory/"audit-source-fields-v2",
        "Audit the three representations for exactly equivalent conditions, numerical facts and scope, "
        "including the earlier use, corrected deduction and preserved intermediate calculation. "
        "Check that the summary uses connected sentences and the card groups facts by conditions. "
        "Return JSON with equivalent, repair_and_protection, flat_prose_format and condition_scoped_format "
        "booleans and a discrepancies array.", forms, seed))
    if not all(audit.get(key) is True for key in ("equivalent","repair_and_protection",
            "flat_prose_format","condition_scoped_format")) or audit.get("discrepancies") != []:
        raise MaterialError(f"RQ4 source-only factual or format audit failed: {audit}")
    return {"forms":forms, "token_counts":counts, "spans":spans, "audit":audit}
