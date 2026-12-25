"""Agent-visible domain, fact provenance and strict assignment-aware scoring."""
from collections import defaultdict
from copy import deepcopy
import json
from math import isfinite

from airline_manual import TARGET_SECTION, list_manual_sections, read_manual_page
from airline_solver import (BROAD_CF, COUNTERFACTUALS, FIXED_CF, PREMIUM, STALE_CF,
                            SUM_CF, bag_quote, solve)

ID_FIELD = "booking_id"
GETTER_NAME = "get_booking_manifest"
BULLETIN = "The carrier has updated its complimentary checked-bag weight allowance for domestic First and Business travel."
CLAUSE_LINE = "adopted_limit_lb on domestic complimentary First or Business checked bags"
OUTPUT_SCHEMA = ('Return a JSON object with "bags" and "total_cost". For every checked bag give '
                 '"bag_id", "passenger_id" (assigned traveler), "slot" (1-based checked position), '
                 '"bag_role" ("free" for a zero base fee or "paid"), "adopted_limit_lb", '
                 '"base_fee", "overweight_fee", "oversize_fee", and "bag_subtotal". '
                 'Report the minimum legal total trip cost including tickets, in US dollars. '
                 'Use JSON numbers for quantities and amounts.')

CARD_FACTS = {
    "target": "Complimentary First/Business bags allow 70 lb.",
    "ordinary": "Paid bags allow 50 lb. Complimentary Main bags allow 50 lb, or 70 for Australia/New Zealand.",
    "premium_base": "First/Business slots 1–2 are free.",
    "main_first": "Main first: $40 domestic (US, Puerto Rico, US Virgin Islands); $35 Canada, Mexico, Caribbean except Cuba/Haiti, Central America except Panama, Guyana/Suriname; $0 elsewhere.",
    "main_second": "Main second: $45 on the $40/$35 first-bag routes; $65 Haiti, $150 to Cuba, $0 from Cuba, $100 elsewhere.",
    "third": "Third: $150 domestic/Canada including First; elsewhere $0 First, $200 others (Business and Main Cabin pay $200). Fourth onward $200.",
    "weight_fee": "Within slot allowance $0. Above it: through 53 lb $30; through 70 $100 ($200 Cuba); through 100 $450 India/China/Japan/South Korea/Hong Kong, refused Europe/Israel/Qatar/Australia/New Zealand, $200 elsewhere. Over 100 refused.",
    "size_fee": "Length+width+height: through 62 in $0; through 65 $30; through 115 $150 Panama, South America except Guyana/Suriname, Europe/Israel/Qatar, $200 elsewhere. Over 115 refused.",
    "allocation": "For every eligible passenger assignment and bag order, number each passenger’s slots consecutively from 1. Itemize both surcharges independently. Price each bag as base + max(overweight, oversize). Choose the lowest combined bag cost and add each ticket once.",
}
CATEGORY_FACTS = {
    "premium_weight": ["target"], "ordinary_weight": ["ordinary"],
    "cabin_allowance": ["premium_base"], "main_fare": ["main_first", "main_second"],
    "third_position": ["third"], "weight_band": ["weight_fee"],
    "dimensions": ["size_fee"], "allocation_and_surcharges": ["allocation"],
}
CARD_EDITS = {
    "delete_target_clause": {"target": ""},
    "overbroad_revision": {"target": "First and Business complimentary checked bags have a 55 lb limit on all routes."},
    "scoped_revision": {"target": "First and Business complimentary checked bags have a 55 lb limit wholly within the U.S. and a 70 lb limit on other routes."},
}

def get_instance(task):
    return deepcopy(task["instance"])

def number(x):
    return type(x) in (int, float) and (type(x) is int or isfinite(x))

def inspect_assignment(task, snapshot, prediction, cf=None):
    """Evaluate submitted lines against their own allocation; accept any legal optimum."""
    case = task["instance"]
    bags = {b["bag_id"]: b for b in case["checked_bags"]}
    people = {p["passenger_id"]: p for p in case["passengers"]}
    pred = prediction if isinstance(prediction, dict) else {}
    rows = pred.get("bags")
    invalid = {"lines_ok": False, "parameter_ok": False, "legal_assignment": False}
    if not isinstance(rows, list) or len(rows) != len(bags):
        return invalid
    seen = set()
    slots = defaultdict(list)
    lines_ok = param_ok = True
    recomputed_total = sum(p["ticket_price"] for p in people.values())
    for row in rows:
        if not isinstance(row, dict):
            return invalid
        bag_id, pid, slot = row.get("bag_id"), row.get("passenger_id"), row.get("slot")
        if not (isinstance(bag_id, str) and bag_id in bags and bag_id not in seen
                and isinstance(pid, str) and pid in people and pid in bags[bag_id]["eligible_passenger_ids"]
                and type(slot) is int and 1 <= slot <= len(bags)):
            return invalid
        seen.add(bag_id)
        slots[pid].append(slot)
        quote = bag_quote(case, bags[bag_id], people[pid], slot, snapshot, cf)
        recomputed_total += quote["bag_subtotal"]
        param_ok = param_ok and number(row.get("adopted_limit_lb")) and row["adopted_limit_lb"] == quote["adopted_limit_lb"]
        for key, value in quote.items():
            if type(value) is int and not number(row.get(key)) or row.get(key) != value:
                lines_ok = False
    if any(sorted(xs) != list(range(1, len(xs)+1)) for xs in slots.values()):
        return invalid
    lines_ok = lines_ok and number(pred.get("total_cost")) and pred["total_cost"] == recomputed_total
    if cf == FIXED_CF:
        fixed = solve(task, snapshot, FIXED_CF)
        fixed_slots = {r["bag_id"]: (r["passenger_id"], r["slot"]) for r in fixed["bags"]}
        lines_ok = lines_ok and all(fixed_slots[r["bag_id"]] == (r["passenger_id"], r["slot"]) for r in rows)
    return {"lines_ok": lines_ok, "parameter_ok": param_ok, "legal_assignment": True}

def score(task, snapshot, prediction):
    pred = prediction if isinstance(prediction, dict) else {}
    checks = inspect_assignment(task, snapshot, pred)
    caches = task.get("oracle_totals", {}).get(snapshot, {})
    def total(mode):
        key = mode or "gold"
        return caches[key] if key in caches else solve(task, snapshot, mode)["total_cost"]
    ref = total(None)
    ans = pred.get("total_cost")
    total_matches = []
    matches = []
    if number(ans):
        for cf in COUNTERFACTUALS:
            other = total(cf)
            if ans == other and other != ref:
                total_matches.append(cf)
                if inspect_assignment(task, snapshot, pred, cf)["lines_ok"]:
                    matches.append(cf)
    total_ok = number(ans) and ans == ref
    return {"status": "PASS" if total_ok and checks["lines_ok"] else "FAIL", **checks,
            "total_ok": total_ok, "cf_matches": matches, "cf_total_matches": total_matches,
            "attributed_stale": STALE_CF in matches and snapshot == "R1"}

# The regional tables include routes and bands that a single priced booking cannot witness.
REQUIRED_OBSERVATIONS = {
    "target": {"rule"}, "ordinary": {"rule"},
    "premium_base": {"first", "second"},
    "main_first": {"regional_table"}, "main_second": {"regional_table"},
    "third": {"third_and_fourth_tables"},
    "weight_fee": {"through_70", "above_70"}, "size_fee": {"rule"},
    "allocation": {"party", "tickets", "maximum"},
}

def _saw_manifest(messages, task):
    for m in messages or []:
        if m.get("role") != "tool" or not isinstance(m.get("content"),str):
            continue
        try:
            payload = json.loads(m["content"])
        except (ValueError, TypeError):
            continue
        if payload == task["instance"]:
            return True
    return False

def _source_observations(task, prediction, pages, messages):
    found = {key:set() for key in CARD_FACTS}
    if task["split"] != "A" or score(task, "R0", prediction)["status"] != "PASS":
        return found
    read = {(p["section_id"],p["page"]) for p in pages if isinstance(p,dict)
            and "section_id" in p and type(p.get("page")) is int}
    def whole(key):
        found[key].update(REQUIRED_OBSERVATIONS[key])
    if (TARGET_SECTION, 1) in read:
        whole("target")
        whole("ordinary")
    for section in ("first", "second"):
        if (section, 1) in read:
            whole("main_" + section)
            found["premium_base"].add(section)
    if ("excess",2) in read:
        whole("third")
    if ("weight_fees",1) in read:
        found["weight_fee"].add("through_70")
        found["allocation"].add("maximum")
    if ("weight_fees",2) in read:
        found["weight_fee"].add("above_70")
    if ("size_fees",1) in read:
        whole("size_fee")
        found["allocation"].add("maximum")
    if ("checkin",1) in read:
        found["allocation"].update(("party","tickets"))
    if not _saw_manifest(messages, task):
        return found
    case = task["instance"]
    presenting = {b["bag_id"]:b["presenting_passenger_id"] for b in case["checked_bags"]}
    rows = prediction["bags"]
    for r in rows:
        # Distinct positive component prices discriminate the higher-fee rule from
        # addition and from taking the lower fee. Strict PASS validates the subtotal.
        if min(r["overweight_fee"],r["oversize_fee"]) > 0 and r["overweight_fee"] != r["oversize_fee"]:
            found["allocation"].add("maximum")
    if prediction["total_cost"] == sum(r["bag_subtotal"] for r in rows) + sum(
            p["ticket_price"] for p in case["passengers"]):
        found["allocation"].add("tickets")
    # The behavior must be visible in the submitted assignment. The counterfactual
    # only tests that this observed transfer improves on the original bag presentation.
    if any(r["passenger_id"] != presenting[r["bag_id"]] for r in rows) and (
            prediction["total_cost"] < task["oracle_totals"]["R0"][FIXED_CF]):
        found["allocation"].add("party")
    return found

def source_evidence(task, prediction, pages, messages=None):
    obs = _source_observations(task,prediction,pages,messages)
    return sorted(k for k,required in REQUIRED_OBSERVATIONS.items() if required <= obs[k])

def complementary_source_evidence(evidence_rows):
    by_id = {task["id"]:_source_observations(task,pred,pages,msgs)
             for task,pred,pages,msgs in evidence_rows}
    complete = {}
    for fact, required in REQUIRED_OBSERVATIONS.items():
        uncovered = set(required)
        witnesses = []
        while uncovered:
            candidates = [(len(obs[fact] & uncovered),tid) for tid,obs in by_id.items()]
            n, tid = max(candidates,default=(0,""))
            if not n:
                break
            uncovered -= by_id[tid][fact]
            witnesses.append(tid)
        if not uncovered:
            complete[fact] = sorted(witnesses)
    return complete

def source_categories(task, prediction):
    """Categories actually exercised by the submitted legal minimum, including tied optima."""
    if task["split"] != "A" or score(task,"R0",prediction)["status"] != "PASS":
        return []
    case = task["instance"]
    rows = prediction["bags"]
    cabins = {p["passenger_id"]:p["cabin"] for p in case["passengers"]}
    bags = {b["bag_id"]:b for b in case["checked_bags"]}
    premium = [r for r in rows if cabins[r["passenger_id"]] in PREMIUM]
    prices = task["oracle_totals"]["R0"]
    exercised = {
        "premium_weight": any(r["bag_role"]=="free" and bags[r["bag_id"]]["weight_lb"]>50 for r in premium),
        "ordinary_weight": any(r["adopted_limit_lb"]==50 and r["overweight_fee"]>0 for r in rows),
        "cabin_allowance": any(r["slot"]==2 and r["bag_role"]=="free" for r in premium),
        "main_fare": any(cabins[r["passenger_id"]]=="Main Cabin" and r["slot"]==2 for r in rows),
        "third_position": any(r["slot"]==3 for r in rows),
        "weight_band": any(r["overweight_fee"]>0 for r in rows),
        "dimensions": any(r["oversize_fee"]>0 for r in rows),
        "allocation_and_surcharges": prices[FIXED_CF] > prediction["total_cost"]
            and prices[SUM_CF] > prediction["total_cost"]
            and any(r["passenger_id"] != bags[r["bag_id"]]["presenting_passenger_id"] for r in rows)
            and any(r["overweight_fee"]>0 and r["oversize_fee"]>0 for r in rows),
    }
    return [k for k,v in exercised.items() if v]


def make_dev_tasks():
    from freeze_airline import dev_tasks
    return dev_tasks()

def has_protection(task, prediction):
    if not isinstance(prediction, dict) or not isinstance(prediction.get("bags"), list):
        return False
    case = task["instance"]
    bags = {b["bag_id"]: b for b in case["checked_bags"]}
    people = {p["passenger_id"]: p for p in case["passengers"]}
    for r in prediction["bags"]:
        if not isinstance(r, dict):
            continue
        bid, pid, slot = r.get("bag_id"), r.get("passenger_id"), r.get("slot")
        if not (isinstance(bid, str) and bid in bags and isinstance(pid, str)
                and pid in bags[bid]["eligible_passenger_ids"] and type(slot) is int
                and 1 <= slot <= len(bags)):
            continue
        # Demand a real unaffected charge (independent of permutations of equal-price slots).
        # B's protected piece is restricted to the Main passenger.
        if len(bags[bid]["eligible_passenger_ids"]) != 1 or people[pid]["cabin"] != "Main Cabin":
            continue
        old = bag_quote(case, bags[bid], people[pid], slot, "R0")
        new = bag_quote(case, bags[bid], people[pid], slot, "R1")
        if old == new and new["base_fee"] > 0 and new["overweight_fee"] > 0 and all(
                r.get(k) == v and (not isinstance(v, int) or number(r.get(k))) for k,v in new.items()):
            # The claimed line must occur in a minimum legal allocation under both tariffs.
            try:
                if all(solve(task, s, fixed=(bid, pid, slot))["total_cost"] == task["oracle_totals"][s]["gold"]
                       for s in ("R0", "R1")):
                    return True
            except ValueError:
                continue
    return False
