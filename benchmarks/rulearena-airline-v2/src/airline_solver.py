"""RuleArena tariffs with an exact party-level extension for jointly checked bookings."""
import csv
from functools import lru_cache
from itertools import permutations
from pathlib import Path

from airline_manual import UPSTREAM

STALE_CF = "CF_stale_dom70"
BROAD_CF = "CF_overbroad_intl55"
FIXED_CF = "CF_naive_fixed_order"
SUM_CF = "CF_additive_sum"
COUNTERFACTUALS = (STALE_CF, BROAD_CF, FIXED_CF, SUM_CF)
LOW_OVERSIZE = {"Panama", "South America", "Peru", "Colombia", "Ecuador", "Europe", "Israel", "Qatar"}
ASIA_HIGH = {"India", "China", "Japan", "South Korea", "Hong Kong"}
NO_100 = {"Europe", "Israel", "Qatar", "Australia", "New Zealand"}
PREMIUM = {"First", "Business"}

@lru_cache(maxsize=8)
def fees(slot, direction):
    path = UPSTREAM / "fee_tables" / f"bag_{slot}" / f"{direction}.csv"
    with path.open(encoding="utf-8-sig", newline="") as f:
        return {row[""]: {k: int(v) for k, v in row.items() if k and v} for row in csv.DictReader(f)}

def bag_quote(case, bag, traveler, slot, snapshot, cf=None):
    region = case["route"]["tariff_region"]
    direction = case["route"]["direction"]
    cabin = traveler["cabin"]
    base = fees(min(slot, 4), direction)[region][cabin]
    free = base == 0
    limit = 50
    if free and (cabin in PREMIUM or region in {"Australia", "New Zealand"}):
        limit = 70
        if snapshot == "R1" and cabin in PREMIUM and (
                region == "U.S." and cf != STALE_CF or cf == BROAD_CF):
            limit = 55
    w = bag["weight_lb"]
    size = sum(bag["outside_dimensions_in"])
    if size > 115 or w > 100 or (w > 70 and region in NO_100):
        raise ValueError("Baggage outside accepted dimensions or weight.")
    if w <= limit:
        weight_fee = 0
    elif w <= 53:
        weight_fee = 30
    elif w <= 70:
        weight_fee = 200 if region == "Cuba" else 100
    else:
        weight_fee = 450 if region in ASIA_HIGH else 200
    if size <= 62:
        size_fee = 0
    elif size <= 65:
        size_fee = 30
    else:
        size_fee = 150 if region in LOW_OVERSIZE else 200
    extra = weight_fee + size_fee if cf == SUM_CF else max(weight_fee, size_fee)
    return {"bag_id": bag["bag_id"], "passenger_id": traveler["passenger_id"], "slot": slot,
            "bag_role": "free" if free else "paid", "adopted_limit_lb": limit,
            "base_fee": base, "overweight_fee": weight_fee, "oversize_fee": size_fee,
            "bag_subtotal": base + extra}

def distribute(total, parts):
    if parts == 1:
        yield (total,)
    else:
        for first in range(total + 1):
            for tail in distribute(total - first, parts - 1):
                yield (first,) + tail

def solve(task, snapshot, cf=None, fixed=None):
    if snapshot not in {"R0", "R1"} or cf not in (None,) + COUNTERFACTUALS:
        raise ValueError("Unknown tariff or counterfactual.")
    case = task["instance"]
    bags = case["checked_bags"]
    people = case["passengers"]
    ids = [p["passenger_id"] for p in people]
    quotes = {(i, j, s): bag_quote(case, b, p, s, snapshot, cf)
              for i, b in enumerate(bags) for j, p in enumerate(people)
              for s in range(1, len(bags) + 1) if ids[j] in b["eligible_passenger_ids"]
              and (fixed is None or b["bag_id"] != fixed[0] or (ids[j], s) == fixed[1:])}
    if cf == FIXED_CF:
        counts = [0] * len(people)
        rows = []
        for i, bag in enumerate(bags):
            j = ids.index(bag["presenting_passenger_id"])
            counts[j] += 1
            rows.append(quotes[i, j, counts[j]])
    else:
        cheapest = float("inf")
        rows = None
        for counts in distribute(len(bags), len(people)):
            slots = [(j, s) for j, n in enumerate(counts) for s in range(1, n + 1)]
            for slot_order in permutations(slots):
                proposal = [quotes.get((i, j, s)) for i, (j, s) in enumerate(slot_order)]
                if None in proposal:
                    continue
                total = sum(row["bag_subtotal"] for row in proposal)
                if total < cheapest:
                    rows, cheapest = proposal, total
        if rows is None:
            raise ValueError("No legal allocation.")
    tickets = sum(p["ticket_price"] for p in people)
    return {"bags": rows, "total_cost": tickets + sum(r["bag_subtotal"] for r in rows)}
