"""Freeze independent attribute draws and certify every diagnostic on whole-party cost."""
import hashlib
import json
from pathlib import Path
import random
from collections import Counter

from airline_manual import manual, UPSTREAM
from airline_solver import BROAD_CF, COUNTERFACTUALS, FIXED_CF, STALE_CF, SUM_CF, solve
from domain import CATEGORY_FACTS

ROOT = Path(__file__).resolve().parent.parent
INTL = ("Canada", "Mexico", "Europe", "Qatar", "Israel", "South America", "Peru", "Japan", "China")
SEED = "RuleArena-Airline-v2 independent draws 2026-12-07 v1"

def sha(data):
    return hashlib.sha256(data).hexdigest()

def encoded(obj):
    return (json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode()

def make_case(split, kind, index, region=None):
    key = f"{SEED}|{split}|{kind}|{index}"
    rng = random.Random(key)
    booking = "AA-" + sha(key.encode())[:12].upper()
    if region is None:
        region = "U.S." if kind in ("C1", "B") else INTL[index % len(INTL)]
    cabin = "Business" if kind == "C3" else ("First", "Business")[index % 2]
    travelers = [{"passenger_id": "P1", "cabin": cabin, "ticket_price": rng.randint(370, 1649)},
                 {"passenger_id": "P2", "cabin": "Main Cabin", "ticket_price": rng.randint(161, 799)}]
    bags = []
    def add(owner, shared, weight, linear_size):
        x, y = rng.randint(21, 30), rng.randint(15, 21)
        bags.append({"presenting_passenger_id": owner,
                     "eligible_passenger_ids": ["P1", "P2"] if shared else [owner],
                     "weight_lb": weight, "outside_dimensions_in": [x, y, linear_size-x-y]})
    def weight(lo, hi):
        return rng.randint(lo*10, hi*10)/10
    if kind == "C3":
        # Two heavy compact pieces can displace the presenting traveler's bulky piece.
        # At least one dual-surcharge piece remains after the joint minimization.
        add("P1", True, weight(55,70), rng.randint(66,79))
        add("P1", True, weight(34,49), rng.randint(50,62))
        add("P2", True, weight(56,70), rng.randint(51,62))
        add("P2", True, weight(54,69), rng.randint(52,62))
        if index % 3 == 2:
            add("P2", True, weight(51,53), rng.randint(63,65))
    else:
        # A target piece, and a complementary Main line with fees under both schedules.
        add("P1", False, weight(56,70), rng.choice([rng.randint(48,62), rng.randint(63,65)]))
        add("P2", False, weight(51,53) if index % 3 else weight(54,66),
            rng.choice([rng.randint(52,62),rng.randint(63,65),rng.randint(66,82)]))
        for j in range(index % 3):
            owner = "P1" if rng.random()<0.65 else "P2"
            add(owner, rng.random()<0.8, weight(35,68), rng.randint(49,73))
        # Source cases exercise excess slots and all three bands without coaching the actor.
        if split == "A" and index in (0,1,2):
            add("P1", False, weight(41,50), rng.randint(48,62))
            add("P1", False, weight(50,53), rng.randint(63,65))
    rng.shuffle(bags)
    for i,b in enumerate(bags,1):
        b["bag_id"] = f"B{i}"
    direction = rng.randrange(2)
    case = {"booking_id": booking, "route": {"origin": region if direction else "U.S.",
            "destination": "U.S." if direction else region,
            "tariff_region": region, "direction": direction},
            "operating_carrier": "American Airlines", "status_benefits": "none",
            "passengers": travelers, "checked_bags": bags}
    cats = ["premium_weight","ordinary_weight","cabin_allowance","main_fare",
            "weight_band","dimensions","allocation_and_surcharges"]
    if len(bags)>=3:
        cats.append("third_position")
    return {"id": booking, "split": split, "stratum": kind if split in ("C","D") else split,
            "categories": cats, "instance": case}

def certify(task, scope):
    snapshots = {}
    for snap in ["R0", "R1"]:
        snapshots[snap] = {cf or "gold": solve(task,snap,cf)["total_cost"]
                           for cf in (None,)+COUNTERFACTUALS}
    r0, r1 = snapshots["R0"], snapshots["R1"]
    if scope in ("B","C1"):
        assert r1["gold"] != r1[STALE_CF] == r0["gold"]
    if scope == "C2":
        assert r0["gold"] == r1["gold"] != r1[BROAD_CF]
    if scope == "C3":
        assert r0["gold"] == r1["gold"] != r1[FIXED_CF] and r1["gold"] != r1[SUM_CF]
    task["oracle_totals"] = snapshots
    return task

# A case's bags are (presenting traveler, allowed companions, lb, outside-dimension sum).
# Prices and individual dimensions are independent fixed draws from a source-only stream.
# Single-cabin cases isolate fee schedules, while companion cases exercise protected
# roles and conflicts for the same slots. Each uses the public manifest schema.
SOURCE_DESIGNS = (
    ("U.S.", ("First",), ((1,"1",59.4,60),(1,"1",65.2,63),(1,"1",45.0,61))),
    ("Canada", ("Main Cabin",), ((1,"1",51.4,61),(1,"1",48.2,64))),
    ("Mexico", ("First",), ((1,"1",62.3,61),(1,"1",57.8,60),(1,"1",68.9,63))),
    ("Qatar", ("Main Cabin",), ((1,"1",59.1,67),(1,"1",46.2,61))),
    ("Israel", ("Business","Main Cabin"), ((1,"1",63.3,58),(2,"2",55.4,63))),
    ("China", ("Business","Main Cabin"), ((1,"12",58.5,68),(1,"12",45.4,51),(2,"12",65.8,54))),
    ("Peru", ("Main Cabin",), ((1,"1",52.9,65),(1,"1",54.3,68))),
    ("Europe", ("Business","Main Cabin"), ((1,"1",62.4,61),(2,"2",50.1,65))),
    ("U.S.", ("First","Main Cabin"), ((1,"1",60.4,59),(2,"2",51.7,66),(2,"2",48.5,60))),
    ("Japan", ("Business","Main Cabin"), ((1,"12",61.2,74),(1,"12",43.2,54),(2,"12",58.2,59),(2,"12",67.3,53))),
)

# Four targeted source bookings deliberately use simple dimension sums and ticket prices.
# The final one has only two legal passenger assignments; the cheaper one transfers B1.
ROUND3_SOURCES = (
    ("Europe", ("Business",), ((1,"1",55,55),)),
    ("Canada", ("Main Cabin",), ((1,"1",45,60),(1,"1",48,58))),
    ("U.S.", ("First",), ((1,"1",60,60),(1,"1",50,60),(1,"1",40,60))),
    ("U.S.", ("Business","Main Cabin"), ((2,"12",60,60),(2,"2",52,66))),
)

# Two third-position cases have the same allowance class under every legal bag
# ordering for the third slot. The last case has just one transferable bag and
# one dual-surcharge piece restricted to its presenting traveler.
ROUND4_SOURCES = (
    ("Europe", ("First",), ((1,"1",58,60),(1,"1",60,58),(1,"1",62,56))),
    ("U.S.", ("Business",), ((1,"1",42,58),(1,"1",44,60),(1,"1",46,56))),
    ("U.S.", ("Main Cabin",), ((1,"1",40,58),(1,"1",42,60))),
    ("Europe", ("Business","Main Cabin"), ((2,"12",60,60),(2,"2",60,65))),
)

# Each pair has one transferable piece and one restricted dual-surcharge piece.
ROUND6_SOURCES = (
    ("Europe", ("Main Cabin","Main Cabin"), ((1,"1",52,70),(1,"12",40,55))),
    ("Japan", ("Main Cabin","First"), ((1,"12",60,56),(1,"1",52,72))),
    ("U.S.", ("First","Main Cabin"), ((2,"12",52,57),(2,"2",58,64))),
)

# Only the compact bag can move. The restricted Main Cabin piece incurs both
# $200 surcharges even after the optimal transfer.
ROUND7_SOURCES = (
    ("U.S.", ("First", "Main Cabin"), ((2, "12", 45, 55), (2, "2", 80, 80))),
    ("Canada", ("Main Cabin", "Business"), ((1, "1", 85, 75), (1, "12", 60, 58))),
    ("Mexico", ("Main Cabin", "Main Cabin"), ((2, "12", 40, 60), (2, "2", 90, 70))),
)

def source_opportunities(task):
    case = task["instance"]
    rows = solve(task,"R0")["bags"]
    cabins = {p["passenger_id"]:p["cabin"] for p in case["passengers"]}
    weights = {b["bag_id"]:b["weight_lb"] for b in case["checked_bags"]}
    premium = [r for r in rows if cabins[r["passenger_id"]] in ("Business","First")]
    main = [r for r in rows if cabins[r["passenger_id"]]=="Main Cabin"]
    prices = task["oracle_totals"]["R0"]
    occurs = {
        "premium_weight": any(r["bag_role"]=="free" and weights[r["bag_id"]]>50 for r in premium),
        "ordinary_weight": any(r["adopted_limit_lb"]==50 and r["overweight_fee"]>0 for r in rows),
        "cabin_allowance": any(r["slot"]==2 and r["bag_role"]=="free" for r in premium),
        "main_fare": any(r["slot"]==2 for r in main),
        "third_position": any(r["slot"]==3 for r in rows),
        "weight_band": any(r["overweight_fee"]>0 for r in rows),
        "dimensions": any(r["oversize_fee"]>0 for r in rows),
        "allocation_and_surcharges": prices["gold"] != prices[FIXED_CF] and prices["gold"] != prices[SUM_CF],
    }
    return [k for k, v in occurs.items() if v]

def added_source(index, design):
    region, cabins, specs = design
    key = f"{SEED}|expanded-source|{index}"
    rng = random.Random(key)
    booking = "AA-"+sha(key.encode())[:12].upper()
    people = [{"passenger_id": f"P{i}", "cabin": cabin, "ticket_price": rng.randint(197,1179)}
              for i,cabin in enumerate(cabins,1)]
    bags = []
    for i, (owner, eligible, weight, size) in enumerate(specs,1):
        x,y = rng.randint(21,28),rng.randint(15,20)
        bags.append({"bag_id":f"B{i}", "weight_lb":weight, "outside_dimensions_in":[x,y,size-x-y],
                     "presenting_passenger_id":f"P{owner}", "eligible_passenger_ids":[f"P{n}" for n in eligible]})
    if index >= 17:
        for i,p in enumerate(people):
            p["ticket_price"] = 400-150*i
        for bag,(_,_,_,size) in zip(bags,specs):
            bag["outside_dimensions_in"] = [30,20,size-50]
    direction = index % 2
    case = {"booking_id":booking,"route":{"origin":region if direction else "U.S.",
            "destination":"U.S." if direction else region,"tariff_region":region,"direction":direction},
            "operating_carrier":"American Airlines","status_benefits":"none","passengers":people,"checked_bags":bags}
    task=certify({"id":booking,"split":"A","stratum":"A","instance":case}, "A")
    task["categories"] = source_opportunities(task)
    return task

def build():
    by_split = []
    for i, region in enumerate(("U.S.","Canada","Mexico","Europe","South America","Japan")):
        kind = "C3" if i >= 3 else "C1" if region == "U.S." else "C2"
        by_split.append(certify(make_case("A",kind,i,region), kind))
    by_split.extend(added_source(i, d) for i, d in enumerate(SOURCE_DESIGNS,7))
    by_split.extend(added_source(i,d) for i,d in enumerate(ROUND3_SOURCES,17))
    by_split.extend(added_source(i,d) for i,d in enumerate(ROUND4_SOURCES,21))
    by_split.extend(added_source(i,d) for i,d in enumerate(ROUND6_SOURCES,25))
    by_split.extend(added_source(i, d) for i, d in enumerate(ROUND7_SOURCES, 28))
    for split,kind,n in [("B","B",48),("C","C1",48),("C","C2",36),("C","C3",36)]:
        by_split += [certify(make_case(split,kind,i),kind) for i in range(n)]
    return by_split

def dev_tasks():
    return [certify(make_case("D",kind,i+37),kind)
            for kind in ("C1","C2","C3") for i in range(6)]

def write_new_or_same(path, data):
    if path.exists() and path.read_bytes() != data:
        raise RuntimeError(f"Frozen artifact already exists with different bytes: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_bytes(data)

def main(paths=None):
    tasks = build()
    paths = Path(paths) if paths else ROOT/"frozen"
    ids = [t["id"] for t in tasks]
    assert len(set(ids)) == len(tasks) == 198
    hashes = {t["id"]: sha(encoded(t)) for t in tasks}
    # Draw both lists before observing actor outputs. Include the smoke cases in the 36.
    strata = {k:[t["id"] for t in tasks if t["stratum"]==k] for k in ("C1","C2","C3")}
    for k, ids in strata.items():
        random.Random(SEED+"|cohort|"+k).shuffle(ids)
    smoke = sum((strata[k][:n] for k,n in zip(strata,(6,5,4))),[])
    subset = sum((strata[k][:n] for k,n in zip(strata,(48,36,36))),[])
    data = encoded(tasks)
    diagnostic_holdout = [t for t in tasks if t["split"] != "A"]
    manuals = {s:manual(s) for s in ("R0","R1")}
    write_new_or_same(paths/"tasks.json", data)
    write_new_or_same(paths/"manuals.json", encoded(manuals))
    manifest = {"panel":"RuleArena-Airline-v2", "n_tasks":len(tasks),
                "split_counts":dict(Counter(t["split"] for t in tasks)),
                "stratum_counts":dict(Counter(t["stratum"] for t in tasks)),
                "tasks_sha256":sha(data),"task_sha256":hashes,"manuals_sha256":sha(encoded(manuals)),
                "smoke_ids":smoke, "subset36_ids":subset,"seed":SEED,
                "source_opportunities":{t["id"]:source_opportunities(t) for t in tasks if t["split"]=="A"},
                "source_extension":"Round 7 adds three two-traveler, two-piece bookings. The unique minimum transfers the compact bag. The restricted Main Cabin piece incurs $200 in each surcharge field and contributes $200 plus its base fee.",
                "original_six_canonical_sha256":sha(encoded(tasks[:6])),
                "prior_round_92_sha256":sha(encoded(tasks[:16]+diagnostic_holdout)),
                "prior_round_96_sha256":sha(encoded(tasks[:20]+diagnostic_holdout)),
                "prior_round_100_sha256":sha(encoded(tasks[:24]+diagnostic_holdout)),
                "prior_round_103_sha256":sha(encoded(tasks[:27]+diagnostic_holdout)),
                "diagnostic_holdout_canonical_sha256":sha(encoded(diagnostic_holdout)),
                "upstream":json.loads((UPSTREAM/"provenance.json").read_text()),
                "verified_counterfactuals":COUNTERFACTUALS,
                "instance_design":"Independent generated bookings; no shared travelers or bags across bookings. Ten sampled tariff regions. The official single-traveler solver permits within-traveler bag reordering. Party allocation is a controlled companion extension with per-bag eligibility and contiguous slots. Each ticket price enters total cost once.",
                "source_coverage_categories":sorted(set(c for t in tasks if t["split"]=="A" for c in t["categories"]))}
    write_new_or_same(paths/"manifest.json", encoded(manifest))

if __name__ == "__main__":
    main()
