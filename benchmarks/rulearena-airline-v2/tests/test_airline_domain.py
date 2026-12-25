import copy
import csv
from types import SimpleNamespace
from unittest.mock import patch
from collections import Counter
import hashlib
import importlib.util
import itertools
import json
import os
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
import domain
import cards
from airline_solver import BROAD_CF, COUNTERFACTUALS, FIXED_CF, STALE_CF, SUM_CF, bag_quote, fees, solve
from airline_manual import TARGET_SECTION, UPSTREAM, manual
from freeze_airline import build, dev_tasks, encoded, source_opportunities

class Vector(list):
    def __sub__(self, other):
        return Vector(x-y for x,y in zip(self,other))

    def __neg__(self):
        return Vector(-x for x in self)

    def sum(self):
        return sum(self)


def csv_columns(path, index_col):
    assert index_col == 0
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    return {column: {r[""]:int(r[column]) for r in rows if r[column]}
            for column in rows[0] if column}


# Upstream uses Pandas solely for CSV loading/column lookup, and NumPy for
# elementwise maximum, vector subtraction, sums and ordering. Keep the actual
# upstream functions and tariff bytes unchanged in both dependency modes.
REFERENCE_ADAPTERS = {
    "pandas": SimpleNamespace(DataFrame=dict, read_csv=csv_columns),
    "numpy": SimpleNamespace(maximum=lambda a,b: Vector(max(x,y) for x,y in zip(a,b)),
                             sum=sum, argsort=lambda x: sorted(range(len(x)),key=x.__getitem__),
                             arange=range),
}

class TestAirline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks = json.loads((ROOT/"frozen/tasks.json").read_text())
        cls.manifest = json.loads((ROOT/"frozen/manifest.json").read_text())

    def test_freeze_cases_cohorts_and_independence(self):
        self.assertEqual(self.tasks, build())
        self.assertEqual(len(self.tasks),198)
        entries = {t["id"]: t for t in self.tasks}
        self.assertEqual(len(entries),198)
        self.assertEqual(Counter(t["split"] for t in self.tasks),{"A":30,"B":48,"C":120})
        stable = [t for t in self.tasks if t["split"] in ("B","C")]
        self.assertEqual(hashlib.sha256(encoded(stable)).hexdigest(),
                         "4dd3297c0975abaaa173871e304ac07aa3c90c7b965af06dab7043eb947992a0")
        self.assertEqual(hashlib.sha256(encoded(self.tasks[:6])).hexdigest(),
                         "badfa96d154aba281d8a89f4c11e2131d2730112f30e14dce243a28b2c3e23b9")
        self.assertEqual(hashlib.sha256(encoded(self.manifest["smoke_ids"])).hexdigest(),
                         "214f7eaf64292f86ca17daacfda37d02f64c22b5dc52e3e976a13b02c00a6db0")
        self.assertEqual(hashlib.sha256(encoded(self.manifest["subset36_ids"])).hexdigest(),
                         "abcc1b0dd58f632b852701fb52781912432aec60360185cf3c60456dee0bb37e")
        self.assertEqual(hashlib.sha256(encoded(self.tasks[:16]+stable)).hexdigest(),
                         "ae0ff1b2f6387f53b04e4286c75dd5a8ccd5c8a3b1fc0847da2daf4bf67b412c")
        prior = hashlib.sha256(encoded(self.tasks[:20]+stable)).hexdigest()
        self.assertEqual(prior, "aa7f9d049d2244586d94c919a468b87ccb582b448c79902ca40f6ac52799cbdb")
        self.assertEqual(self.manifest["prior_round_96_sha256"],prior)
        prior100 = hashlib.sha256(encoded(self.tasks[:24]+stable)).hexdigest()
        self.assertEqual(prior100,"c083e8fd62877f06007220b0cb0d5af10c4a8afe990116f9b6cd8d653ec3ab5b")
        self.assertEqual(self.manifest["prior_round_100_sha256"],prior100)
        prior103 = hashlib.sha256(encoded(self.tasks[:27]+stable)).hexdigest()
        self.assertEqual(prior103, "3f3f96f49c31142c8488974175fe03bdf7058e37a1ff4950a172b7148acc63a6")
        self.assertEqual(self.manifest["prior_round_103_sha256"], prior103)
        new_sources = self.tasks[6:30]
        for t in new_sources:
            self.assertEqual(t["categories"],source_opportunities(t))
        self.assertEqual({f for t in new_sources for cat in t["categories"] for f in domain.CATEGORY_FACTS[cat]},
                         set(domain.CARD_FACTS))
        self.assertEqual(len({t["instance"]["route"]["tariff_region"] for t in self.tasks}),10)
        for field, counts in [("smoke_ids",(6,5,4)),("subset36_ids",(48,36,36))]:
            ids = self.manifest[field]
            self.assertEqual(len(set(ids)),len(ids))
            self.assertEqual(Counter(entries[i]["stratum"] for i in ids),
                             dict(zip(("C1","C2","C3"),counts)))
        self.assertEqual(self.manifest["tasks_sha256"],hashlib.sha256(encoded(self.tasks)).hexdigest())
        fingerprints = set()
        for t in self.tasks+dev_tasks():
            bags = t["instance"]["checked_bags"]
            signature = (t["instance"]["route"]["tariff_region"], tuple(sorted(
                        (b["weight_lb"],tuple(b["outside_dimensions_in"])) for b in bags)))
            self.assertNotIn(signature,fingerprints)
            fingerprints.add(signature)
            if t["id"] in entries:
                self.assertEqual(self.manifest["task_sha256"][t["id"]], hashlib.sha256(encoded(t)).hexdigest())
        self.assertTrue(set(entries).isdisjoint(t["id"] for t in dev_tasks()))
        src = {k for t in self.tasks if t["split"]=="A" for k in t["categories"]}
        hold = {k for t in self.tasks if t["split"]=="C" for k in t["categories"]}
        self.assertEqual(src,hold)
        self.assertEqual(set(domain.CARD_FACTS),{f for k in hold for f in domain.CATEGORY_FACTS[k]})

    def test_scoring_and_counterfactual_attribution(self):
        for t in self.tasks:
            for snap in ("R0","R1"):
                answer = solve(t,snap)
                self.assertEqual(domain.score(t,snap,answer)["status"],"PASS")
                self.assertEqual(answer["total_cost"],t["oracle_totals"][snap]["gold"])
            c = t["stratum"]
            for cf in ({"C1":[STALE_CF],"B":[STALE_CF],"C2":[BROAD_CF],"C3":[FIXED_CF,SUM_CF]}.get(c,())):
                result = domain.score(t,"R1",solve(t,"R1",cf))
                self.assertEqual(result["status"],"FAIL")
                self.assertIn(cf,result["cf_matches"])
                self.assertEqual(result["attributed_stale"],cf == STALE_CF)
            if c=="B":
                self.assertTrue(domain.has_protection(t,solve(t,"R1",STALE_CF)))

    def test_any_optimum_and_schema_integrity(self):
        task = self.tasks[0]
        gold = solve(task,"R0")
        alt = copy.deepcopy(gold)
        premium = sorted((r for r in alt["bags"] if r["passenger_id"]=="P1"),key=lambda r:r["slot"])
        self.assertGreaterEqual(len(premium),2)
        premium[0]["slot"], premium[1]["slot"] = 2,1
        self.assertEqual(domain.score(task,"R0",alt)["status"],"PASS")
        for key, bad in [("bag_role","paid"),("slot",False),("adopted_limit_lb",71),
                         ("bag_subtotal",-7),("bag_id",{}),("passenger_id",[])]:
            damaged = copy.deepcopy(alt)
            row = next(r for r in damaged["bags"] if r["bag_role"]=="free")
            row[key] = bad
            score = domain.score(task,"R0",damaged)
            self.assertEqual(score["status"],"FAIL",key)
            self.assertTrue(score["total_ok"])
        self.assertEqual(domain.score(task,"R0",{})["status"],"FAIL")
        nonoptimal = solve(task,"R0",FIXED_CF)
        self.assertNotEqual(nonoptimal["total_cost"],gold["total_cost"])
        nonoptimal["total_cost"] = gold["total_cost"]
        self.assertEqual(domain.score(task,"R0",nonoptimal)["status"],"FAIL")

    def test_manual_snapshots_provenance_and_access(self):
        prov = json.loads((UPSTREAM/"provenance.json").read_text())
        for path, digest in prov["sha256"].items():
            self.assertEqual(hashlib.sha256((UPSTREAM/path.removeprefix("airline/")).read_bytes()).hexdigest(), digest)
        self.assertEqual(json.loads(encoded({s:manual(s) for s in ("R0","R1")})),
                         json.loads((ROOT/"frozen/manuals.json").read_text()))
        list0 = domain.list_manual_sections("R0")
        self.assertEqual(list0,domain.list_manual_sections("R1"))
        self.assertEqual(sum(v["page_count"] for v in list0),10)
        changed = []
        for info in list0:
            for p in range(1,info["page_count"]+1):
                sid = info["section_id"]; a = domain.read_manual_page("R0",sid,p)["text"]
                b = domain.read_manual_page("R1",sid,p)["text"]
                self.assertTrue(335 <= len(a.split()) <= 600)
                if a != b: changed.append((sid,p))
        self.assertEqual(changed,[(TARGET_SECTION,1)])
        with self.assertRaises(ValueError):
            domain.read_manual_page("R0",TARGET_SECTION,0)
        for task in self.tasks:
            self.assertNotIn("oracle_totals",domain.get_instance(task))
            self.assertEqual(set(task["instance"]),{"booking_id","route","operating_carrier","status_benefits","passengers","checked_bags"})

    def test_complete_weight_tables_and_snapshot_eligibility(self):
        lines=(UPSTREAM/"reference_rules.txt").read_text().splitlines()
        for snap in ("R0","R1"):
            p=[domain.read_manual_page(snap,"weight_fees",i)["text"] for i in (1,2,3)]
            self.assertIn("\n".join(lines[156:176]),p[0])
            self.assertIn("\n".join(lines[177:186]),p[1])
            self.assertIn("at or below that slot's weight allowance",p[0])
            for upper in p[1:]:
                self.assertNotIn("Over 53 lbs / 24 kgs to 70 lbs / 32 kgs",upper)
                self.assertIn("(Over 70 lbs / 32 kgs to 100 lbs / 45 kgs)",upper)
            self.assertIn("sum of all three outside dimensions",domain.read_manual_page(snap,"size_fees",1)["text"])
            self.assertIn("eligible passenger list controls",domain.read_manual_page(snap,"checkin",1)["text"])

    def test_four_new_source_cases_and_joint_evidence(self):
        cases=self.tasks[16:20]
        inputs=[(t,solve(t,"R0"),[],[{"role":"tool","content":json.dumps(t["instance"])}]) for t in cases]
        self.assertEqual([len(t["instance"]["checked_bags"]) for t in cases],[1,2,3,2])
        self.assertEqual(set().union(*(set(domain.source_categories(t,p)) for t,p,_,_ in inputs)),
                         set(domain.CATEGORY_FACTS))
        self.assertEqual(domain.source_categories(cases[2],{}),[])
        self.assertNotIn("main_fare",domain.source_categories(cases[0],inputs[0][1]))
        # Without actual reads, two sampled Main regions do not prove the ten-region price rule.
        joint=domain.complementary_source_evidence(inputs)
        self.assertNotIn("main_first",joint)
        self.assertNotIn("third",joint)
        self.assertEqual(joint["allocation"],[cases[3]["id"]])
        self.assertEqual(domain.source_evidence(cases[3],inputs[3][1],[],[]),[])
        # Ten regions of first-slot evidence and ten of second-slot evidence from
        # separate successful traces establish the combined two-slot premium rule.
        def page(s):
            return {"section_id":s,"page":1}
        inputs[0][2].append(page("first"))
        inputs[1][2].append(page("second"))
        for t,p,pg,m in inputs[:2]:
            self.assertNotIn("premium_base",domain.source_evidence(t,p,pg,m))
        joined=domain.complementary_source_evidence(inputs)
        self.assertEqual(set(joined["premium_base"]),{cases[0]["id"],cases[1]["id"]})
        # Dropping a required PASS invalidates the cross-source proof.
        bad=list(inputs)
        bad[1]=(cases[1],{},[page("second")],inputs[1][3])
        self.assertNotIn("premium_base",domain.complementary_source_evidence(bad))
        inputs[0][2].append(page(TARGET_SECTION))
        inputs[1][2].append(page("weight_fees"))
        inputs[2][2].append({"section_id":"excess","page":2})
        inputs[3][2].append(page("size_fees"))
        self.assertNotIn("weight_fee",domain.complementary_source_evidence(inputs))
        inputs[2][2].append({"section_id":"weight_fees","page":2})
        self.assertEqual(set(domain.complementary_source_evidence(inputs)),set(domain.CARD_FACTS))
        # Distinct components may also be witnessed independently without any tariff page
        # stating both: one actual party transfer, another actual dual charge.
        transfer=self.tasks[11]
        dual=self.tasks[9]
        complementary=[(t,solve(t,"R0"),[],[{"role":"tool","content":json.dumps(t["instance"])}])
                       for t in (transfer,dual)]
        self.assertEqual(set(domain.complementary_source_evidence(complementary)["allocation"]),
                         {transfer["id"],dual["id"]})

    def test_tariff_manual_rows_against_csv(self):
        # Published manual row numbers for slots 1, 2, 3, 4+ on all ten frozen routes.
        rows = {"U.S.":(38,58,76,85),"Canada":(39,58,76,85),"Mexico":(40,60,77,86),
                "South America":(46,66,77,86),"Peru":(45,66,77,86),"Israel":(47,67,78,87),
                "Qatar":(48,67,78,87),"Europe":(49,67,78,87),"Japan":(50,68,79,88),"China":(50,68,79,88)}
        lines = (UPSTREAM/"reference_rules.txt").read_text().splitlines()
        for region, indices in rows.items():
            for slot,line in enumerate(indices,1):
                cols = lines[line-1].strip("|").split("|")
                for direction in (0,1):
                    table=fees(slot,direction)[region]
                    for cabin,column in [("Main Cabin",2),("Business",4),("First",5)]:
                        self.assertEqual(int(cols[column].strip().lstrip("$")),table[cabin],(region,slot,cabin,direction))

    def test_third_slot_weight_depends_on_route_and_base_fee(self):
        base_case = self.tasks[0]["instance"]
        for snapshot in ("R0","R1"):
            excess = domain.read_manual_page(snapshot,"excess",2)["text"]
            self.assertIn("third bag costs $150 in all three cabins, including First",excess)
            self.assertIn("paid piece with a 50 lb allowance",excess)
            self.assertIn("70 lb on those international routes",excess)
            for region, cabin, base, limit in [
                    ("U.S.","First",150,50), ("Canada","First",150,50),
                    ("Europe","First",0,70), ("Mexico","First",0,70),
                    ("U.S.","Business",150,50), ("Europe","Business",200,50),
                    ("Europe","Main Cabin",200,50)]:
                case = dict(base_case, route=dict(base_case["route"],tariff_region=region))
                bag = dict(case["checked_bags"][0], weight_lb=60, outside_dimensions_in=[30,20,10])
                person = dict(case["passengers"][0], cabin=cabin)
                row = bag_quote(case,bag,person,3,snapshot)
                self.assertEqual((row["base_fee"],row["adopted_limit_lb"],row["overweight_fee"]),
                                 (base,limit,0 if limit==70 else 100),(snapshot,region,cabin))

    def test_round4_sources_exercise_all_categories_and_admit_third_only_with_evidence(self):
        cases = self.tasks[20:24]
        answers = [solve(t,"R0") for t in cases]
        self.assertEqual([a["total_cost"] for a in answers],[400,550,485,750])
        self.assertEqual([[r["base_fee"] for r in a["bags"]] for a in answers[:3]],
                         [[0,0,0],[0,0,150],[40,45]])
        party = cases[3]
        self.assertEqual((party["oracle_totals"]["R0"][FIXED_CF],party["oracle_totals"]["R0"][SUM_CF]),
                         (950,780))
        self.assertEqual([(r["passenger_id"],r["overweight_fee"],r["oversize_fee"]) for r in answers[3]["bags"]],
                         [("P1",0,0),("P2",100,30)])
        exercised = {cat for t,a in zip(cases,answers) for cat in domain.source_categories(t,a)}
        self.assertEqual(exercised,set(domain.CATEGORY_FACTS))
        rows = [(t,a,[],[{"role":"tool","content":json.dumps(t["instance"])}]) for t,a in zip(cases,answers)]
        # Two fares alone are insufficient evidence for the complete third-position rule.
        self.assertNotIn("third",domain.complementary_source_evidence(rows))
        pages = [[("excess",2),(TARGET_SECTION,1)],[],[("first",1),("second",1)],
                 [("weight_fees",1),("weight_fees",2),("size_fees",1)]]
        for (_,_,read,_), actual in zip(rows,pages):
            read.extend({"section_id":s,"page":p} for s,p in actual)
        complete = domain.complementary_source_evidence(rows)
        self.assertEqual(set(complete),set(domain.CARD_FACTS))
        self.assertEqual(complete["third"],[cases[0]["id"]])
        damaged = copy.deepcopy(rows)
        damaged[0][1]["bags"][2]["adopted_limit_lb"] = 50
        self.assertEqual(domain.score(cases[0],"R0",damaged[0][1])["status"],"FAIL")
        self.assertNotIn("third",domain.complementary_source_evidence(damaged))

    def test_per_bag_boundaries(self):
        task=self.tasks[0]
        case=task["instance"]
        traveler=case["passengers"][0]
        bag=dict(case["checked_bags"][0],weight_lb=55, outside_dimensions_in=[30,18,17])
        def q(snap,slot=1,**changes):
            return bag_quote(case,dict(bag,**changes),traveler,slot,snap)
        self.assertEqual(q("R1")["overweight_fee"],0)
        self.assertEqual(q("R1",weight_lb=55.1)["overweight_fee"],100)
        self.assertEqual(q("R0",weight_lb=70)["overweight_fee"],0)
        self.assertEqual(q("R1",3,weight_lb=53)["overweight_fee"],30)
        self.assertEqual(q("R1",3,weight_lb=53.1)["overweight_fee"],100)
        self.assertEqual(q("R1",weight_lb=56)["bag_subtotal"],100)
        self.assertEqual(q("R1",outside_dimensions_in=[30,18,17.1])["oversize_fee"],200)

    def test_card_tariffs_cover_regional_exceptions_and_published_slots(self):
        facts = domain.CARD_FACTS
        regions = {
            "main_first": ("Puerto Rico", "Virgin Islands", "Canada", "Mexico", "Caribbean except Cuba/Haiti",
                           "Central America except Panama", "Guyana/Suriname", "$0 elsewhere"),
            "main_second": ("$45", "$65 Haiti", "$150 to Cuba", "$0 from Cuba", "$100 elsewhere"),
            "third": ("$150 domestic/Canada including First", "$0 First", "$200 others", "Fourth onward $200"),
            "ordinary": ("Paid bags allow 50 lb", "70 for Australia/New Zealand"),
            "weight_fee": ("through 53 lb $30", "through 70 $100 ($200 Cuba)",
                           "through 100 $450 India/China/Japan/South Korea/Hong Kong",
                           "refused Europe/Israel/Qatar/Australia/New Zealand", "$200 elsewhere", "Over 100 refused"),
            "size_fee": ("through 62 in $0", "through 65 $30", "through 115 $150 Panama",
                         "South America except Guyana/Suriname", "Europe/Israel/Qatar", "$200 elsewhere",
                         "Over 115 refused"),
            "allocation": ("every eligible passenger assignment and bag order", "Itemize both surcharges",
                           "base + max(overweight, oversize)", "lowest combined bag cost", "each ticket once"),
        }
        for key, terms in regions.items():
            for term in terms:
                self.assertIn(term, facts[key])
        for direction in (0, 1):
            for region, values in fees(1, direction).items():
                first = 40 if region in {"U.S.", "Puerto Rico"} else 35 if region in {"Canada", "Mexico"} else 0
                second = {40: 45, 35: 45}.get(first, 100)
                if region == "Haiti":
                    second = 65
                if region == "Cuba":
                    second = 150 if direction == 0 else 0
                self.assertEqual(values["Main Cabin"], first, region)
                self.assertEqual(fees(2, direction)[region]["Main Cabin"], second, region)
                for cabin in ("First","Business"):
                    self.assertEqual(values[cabin], 0, region)
                    self.assertEqual(fees(2, direction)[region][cabin], 0, region)
            for region, values in fees(3, direction).items():
                for cabin in ("First", "Business", "Main Cabin"):
                    third = 150 if region in {"U.S.", "Puerto Rico", "Canada"} else 0 if cabin == "First" else 200
                    self.assertEqual(values[cabin], third, region)
                    self.assertEqual(fees(4, direction)[region][cabin], 200, region)

    def test_card_budget_accepts_260_token_repair_and_enforces_endpoints(self):
        for count in (189, 190, 260, 420, 421):
            with self.subTest(count=count), patch.object(cards, "tokens", return_value=count):
                if 190 <= count <= 420:
                    forms = cards.card_set(domain.CARD_FACTS, domain.CARD_EDITS)
                    self.assertEqual(forms["frozen_old"], "\n".join(domain.CARD_FACTS.values()))
                else:
                    with self.assertRaises(cards.MaterialError):
                        cards.card_set(domain.CARD_FACTS, domain.CARD_EDITS)

    def test_round6_party_sources_require_transfer_and_both_surcharges(self):
        amounts = [(800,900,830), (850,1050,880), (790,865,820)]
        for task, expected in zip(self.tasks[24:27], amounts):
            with self.subTest(booking=task["id"]):
                self.assertEqual(len(task["instance"]["passengers"]),2)
                self.assertEqual(len(task["instance"]["checked_bags"]),2)
                for snapshot in ("R0","R1"):
                    answers = [solve(task,snapshot,variant) for variant in (None,FIXED_CF,SUM_CF)]
                    self.assertEqual(tuple(a["total_cost"] for a in answers),expected)
                gold = solve(task,"R0")
                self.assertIn("allocation_and_surcharges",domain.source_categories(task,gold))
                for variant in (FIXED_CF,SUM_CF):
                    self.assertEqual(domain.source_categories(task,solve(task,"R0",variant)),[])

    def test_round7_party_sources_have_unique_transfer_and_two_200_fees(self):
        amounts = [(890, 935, 1090), (885, 1030, 1085), (920, 930, 1120)]
        categories = {"allocation_and_surcharges", "weight_band", "ordinary_weight", "dimensions"}
        for task, expected in zip(self.tasks[27:30], amounts):
            case = task["instance"]
            self.assertEqual(len(case["passengers"]), 2)
            self.assertEqual(len(case["checked_bags"]), 2)
            shared, restricted = sorted(case["checked_bags"], key=lambda b: -len(b["eligible_passenger_ids"]))
            owner = shared["presenting_passenger_id"]
            self.assertEqual(len(shared["eligible_passenger_ids"]), 2)
            self.assertEqual(restricted["eligible_passenger_ids"], [owner])
            self.assertGreater(restricted["weight_lb"], 70)
            self.assertGreater(sum(restricted["outside_dimensions_in"]), 65)
            for snapshot in ("R0", "R1"):
                with self.subTest(booking=task["id"], snapshot=snapshot):
                    gold, fixed, additive = [solve(task, snapshot, cf) for cf in (None, FIXED_CF, SUM_CF)]
                    self.assertEqual((gold["total_cost"], fixed["total_cost"], additive["total_cost"]), expected)
                    rows = {b["bag_id"]: b for b in gold["bags"]}
                    self.assertNotEqual(rows[shared["bag_id"]]["passenger_id"], owner)
                    dual = rows[restricted["bag_id"]]
                    self.assertEqual((dual["overweight_fee"], dual["oversize_fee"]), (200, 200))
                    self.assertEqual(dual["bag_subtotal"], dual["base_fee"] + 200)
                    # Both no-transfer orderings are more expensive; the transfer
                    # leaves one bag per traveler and thus a single slot ordering.
                    for slot in (1, 2):
                        retained = solve(task, snapshot, fixed=(shared["bag_id"], owner, slot))
                        self.assertGreater(retained["total_cost"], gold["total_cost"])
            self.assertTrue(categories.issubset(domain.source_categories(task, solve(task, "R0"))))

    def test_official_reference_party_cost(self):
        native_available = importlib.util.find_spec("pandas") and importlib.util.find_spec("numpy")
        with patch.dict(sys.modules,REFERENCE_ADAPTERS):
            self.compare_reference()
        if native_available:
            self.compare_reference()

    def compare_reference(self):
        # Enumerate passenger partitions and let the untouched official code independently
        # optimize all slot permutations within each traveler. Exercise every frozen booking.
        prev=os.getcwd()
        try:
            os.chdir(UPSTREAM)
            spec=importlib.util.spec_from_file_location("official_airline",UPSTREAM/"compute_answer.py")
            ref=importlib.util.module_from_spec(spec)
            spec.loader.exec_module(ref)
        finally:
            os.chdir(prev)
        for task in self.tasks:
            case=task["instance"]; bags=case["checked_bags"]
            cheapest=float("inf")
            for owners in itertools.product(*(b["eligible_passenger_ids"] for b in bags)):
                total=0
                for p in case["passengers"]:
                    checked=[{"size":b["outside_dimensions_in"],"weight":b["weight_lb"]}
                             for b,o in zip(bags,owners) if o==p["passenger_id"]]
                    cost,_=ref.compute_answer(p["ticket_price"],case["route"]["direction"],
                            case["route"]["tariff_region"],p["cabin"],[{"carry_on":True}]+checked,ref.check_base_tables)
                    total+=int(cost)
                cheapest=min(cheapest,total)
            self.assertEqual(cheapest,task["oracle_totals"]["R0"]["gold"],task["id"])

if __name__ == "__main__":
    unittest.main()
