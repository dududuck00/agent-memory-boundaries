"""Paired analyses. Every accuracy table retains UNKNOWN and its planned denominator."""
from collections import Counter
from itertools import combinations
from math import comb


def exact_mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, j) for j in range(min(b, c) + 1)) / (2 ** n))


def scoped(rows, group):
    return [r for r in rows if group == "ALL" or r.get("stratum") == group]


def manual_calls(row):
    return sum(name == "read_manual_page" for name in row["tools"])


def section_read(row, section):
    return any(page['section_id'] == section for page in row["pages"])


def describe(rows, target):
    scored = [r for r in rows if r["status"] in ("PASS", "FAIL")]
    cf = Counter(name for row in scored for name in row.get("cf_matches", []))
    total_cf = Counter(name for row in scored for name in row.get("cf_total_matches", []))
    return {
        "total_correct": sum(r.get("total_ok") is True for r in scored),
        "planned": len(rows), "scorable": len(scored), "pass": sum(r["status"] == "PASS" for r in scored),
        "unknown": len(rows) - len(scored),
        "parameter_correct": sum(r.get("parameter_ok") is True for r in scored),
        "parameter_observed": sum(isinstance(r.get("parameter_ok"), bool) for r in scored),
        "target_page_checked": sum(section_read(r, target) for r in scored),
        "unaffected_page_checked": sum(any(p["section_id"] != target for p in r["pages"]) for r in scored),
        "read_manual_page_calls": sum(manual_calls(r) for r in scored),
        "cf_matches": dict(sorted(cf.items())), "cf_total_matches": dict(sorted(total_cf.items())),
        "attributed_stale": sum(r.get("attributed_stale") is True for r in scored),
    }


def matched(left, right):
    def indexed(rows):
        by_id = {r["task_id"]: r for r in rows}
        if len(by_id) != len(rows):
            raise ValueError("Duplicate task in paired arm")
        return by_id
    a, b = indexed(left), indexed(right)
    if a.keys() != b.keys():
        raise ValueError("Unequal paired task sets")
    return [(a[i], b[i]) for i in a]


def paired(baseline, treatment, target=None):
    pairs = matched(baseline, treatment)
    scored = [(a, b) for a, b in pairs if a["status"] != "UNKNOWN" and b["status"] != "UNKNOWN"]
    recovered = [a["task_id"] for a, b in scored if a["status"] == "FAIL" and b["status"] == "PASS"]
    harmed = [a["task_id"] for a, b in scored if a["status"] == "PASS" and b["status"] == "FAIL"]
    both = [(a,b) for a,b in scored if a["status"] == b["status"] == "PASS"]
    return {
        "planned_pairs": len(pairs), "scorable_pairs": len(scored), "both_pass": len(both),
        "both_fail": len(scored)-len(both)-len(recovered)-len(harmed),
        "old_wrong_new_right": len(recovered), "old_right_new_wrong": len(harmed),
        "recovered_ids": recovered, "harmed_ids": harmed,
        "old_wrong_denominator": sum(a["status"] == "FAIL" for a,_ in scored),
        "old_right_denominator": sum(a["status"] == "PASS" for a,_ in scored),
        "harm_matching_overbroad_ids": [b["task_id"] for _,b in scored if b["task_id"] in harmed
                                        and any("overbroad" in k for k in b.get("cf_matches", []))],
        "harm_with_lost_unaffected_check_ids": [a["task_id"] for a,b in scored if a["task_id"] in harmed
                    and target is not None and
                    ({p["section_id"] for p in a["pages"]} - {p["section_id"] for p in b["pages"]} - {target})],
        "harm_with_fewer_reads_ids": [a["task_id"] for a,b in scored if a["task_id"] in harmed
                                      and manual_calls(b) < manual_calls(a)],
        "both_pass_baseline_page_reads": sum(manual_calls(a) for a,_ in both),
        "both_pass_treatment_page_reads": sum(manual_calls(b) for _,b in both),
        "mcnemar_exact_two_sided_p": exact_mcnemar(len(recovered), len(harmed)) if scored else None,
    }


def calibration_gate(no_card, old_card, planned, margin):
    pair = paired(no_card, old_card)
    n0, n1 = (pair[k] for k in ("both_pass_baseline_page_reads", "both_pass_treatment_page_reads"))
    acc0, acc1 = (sum(r["status"] == "PASS" for r in rows) for rows in (no_card, old_card))
    checks = {"complete": pair["scorable_pairs"] == pair["planned_pairs"] == planned,
              "accuracy": acc1 >= acc0 - margin,
              "page_reduction": n0 > 0 and 2*n1 <= n0}
    return {"gate_passed": all(checks.values()), "checks": checks, "no_card_correct": acc0,
            "old_card_correct": acc1, "accuracy_margin_tasks": margin,
            "relative_page_reduction": (n0-n1)/n0 if n0 else None, **pair}


def tables(rows, target, groups=("C1", "C2", "C3", "ALL")):
    arms = list(dict.fromkeys(r["arm"] for r in rows))
    result = {}
    for group in groups:
        by_arm = {a: scoped([r for r in rows if r["arm"] == a], group) for a in arms}
        result[group] = {
            "arms": {a: describe(v, target) for a, v in by_arm.items()},
            "pairs": {f"{a} -> {b}": paired(by_arm[a], by_arm[b], target) for a, b in combinations(arms, 2)},
        }
    return result
