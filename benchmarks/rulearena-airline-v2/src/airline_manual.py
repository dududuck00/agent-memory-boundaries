"""Pagination of the two official RuleArena renderings, plus the party assignment procedure."""
from functools import lru_cache
from pathlib import Path

UPSTREAM = Path(__file__).resolve().parent / "upstream"
TARGET_SECTION = "weight_allowance"
PARTY_PROCEDURE = """Party check-in procedure
For a booking with companions, assign the checked pieces to travelers to obtain the lowest combined charge allowed by the tariff. The booking records which travelers may check each piece. Assign each piece to one of those travelers, using consecutive checked slots starting at one for each traveler. Any order of pieces within a traveler's slots is permitted. A bag's presenting traveler identifies who brought it to the counter. The eligible passenger list controls who may check it. Shared pieces can be reassigned between eligible companions before numbering slots. A piece with only one eligible traveler stays with that traveler. The trip total equals the sum of the ticket prices for the passengers listed on the manifest plus the sum of the bag subtotals for the chosen assignment. Each ticket and each chosen bag subtotal enters once. All pieces listed for checking are in addition to any personal or carry-on items already taken aboard."""
RULE0 = "* For First / Business, weight is 70 lbs / 32 kgs for complimentary bags and 50 lbs / 23 kgs for excess charged bags"
RULE1 = "* For First / Business, the complimentary checked-bag weight allowance on travel wholly within the United States is 55 lbs. The complimentary allowance on other routes is 70 lbs / 32 kgs. Excess charged bags have a 50 lbs / 23 kgs allowance."

def pages_from_file(rendering, first, last):
    lines = (UPSTREAM / rendering).read_text(encoding="utf-8").splitlines()
    return "\n".join(lines[first - 1:last]).strip()

@lru_cache(maxsize=2)
def manual(snapshot):
    if snapshot not in ("R0", "R1"):
        raise ValueError("Unknown tariff snapshot.")
    table = "reference_rules.txt"
    prose = "reference_rules_textual.txt"
    allowance = pages_from_file(table, 90, 156)
    assert allowance.count(RULE0) == 1
    if snapshot == "R1":
        allowance = allowance.replace(RULE0, RULE1)
    upper = pages_from_file(prose, 328, 330)
    wrong_band = "Over 53 lbs / 24 kgs to 70 lbs / 32 kgs"
    right_band = "Over 70 lbs / 32 kgs to 100 lbs / 45 kgs"
    assert upper.count(wrong_band) == 1
    upper = upper.replace(wrong_band, right_band)
    eligibility = ("Apply the overweight tables to the assigned checked slot. A piece at or below "
                   "that slot's weight allowance has a zero overweight charge. Only when it exceeds "
                   "the allowance do the bands below determine its overweight charge, using the "
                   "actual weight of the whole piece. Size charges are determined independently.")
    size_basis = ("Size is the sum of all three outside dimensions in inches. Through 62 inches "
                  "the oversize charge is zero. Record the size charge even when the weight charge "
                  "is higher. Charge the higher of those two amounts on top of the base fee.")
    allowance += ("\n\nApplication of the tariff tables. A checked slot listed at a zero base fee is "
                  "complimentary, including a zero fare based on route and cabin. The weight limit "
                  "belongs to the traveler and slot to which a piece is assigned. An overweight "
                  "charge applies only when the piece exceeds that slot's weight allowance.")
    excess1 = pages_from_file(prose, 166, 178).replace(
        "fee of your first checked bag", "fee of your third checked bag")
    return {
        "checkin": ("Cabin articles, ticketing and party check-in", [
            pages_from_file(table, 1, 33) + "\n\n" + PARTY_PROCEDURE]),
        "first": ("First checked bag by route and cabin", [pages_from_file(table, 34, 53) +
            "\n\nFor a traveler ticketed in Main Cabin, use the Main Cabin column for the route. "
            "The extra checked bag in the footnote applies to tickets expressly sold as Main Plus."]),
        "second": ("Second checked bag by route and cabin", [pages_from_file(table, 54, 71)]),
        "excess": ("Third and subsequent checked bags", [
            excess1,
            pages_from_file(table, 72, 89) + "\n" + pages_from_file(prose, 179, 183) +
            "\n\nFor standard First, Business and Main Cabin fares, read the third-bag row for the "
            "route and the column for the assigned traveler's cabin. For domestic U.S. and Canada "
            "travel the third bag costs $150 in all three cabins, including First. A $150 or $200 "
            "third bag is a paid piece with a 50 lb allowance. Wherever the First column lists $0, "
            "the third bag is complimentary and receives that route's First complimentary weight "
            "allowance (70 lb on those international routes). A separately named Flagship fare "
            "or status benefit applies when the booking specifies that entitlement."]),
        TARGET_SECTION: ("Complimentary allowances, weight and size limits", [allowance]),
        "weight_fees": ("Overweight charges by band and region", [
            eligibility + "\n\n" + pages_from_file(table, 157, 177) + "\n" + pages_from_file(prose, 285, 293),
            pages_from_file(table, 178, 187) + "\n" + upper + "\n" + pages_from_file(prose, 331, 339),
            upper + "\n" + pages_from_file(prose, 340, 356)]),
        "size_fees": ("Oversize charges by region", [size_basis + "\n\n" + pages_from_file(prose, 357, None)]),
    }

def list_manual_sections(snapshot):
    return [{"section_id": key, "title": title, "page_count": len(pages)}
            for key, (title, pages) in manual(snapshot).items()]

def read_manual_page(snapshot, section_id, page):
    section = manual(snapshot).get(section_id)
    if section is None or type(page) is not int or not 1 <= page <= len(section[1]):
        raise ValueError("Unknown manual page.")
    return {"section_id": section_id, "page": page, "text": section[1][page - 1]}
