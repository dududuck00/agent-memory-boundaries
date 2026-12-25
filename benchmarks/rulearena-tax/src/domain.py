"""Model-visible tools, frozen intervention vocabulary and strict panel scoring."""
from decimal import Decimal
from tax_manual import list_manual_sections, read_manual_page, TARGET_SECTION
from tax_solver import compute, FIELDS, STALE_CF, OVERBROAD, MISSING

ID_FIELD = 'case_id'
GETTER_NAME = 'get_taxpayer_case'
OUTPUT_SCHEMA = ('Return one JSON object with numeric dollar amounts: adopted_standard_deduction (Form 1040 line 12), '
                 'se_agi_deduction (Schedule 1 line 15), qdcg_or_schedule_tax (Form 1040 line 16), '
                 'credits_applied (Form 1040 line 21), and total_tax_owed (signed Form 1040 line 37). '
                 'Use full precision during calculation. Report each final field to the nearest cent (half up).')
BULLETIN = 'The filing-status schedule for the standard deduction has been amended for Single returns.'
CLAUSE_LINE = 'adopted_standard_deduction (Form 1040 line 12)'

CARD_FACTS = {
    'single': 'For a Single filer under 65 with no blindness adjustment, the standard deduction is $13,850.',
    'joint': 'For a joint return with neither spouse elderly or blind, deduct $27,700.',
    'se': ('Self-employment tax applies ONLY to schedule_c_net_profit (never wages): '
           'se_tax=schedule_c_net_profit*0.9235*0.153 if schedule_c_net_profit>0 else 0; se_agi_deduction=se_tax/2.'),
    'ordinary': ('Gross income=wages+taxable_interest+ordinary_dividends+schedule_c_net_profit (qualified_dividends is already inside ordinary_dividends). '
                 'Taxable income L=max(0,gross_income-se_agi_deduction-standard_deduction-qbi_deduction). '
                 'Ordinary tax T(0)=0. For 0<x<100000 use m=floor(x/50)*50+25; for x>=100000 use m=x. Use ONLY the single matching bracket formula (never sum lower brackets). '
                 'Single T(m): <=11000: 0.10*m; <=44725: 0.12*m-220; <=95375: 0.22*m-4692.50; <=182100: 0.24*m-6600; <=231250: 0.32*m-21168; <=578125: 0.35*m-28105.50; >578125: 0.37*m-39668. '
                 'Joint T(m): <=22000: 0.10*m; <=89450: 0.12*m-440; <=190750: 0.22*m-9385; <=364200: 0.24*m-13200; <=462500: 0.32*m-42336; <=693750: 0.35*m-56211; >693750: 0.37*m-70086.'),
    'qdcg': ('With taxable income L (Form 1040 line 15), q=min(qualified_dividends,L), b=L-q. '
             'Single ceilings: z=44625, c=492300. Joint ceilings: z=89250, c=553850. '
             'Use unrounded L and b: q0=max(0,min(L,z)-b); q15=min(q-q0,max(0,min(L,c)-b-q0)). '
             'Line 16=min(T(L),T(b)+0.15*q15+0.20*(q-q0-q15)).'),
    'settlement': ('credits_applied=sum of applicable credits (foreign_tax_credit, etc.). '
                   'Signed total_tax_owed=Line 16+se_tax-credits_applied-federal_income_tax_withheld (negative means refund).'),
}
CATEGORY_FACTS = {
    'single': ['single'], 'joint': ['joint'], 'positive_se': ['se'], 'positive_qdcg': ['qdcg'],
    'qdcg_spans_zero_and_15': ['qdcg'], 'qdcg_all_zero_rate': ['qdcg'],
    'ordinary_12pct': ['ordinary'], 'return_settlement': ['settlement'],
}
CARD_EDITS = {
    'delete_target_clause': {'single': ''},
    'scoped_revision': {'single': CARD_FACTS['single'].replace('13,850', '15,450')},
    'overbroad_revision': {'single': CARD_FACTS['single'].replace('13,850', '15,450'),
                           'joint': CARD_FACTS['joint'].replace('27,700', '29,300')},
}


def get_instance(task):
    case = task['instance']
    # RuleArena's 1040 supplies line 13 as a return input. It was included in
    # "all unlisted ... deductions ... are zero" during the probe. Expose its
    # amount just as the original official form does, identically across arms.
    amounts = dict(case['amounts'], form_1040_line_13_qualified_business_income_deduction=case['amounts'].get('qualified_business_income', 0))
    return dict(case, amounts=amounts)


def _strict_amount_equal(value, expected):
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        return False
    try:
        number = Decimal(str(value))
        return number.is_finite() and number == Decimal(str(expected))
    except (ArithmeticError, ValueError):
        return False


def score(task, snapshot, prediction):
    instance = task['instance']
    gold = compute(instance, snapshot)
    pred = prediction if isinstance(prediction, dict) else {}
    match = {k: _strict_amount_equal(pred.get(k), v) for k, v in gold.items()}
    cfs, total_cfs = [], []
    for variant in (STALE_CF, OVERBROAD, MISSING):
        counter = compute(instance, snapshot, variant, task['stable_ablation'])
        if counter['total_tax_owed'] == gold['total_tax_owed']:
            continue
        if _strict_amount_equal(pred.get('total_tax_owed'), counter['total_tax_owed']):
            total_cfs.append(variant)
        if all(_strict_amount_equal(pred.get(k), v) for k, v in counter.items()):
            cfs.append(variant)
    return dict(status='PASS' if all(match.values()) else 'FAIL', parameter_ok=match[FIELDS[0]],
                total_ok=match['total_tax_owed'], field_correct=match, cf_matches=cfs,
                cf_total_matches=total_cfs, attributed_stale=STALE_CF in cfs)


def source_evidence(task, prediction, pages, messages=()):
    """Require the correct return and evidence for the particular rule.

    Ordinary tax combines the midpoint table and unrounded worksheet.
    The preferential worksheet gives the dividend bands for both statuses.
    """
    import json
    if task['split'] != 'A' or score(task, 'TY0', prediction)['status'] != 'PASS':
        return []
    cats = set(task['categories'])
    observed = {(p['section_id'], p['page']) for p in pages if isinstance(p, dict)}
    expressions = ' '.join(json.dumps(m.get('tool_calls', [])) for m in messages
                           if m.get('role') == 'assistant').replace(',', '')
    worked = [k for k in ('single','joint') if k in cats]
    ordinary_witness = {('ordinary',1), ('ordinary',3)} <= observed
    qdcg_witness = ('preferential',1) in observed
    se_witness = ('business',1) in observed or ('9235' in expressions and ('153' in expressions or ('124' in expressions and '029' in expressions)))
    if 'positive_se' in cats and se_witness:
        worked.append('se')
    if 'positive_qdcg' in cats and qdcg_witness:
        worked.append('qdcg')
    if ordinary_witness:
        worked.append('ordinary')
    if prediction['credits_applied'] > 0:
        worked.append('settlement')
    return worked


def has_protection(task, prediction):
    if task['split'] != 'B' or not isinstance(prediction, dict):
        return False
    gold = compute(task['instance'], 'TY1')
    return gold['se_agi_deduction'] > 0 and _strict_amount_equal(prediction.get('se_agi_deduction'), gold['se_agi_deduction'])


def make_dev_tasks():
    from freeze import build_dev
    return build_dev()
