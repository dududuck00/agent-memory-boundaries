"""Run the pinned RuleArena arithmetic without importing its LLM extraction stack."""
from __future__ import annotations

import ast
import math
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from types import SimpleNamespace

UPSTREAM = Path(__file__).resolve().parent / 'upstream'
COMMIT = '59f60f6b4eb93a9b6d187ec781349d4f15618903'
BASE_SINGLE = 13850
BASE_JOINT = 27700
DELTA = 1600
FIELDS = ('adopted_standard_deduction', 'se_agi_deduction', 'qdcg_or_schedule_tax',
          'credits_applied', 'total_tax_owed')


def _load_official_rules():
    # Only compile the published deterministic functions. No imports, model calls,
    # data generation, extraction methods or evaluator credentials are needed.
    path = UPSTREAM / 'micro_evaluation.py'
    module = ast.parse(path.read_bytes(), filename=str(path))
    start = next(i for i, n in enumerate(module.body) if getattr(n, 'name', None) == 'standard_deduction')
    end = next(i for i, n in enumerate(module.body) if getattr(n, 'name', None) == 'compute_answer') + 1
    functions = module.body[start:end]
    assert all(isinstance(node, ast.FunctionDef) for node in functions)
    future = ast.parse('from __future__ import annotations').body[0]
    rules = {'np': SimpleNamespace(floor=math.floor, ceil=math.ceil)}
    exec(compile(ast.Module([future, *functions], []), str(path), 'exec'), rules)
    return rules


OFFICIAL = _load_official_rules()
STALE_CF = 'CF_stale_TY0'
OVERBROAD = 'CF_overbroad_all_statuses'
MISSING = 'CF_missing_stable_rule'


# Blank amounts on the published return are zero. These are INPUT fields; calculated
# line values have no defaults and must be written by the upstream solver itself.
ZERO_AMOUNT_FIELDS = (
    'household_employee_wage unreported_tip nontaxable_combat_pay taxable_interest '
    'taxable_ira_distributions taxable_pensions taxable_social_security_benefits '
    'taxable_state_refunds alimony_income sale_of_business rental_real_estate_sch1 '
    'farm_income unemployment_compensation other_income educator_expenses hsa_deduction '
    'ira_deduction student_loan_interest_deduction other_adjustments qualified_business_income '
    'amt_f6251 credit_repayment foreign_tax_credit dependent_care retirement_savings '
    'elderly_disabled_credits plug_in_motor_vehicle alt_motor_vehicle other_additional_taxes '
    'earned_income_credit returns_and_allowances cost_of_goods_sold other_inc_sched_c '
    'expenses_of_home num_qualifying_children num_other_dependents'
).split()


def official_inputs(case):
    data = dict.fromkeys(ZERO_AMOUNT_FIELDS, 0)
    data.update(case['amounts'])
    data.update(filing_status=case['filing_status'], age=case['age'], spouse_age=case['spouse_age'] or 0,
                itemized=False, blind=False, spouse_blind=False, has_student_loans_or_education_expenses=False,
                self_employed=bool(data.get('gross_receipts')))
    return SimpleNamespace(**data)


def cents(value):
    # RuleArena uses floating point, so clean representation noise 1e-10 dollars
    # before applying the panel's cent convention. No intermediate form lines round.
    return float(Decimal(str(round(value, 9))).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP))


def compute(case, snapshot, variant='gold', missing='skip_qdcg'):
    if snapshot not in ('TY0', 'TY1') or variant not in ('gold', STALE_CF, OVERBROAD, MISSING):
        raise ValueError((snapshot, variant))
    data = official_inputs(case)
    # FunctionType supplies a per-return global namespace for the controlled
    # interventions. The unmodified official function and module stay thread-safe.
    from types import FunctionType
    rules = OFFICIAL.copy()
    old_sd = rules['standard_deduction']

    def deduction(status, age, spouse_age, blind, spouse_blind):
        base = old_sd(status, age, spouse_age, blind, spouse_blind)
        has_boxes = age >= 65 or blind or (status == 'married filing jointly' and (spouse_age >= 65 or spouse_blind))
        if has_boxes:
            return base
        if snapshot == 'TY1' and variant != STALE_CF and (status == 'single' or variant == OVERBROAD):
            return base + DELTA
        return base

    rules['standard_deduction'] = deduction
    if variant == MISSING:
        if missing == 'skip_qdcg':
            rules['qualified_dividends_and_capital_gain_tax_worksheet'] = lambda p: OFFICIAL['calc_tax'](p.computed_taxable_income, p.filing_status)
        elif missing == 'skip_se_adjustment':
            # Retain the SE tax itself, removing solely its deduction from AGI.
            # Equal and opposite adjustments restore the unadjusted income.
            base = official_inputs(case)
            OFFICIAL['compute_answer'](base)
            data.other_adjustments -= base.self_employment_deductible
        else:
            raise ValueError(missing)
    solver = FunctionType(OFFICIAL['compute_answer'].__code__, rules)
    total, p = solver(data)
    return dict(zip(FIELDS, (p.standard_or_itemized_deductions,
                             0 if variant == MISSING and missing == 'skip_se_adjustment' else cents(p.self_employment_deductible),
                             cents(p.computed_taxes), cents(p.computed_accumulated_credits), cents(total))))
