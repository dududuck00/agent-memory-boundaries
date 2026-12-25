"""Freeze and hash disjoint generated returns, both gold snapshots and ablations."""
from __future__ import annotations
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from domain import CATEGORY_FACTS, source_evidence
from tax_manual import INDEX, read_manual_page
from tax_solver import compute, COMMIT, UPSTREAM, STALE_CF, OVERBROAD, MISSING

ROOT = Path(__file__).resolve().parents[1]


def encoded(obj):
    return (json.dumps(obj, ensure_ascii=False, indent=2) + '\n').encode()


def digest(b):
    return hashlib.sha256(b).hexdigest()


def build(split, stratum, i, pattern, status):
    seed = hashlib.sha256(f'rulearena-tax-v1:{split}:{stratum}:{i}'.encode()).digest()
    rng = random.Random(int.from_bytes(seed, 'big'))
    task_id = 'TX-' + seed.hex()[:12].upper()
    has_se = pattern in ('se', 'both'); has_q = pattern in ('q', 'both')
    single = status == 'single'
    profit = rng.randrange(40, 401)*50 if has_se else 0
    expenses = rng.randrange(400, 5600) if has_se else 0
    # Choose income on both sides of the applicable QDCG zero-rate limit.
    # Ordinary taxable income stays in the 12% band under all target edits.
    # The instance exposes only original form inputs, never these design strata.
    ordinary_taxable = rng.randrange(31000, 44400) if single else rng.randrange(71000, 88600)
    qual = rng.randrange(1200, 21000) if has_q else 0
    if split == 'A' and status == 'married filing jointly' and i == 5:
        qual += 5000  # exercise both the zero and positive worksheet bands in source returns
    if split == 'A' and i >= 10 and has_q:
        headroom = (44625 if single else 89250) - ordinary_taxable
        if i in (10, 11, 14):
            qual = max(1, headroom // 2)
        else:
            qual = headroom + rng.randrange(1500, 10500)
    nonqual = rng.randrange(90, 900)
    base_deduction = 13850 if single else 27700
    wage = round(ordinary_taxable + base_deduction - profit + profit*0.9235*0.153/2 - nonqual)
    amounts = dict(wage_tip_compensation=wage, ordinary_dividends=nonqual+qual, qualified_dividends=qual,
                   federal_income_tax_withheld=rng.randrange(600, 1900), foreign_tax_credit=rng.randrange(15, 250))
    if has_se:
        amounts.update(gross_receipts=profit+expenses, total_expenses=expenses, total_social_security_wages=wage)
    categories = ['single' if single else 'joint', 'ordinary_12pct', 'return_settlement']
    if has_se: categories.append('positive_se')
    if has_q:
        categories.append('positive_qdcg')
        categories.append('qdcg_spans_zero_and_15' if ordinary_taxable+qual > (44625 if single else 89250) else 'qdcg_all_zero_rate')
    stable = 'skip_se_adjustment' if has_se and (not has_q or i % 2 == 0) else 'skip_qdcg'
    case = dict(case_id=task_id, filing_status=status, age=rng.randrange(28,61), spouse_age=None if single else rng.randrange(28,61),
                blind=False, spouse_blind=False, itemized=False, number_of_dependents=0, amounts=amounts,
                other_amounts='All unlisted income, expenses, deductions, credits and payments are zero.')
    return dict(id=task_id, split=split, stratum=stratum, categories=categories, stable_ablation=stable, instance=case)


def build_dev():
    return [build('D',s,i,p, 'single' if s=='C1' else 'married filing jointly')
            for s in ('C1','C2','C3') for i,p in enumerate(('se','both')*3)]


def simple_qdcg_sources():
    # Only wages and qualified dividends contribute. The last three returns use
    # the lower bound of a $50 tax-table row within the 10% ordinary bracket.
    cases = [('single', 56475, 4000), ('married filing jointly', 114925, 5025),
             ('single', 57475, 5000), ('married filing jointly', 115925, 5525),
             ('single', 33875, 1000), ('married filing jointly', 67725, 2000),
             ('single', 43875, 1500), ('single', 18850, 1000),
             ('married filing jointly', 42700, 2000), ('single', 21850, 1500)]
    for i, (status, wage, dividends) in enumerate(cases, start=16):
        task = build('A', 'A', i, 'q', status)
        task['instance']['amounts'] = dict(wage_tip_compensation=wage, ordinary_dividends=dividends,
                                           qualified_dividends=dividends, federal_income_tax_withheld=0,
                                           foreign_tax_credit=0)
        deduction, ceiling = (13850, 44625) if status == 'single' else (27700, 89250)
        band = 'qdcg_all_zero_rate' if wage + dividends - deduction <= ceiling else 'qdcg_spans_zero_and_15'
        categories = ['single' if status=='single' else 'joint']
        if wage - deduction > (11000 if status == 'single' else 22000):
            categories.append('ordinary_12pct')
        task['categories'] = categories + ['positive_qdcg', band]
        yield task


def build_tasks():
    joint = 'married filing jointly'
    source_design = [
        ('single','none'),(joint,'none'),('single','both'),(joint,'both'),('single','both'),(joint,'both'),
        ('single','se'),(joint,'se'),('single','se'),(joint,'se'),
        ('single','q'),(joint,'q'),('single','q'),(joint,'q'),('single','both'),(joint,'both'),
    ]
    tasks = [build('A', 'A', i, pattern, status) for i, (status,pattern) in enumerate(source_design)]
    tasks.extend(simple_qdcg_sources())
    for split,s,n in [('B','B',48),('C','C1',48),('C','C2',36),('C','C3',36)]:
        for i in range(n):
            p = {'B': ('se','both','q','none'), 'C1': ('none','q','se','both'), 'C2': ('none',),
                 'C3': ('se','q','both','both')}[s]
            status = 'single' if s in ('B','C1') else joint
            tasks.append(build(split,s,i,p[i%len(p)],status))
    return tasks


def audit(task):
    case = task['instance']; missing = task['stable_ablation']
    before = compute(case,'TY0'); after=compute(case,'TY1')
    counter = {v:compute(case,'TY1',v,missing) for v in (STALE_CF,OVERBROAD,MISSING)}
    a,b = before['total_tax_owed'], after['total_tax_owed']
    cf = {k:v['total_tax_owed'] for k,v in counter.items()}
    if task['stratum'] in ('B','C1'): assert a == cf[STALE_CF] != b
    if task['stratum'] == 'C2': assert a == b != cf[OVERBROAD]
    if task['stratum'] == 'C3': assert a == b != cf[MISSING]
    if task['split'] == 'A':
        assert (a!=b) == (case['filing_status']=='single')
    return {'TY0':before,'TY1':after,**counter}


def freeze(folder=None):
    tasks=build_tasks()
    get_ids=lambda p: [t['id'] for t in tasks if t['stratum']==p]
    strata=('C1','C2','C3')
    # Systematic, seed-locked random ordering independently within each stratum.
    samples = {}
    for s in strata:
        ids=get_ids(s); random.Random('tax-holdout-v1:'+s).shuffle(ids);samples[s]=ids
    smoke=sum((samples[s][:k] for s,k in zip(strata,(6,5,4))),[])
    subset=sum((samples[s][:k] for s,k in zip(strata,(48,36,36))),[])
    gold={t['id']:audit(t) for t in tasks}
    assert len(gold)==len(tasks)==194
    get_signature=lambda t: digest(encoded({k:v for k,v in t['instance'].items() if k!='case_id'}))
    assert len({get_signature(t) for t in tasks+build_dev()})==212
    categories={t['split']:{c for task in tasks if task['split']==t['split'] for c in task['categories']} for t in tasks}
    assert categories['C']<=categories['A'] and categories['C']==set(CATEGORY_FACTS)
    files = {'tasks.json':encoded(tasks),'gold_and_counterfactuals.json':encoded(gold)}
    src_hashes={p.name:digest(p.read_bytes()) for p in UPSTREAM.iterdir() if p.is_file()}
    manual_sha={snap:{f'{sec}/{p}':digest(read_manual_page(snap,sec,p)['text'].encode())
                 for sec,(_,pages) in INDEX.items() for p in range(1,len(pages)+1)} for snap in ('TY0','TY1')}
    source = [t for t in tasks if t['split']=='A']
    category_counts = Counter(category for t in source for category in t['categories'])
    pages = [{'section_id':section, 'page':page} for section,(_,entries) in INDEX.items()
             for page in range(1,len(entries)+1)]
    fact_counts = Counter(fact for t in source for fact in source_evidence(t, gold[t['id']]['TY0'], pages))
    assert min(category_counts.values()) >= 2 and min(fact_counts.values()) >= 2
    manifest=dict(panel='RuleArena-Tax',upstream='https://github.com/SkyRiver-2000/RuleArena',commit=COMMIT,
                  upstream_sha256=src_hashes,task_count=len(tasks),counts=dict(Counter(t['stratum'] for t in tasks)),
                  smoke_ids=smoke,subset36_ids=subset,sha256={k:digest(v) for k,v in files.items()},
                  task_sha256={t['id']:digest(encoded(t)) for t in tasks},manual_page_sha256=manual_sha,
                  category_coverage={k:sorted(v) for k,v in categories.items()},counterfactual_verified_tasks=len(gold),
                  eligible_source_tasks_per_category=dict(sorted(category_counts.items())),
                  eligible_source_tasks_per_card_fact=dict(sorted(fact_counts.items())),
                  ordinary_manual_source='Below $100k use the verbatim labeled rows in basic_forms_textual. Above $100k use the basic_forms Line 15 (unrounded) tables and transpose the two misaligned product/subtraction cells. Both forms are from pinned tax/prompt.py.',
                  preferential_manual_source='RuleArena tax/prompt.py lines 206–259 retain all 25 worksheet lines. A labeled panel guide gives the ordinary-income base, 0% allocation, taxable dividends and gains remaining for the 15% band, ordinary tax on lines 5 and 1, and the line 25 minimum. Applicability guidance from lines 199–205 accompanies ordinary/4.',
                  instance_line_13='get_taxpayer_case explicitly returns the input Form 1040 line 13 QBI deduction amount, previously included in unlisted zero deductions.',
                  counterfactual_total_inequalities={'B_stale':48,'C1_stale':48,'C2_overbroad':36,'C3_missing_stable':36},
                  snapshot_delta='TY1 increases the Single line 12 deduction by $1,600 for filers without age/blindness boxes. TY0 follows the pinned RuleArena 2023 forms.',
                  overbroad='Apply the $1,600 increase to all statuses.',missing_stable='A preassigned omission of the half-SE adjustment or QDCG worksheet. See stable_ablation per return.',
                  page_word_counts={f'{s}/{p}':len(read_manual_page('TY0',s,p)['text'].split()) for s,(_,pages) in INDEX.items() for p in range(1,len(pages)+1)})
    files['manifest.json']=encoded(manifest)
    folder=ROOT/'frozen' if folder is None else Path(folder)
    folder.mkdir(exist_ok=True)
    for name,data in files.items():
        path=folder/name
        if path.exists() and path.read_bytes()!=data:
            raise RuntimeError(f'Existing frozen file differs: {name}')
        if not path.exists(): path.write_bytes(data)
    return manifest


if __name__=='__main__':
    print(json.dumps({k:v for k,v in freeze().items() if k in ('task_count','counts','sha256')}))
