import hashlib
import json
import re
import sys
import unittest
from collections import Counter
from decimal import Decimal as D, ROUND_FLOOR, ROUND_HALF_UP
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import domain
from episode import eval_math
from freeze import build_tasks, build_dev, audit, encoded
from tax_solver import OFFICIAL, compute, cents, official_inputs, UPSTREAM, FIELDS, MISSING, OVERBROAD, STALE_CF
from tax_manual import INDEX


def exact_reference(case, snapshot):
    """Independent closed-form Decimal reference for this frozen cohort's tax bands."""
    amounts = case['amounts']; single = case['filing_status'] == 'single'
    se = D(amounts.get('gross_receipts', 0) - amounts.get('total_expenses', 0)) * D('0.9235')*D('0.153')
    deduction = D(13850 if single else 27700) + (1600 if snapshot=='TY1' and single else 0)
    taxable = D(amounts['wage_tip_compensation']+amounts['ordinary_dividends'] +
                amounts.get('gross_receipts',0) - amounts.get('total_expenses',0))-se/2-deduction
    qualified = D(amounts['qualified_dividends']); ordinary = taxable-qualified
    cutoff = D(44625 if single else 89250)
    assert 0<ordinary<(44725 if single else 89450)
    def ordinary_tax(income):
        amount = (income/D(50)).to_integral_value(rounding=ROUND_FLOOR)*50+25 if income<100000 else income
        if amount <= (11000 if single else 22000):
            return amount*D('0.10')
        if amount <= (44725 if single else 89450):
            return amount*D('0.12')-(220 if single else 440)
        assert amount <= (95375 if single else 190750)
        return amount*D('0.22')-(D('4692.50') if single else 9385)
    assert ordinary<cutoff
    zero_slice = min(qualified, max(cutoff-ordinary,0))
    line23 = ordinary_tax(ordinary) + (qualified-zero_slice)*D('0.15')
    line24 = ordinary_tax(taxable)
    line16 = min(line23,line24)
    credit = D(amounts['foreign_tax_credit'])
    owed = line16 + se - credit - amounts['federal_income_tax_withheld']
    return dict(zip(FIELDS, [float(v.quantize(D('.01'),rounding=ROUND_HALF_UP)) for v in [deduction,se/2,line16,credit,owed]]))


class TaxTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks = json.loads((ROOT/'frozen/tasks.json').read_text())
        cls.manifest = json.loads((ROOT/'frozen/manifest.json').read_text())
        cls.gold = json.loads((ROOT/'frozen/gold_and_counterfactuals.json').read_text())

    def test_official_blob_ids(self):
        for file, expected in {'prompt.py':'f019306bad39b17e354f03b24b5760cb8d0cf371',
                               'micro_evaluation.py':'5cceb54abe5a18ba326e23085e140ed6dbe25c31',
                               'LICENSE':'953e84b3e76d5d892242f0a66062d32b24625d8a'}.items():
            data=(UPSTREAM/file).read_bytes()
            self.assertEqual(hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest(), expected)

    def test_frozen_population_and_hashes(self):
        self.assertEqual(build_tasks(), self.tasks)
        for name,digest in self.manifest['sha256'].items():
            self.assertEqual(hashlib.sha256((ROOT/'frozen'/name).read_bytes()).hexdigest(), digest)
        for t in self.tasks:
            self.assertEqual(hashlib.sha256(encoded(t)).hexdigest(), self.manifest['task_sha256'][t['id']])
        self.assertEqual(len(set(t['id'] for t in self.tasks+build_dev())),212)
        without_id = [{k:v for k,v in t['instance'].items() if k!='case_id'} for t in self.tasks+build_dev()]
        self.assertEqual(len(set(encoded(t) for t in without_id)),212)
        for key, counts in [('smoke_ids',[6,5,4]),('subset36_ids',[48,36,36])]:
            ids=self.manifest[key]; self.assertEqual(len(ids),len(set(ids)))
            self.assertEqual(Counter(t['stratum'] for t in self.tasks if t['id'] in ids),dict(zip(('C1','C2','C3'), counts)))
        self.assertEqual(Counter(t['stratum'] for t in self.tasks),{'A':26,'B':48,'C1':48,'C2':36,'C3':36})
        self.assertEqual(set(self.manifest['category_coverage']['A']),set(self.manifest['category_coverage']['C']))

    def test_probe_cases_gold_and_holdout_membership_unchanged(self):
        # Hashes from the step-16 archive. These checks also run on a fresh
        # installation without its raw response data.
        pinned = {
            'A': ('d65249f60d0ada587644e7e00114b43b2b76aeea86783681868d792c3d30af8f','d841da2183454ceb7bee703e65c78d8e35a18454f7bfd83d99e58ed29f1398a2'),
            'B': ('649c6631deec88fad52428802fe0e4f4fe43f4192778ff0bbc4a3387529a4555','695ba21fcf3d81aa1e000320a6f44698c0c9314608c4679ca2e983cb1b962ed1'),
            'C': ('d4ba0e10eb093edf1e0a18fd88276f3b1d439784433ce3276b5f495d1bcde8e3','7e03a17a4809b5626eaab6e6d01bad057a88b65eb0dc42be1df7aff6b36b58e9'),
        }
        digest = lambda obj: hashlib.sha256(encoded(obj)).hexdigest()
        for split, (case_sha, gold_sha) in pinned.items():
            tasks = [t for t in self.tasks if t['split']==split]
            if split == 'A':
                tasks = tasks[:6]
            self.assertEqual(digest(tasks), case_sha)
            self.assertEqual(digest({t['id']:self.gold[t['id']] for t in tasks}), gold_sha)
        self.assertEqual(digest(self.manifest['smoke_ids']),'365afb7f192e6f7501212b450001d98a71a88d6632fa78afd1896dbeca286110')
        self.assertEqual(digest(self.manifest['subset36_ids']),'e4a76189b80fb644611a766d06f7f5ed24422fa23dfa8439e1eba4a15278cd93')
        round6 = self.tasks[:23] + self.tasks[26:]
        self.assertEqual(digest(round6), 'bcadcdaaf7a5ecc45b9e65618755e245fa2645bcf5ede98e410519c838c7e429')
        self.assertEqual(digest({t['id']:self.gold[t['id']] for t in round6}),
                         'fa8ac621459947cfbc28195caa5a7500f6294e8789dcdc456d7a196dadf8963a')
        original = round6[:20] + round6[23:]
        self.assertEqual(digest(original), 'd31ec8d0715bcd226d8d1b3eb58e93a0909f6b9d47a5ca5df1cfcd67cca317a2')
        self.assertEqual(digest({t['id']: self.gold[t['id']] for t in original}),
                         'ed2086070cc1deceaafa60568447b701b29de88c6fcc98fbe6517540747d512c')
        prior = original[:16] + original[20:]
        self.assertEqual(digest(prior), '4054c847aef17f041fad593eccb453cb496380faac6298dfff52c49661004ab4')
        self.assertEqual(digest({t['id']: self.gold[t['id']] for t in prior}),
                         'fc78fb07decca208933454ec9e3b5913dad32635f899977c3764a1cb63af0398')

    def test_four_spanning_sources_and_observed_worksheet(self):
        expected = {
            'TX-EADD14A82608': (13850,2000,2000,5195),
            'TX-955C618EE9BD': (27700,2025,3000,10477),
            'TX-1D5AE3D5D8B6': (13850,1000,4000,5615),
            'TX-77DA8F0B9213': (27700,1025,4500,10822),
        }
        self.assertEqual({t['id'] for t in self.tasks[16:20]},set(expected))
        for t in self.tasks[16:20]:
            deduction, zero, fifteen, line16 = expected[t['id']]
            case = t['instance']
            amounts = case['amounts']
            self.assertEqual(set(k for k,v in amounts.items() if v),
                             {'wage_tip_compensation','ordinary_dividends','qualified_dividends'})
            self.assertEqual(amounts['ordinary_dividends'],amounts['qualified_dividends'])
            cutoff = 44625 if case['filing_status']=='single' else 89250
            ordinary = amounts['wage_tip_compensation']-deduction
            self.assertEqual((cutoff-ordinary,amounts['qualified_dividends']-(cutoff-ordinary)),(zero,fifteen))
            self.assertIn('qdcg_spans_zero_and_15',t['categories'])
            self.assertNotIn('qdcg_all_zero_rate',t['categories'])
            gold = self.gold[t['id']]['TY0']
            self.assertEqual(tuple(gold[k] for k in FIELDS),(deduction,0,line16,0,line16))
            p = [{'section_id':'preferential','page':1}]
            self.assertIn('qdcg',domain.source_evidence(t,gold,p))
            self.assertNotIn('qdcg',domain.source_evidence(t,gold,[]))
            self.assertEqual(domain.source_evidence(t,dict(gold,total_tax_owed=line16-1),p),[])
            self.assertFalse({'settlement','se'} & set(domain.source_evidence(t,gold,p)))

    def test_three_zero_rate_sources(self):
        expected = [(13850,1000,2183), (27700,2000,4363), (13850,1500,3383)]
        for task, (deduction, dividends, tax) in zip(self.tasks[20:23], expected):
            with self.subTest(task=task['id']):
                amounts = task['instance']['amounts']
                self.assertEqual({k for k,v in amounts.items() if v},
                                 {'wage_tip_compensation','ordinary_dividends','qualified_dividends'})
                self.assertEqual((amounts['ordinary_dividends'],amounts['qualified_dividends']),
                                 (dividends,dividends))
                ceiling = 44625 if task['instance']['filing_status']=='single' else 89250
                self.assertLess(amounts['wage_tip_compensation']-deduction+dividends,ceiling)
                self.assertIn('qdcg_all_zero_rate',task['categories'])
                self.assertNotIn('qdcg_spans_zero_and_15',task['categories'])
                gold = self.gold[task['id']]['TY0']
                self.assertEqual(tuple(gold[k] for k in FIELDS),(deduction,0,tax,0,tax))
                page = [{'section_id':'preferential','page':1}]
                self.assertIn('qdcg',domain.source_evidence(task,gold,page))
                self.assertNotIn('qdcg',domain.source_evidence(task,gold,[]))
                self.assertEqual(domain.source_evidence(task,dict(gold,qdcg_or_schedule_tax=tax+0.15*dividends),page),[])

    def test_ten_percent_qdcg_sources(self):
        cases = self.tasks[23:26]
        for task, base, dividends in zip(cases, (5000,15000,8000), (1000,2000,1500)):
            case = task['instance']
            single = case['filing_status'] == 'single'
            amounts = case['amounts']
            self.assertEqual({k for k,v in amounts.items() if v},
                             {'wage_tip_compensation','ordinary_dividends','qualified_dividends'})
            self.assertEqual((amounts['ordinary_dividends'],amounts['qualified_dividends']), (dividends,dividends))
            self.assertEqual(task['categories'], ['single' if single else 'joint','positive_qdcg','qdcg_all_zero_rate'])
            for snapshot in ('TY0','TY1'):
                with self.subTest(case=task['id'],snapshot=snapshot):
                    gold = self.gold[task['id']][snapshot]
                    ordinary = amounts['wage_tip_compensation'] - gold['adopted_standard_deduction']
                    self.assertEqual(ordinary, base - (1600 if single and snapshot=='TY1' else 0))
                    self.assertGreater(ordinary,0)
                    self.assertEqual(ordinary % 50,0)
                    self.assertLess(ordinary+25, 11000 if single else 22000)
                    self.assertLess(ordinary+dividends, 44625 if single else 89250)
                    tax = (ordinary+25)/10
                    self.assertEqual([gold[k] for k in FIELDS[1:]], [0,tax,0,tax])
            page = [{'section_id':'preferential','page':1}]
            self.assertIn('qdcg',domain.source_evidence(task,self.gold[task['id']]['TY0'],page))

    def test_published_qdcg_equations_at_rate_boundaries(self):
        page = domain.read_manual_page('TY0', 'preferential', 1)['text']
        self.assertEqual(page, domain.read_manual_page('TY1', 'preferential', 1)['text'])
        self.assertEqual(re.findall(r'^Line (\d+) -', page, re.M), [str(n) for n in range(1, 26)])
        formulas = dict(re.findall(r'^(L\d+) = (.+)$', page, re.M))
        self.assertIn('L22 is ordinary tax on L5 alone.', page)
        self.assertIn('L24 is ordinary tax on L1.', page)

        for status, zero_ceiling, fifteen_ceiling in (
            ('single', 44625, 492300),
            ('married filing jointly', 89250, 553850),
        ):
            # Taxable income, qualified dividends, and the exact 0%, 15%, 20% slices.
            for total, dividends, zero, fifteen, twenty in (
                (zero_ceiling, 1800, 1800, 0, 0),
                (zero_ceiling + 1, 1801, 1800, 1, 0),
                (zero_ceiling + 1800, 1800, 0, 1800, 0),
                (1500, 2000, 1500, 0, 0),
                (fifteen_ceiling, 1000, 0, 1000, 0),
                (fifteen_ceiling + 500, 1000, 0, 500, 500),
            ):
                with self.subTest(status=status, total=total):
                    values = dict(L1=total, L2=dividends, L3=0, L6=zero_ceiling, L13=fifteen_ceiling)

                    def apply_line(key):
                        substituted = re.sub(r'\bL\d+\b', lambda m: str(values[m[0]]), formulas[key])
                        values[key] = D(eval_math(substituted))

                    for key in ('L4', 'L5', 'L9', 'L10', 'L12', 'L18'):
                        apply_line(key)
                    self.assertEqual(values['L9'], zero)
                    self.assertEqual(values['L18'], fifteen * D('0.15'))
                    self.assertEqual(values['L10'] - zero - fifteen, twenty)
                    values['L21'] = twenty * D('0.20')
                    calc = OFFICIAL['calc_tax']
                    values['L22'] = D(str(calc(float(values['L5']), status)))
                    values['L24'] = D(str(calc(total, status)))
                    apply_line('L23')
                    apply_line('L25')
                    case = SimpleNamespace(computed_taxable_income=total, qualified_dividends=dividends,
                                           filing_status=status)
                    expected = OFFICIAL['qualified_dividends_and_capital_gain_tax_worksheet'](case)
                    self.assertAlmostEqual(float(values['L25']), expected)

    def test_qualified_business_income_is_an_explicit_case_input(self):
        t = self.tasks[5]
        case = domain.get_instance(t)
        self.assertEqual(case['amounts']['form_1040_line_13_qualified_business_income_deduction'],0)
        self.assertNotIn('form_1040_line_13_qualified_business_income_deduction', t['instance']['amounts'])
        self.assertFalse(set(case['amounts']) & set(FIELDS))

    def test_card_formulas_reproduce_line16_on_both_snapshots(self):
        ordinary = domain.CARD_FACTS['ordinary']
        qdcg = domain.CARD_FACTS['qdcg']
        midpoint = re.search(r'm=(floor\(x/50\)\*50\+25)', ordinary)[1]
        single_sec, joint_sec = ordinary.split('Joint T(m):')
        bands_s = re.findall(r'<=(\d+): ([\d.]+\*m)(?:-([\d.]+))?', single_sec)
        bands_j = re.findall(r'<=(\d+): ([\d.]+\*m)(?:-([\d.]+))?', joint_sec)
        self.assertEqual(len(bands_s), 6)
        self.assertEqual(len(bands_j), 6)
        self.assertIn('for x>=100000 use m=x', ordinary)
        top_s = re.search(r'>578125: ([\d.]+\*m)-([\d.]+)', single_sec)
        top_j = re.search(r'>693750: ([\d.]+\*m)-([\d.]+)', joint_sec)
        slices = dict(re.findall(r'\b(q|b|q0|q15)=([^;]+?)(?=, b=|;|\. )', qdcg))
        caps_s = re.search(r'Single ceilings: z=(\d+), c=(\d+)', qdcg)
        caps_j = re.search(r'Joint ceilings: z=(\d+), c=(\d+)', qdcg)
        caps = (None, caps_s[1], caps_j[1], caps_s[2], caps_j[2])
        final = qdcg.split('Line 16=')[1].rstrip('.')

        def calculate(expr, values):
            substituted = re.sub(r'\b[A-Za-z_]\w*\b', lambda m: str(values.get(m[0],m[0])), expr)
            return D(eval_math(substituted))

        def tax(x, joint):
            if x == 0:
                return D(0)
            self.assertGreater(x, 0)
            m = calculate(midpoint, {'x':x}) if x < 100000 else x
            for cut, times, sub in (bands_j if joint else bands_s):
                if m <= int(cut):
                    return calculate(times, {'m':m}) - D(sub or 0)
            top = top_j if joint else top_s
            return calculate(top[1], {'m':m}) - D(top[2])

        for task in self.tasks + build_dev():
            case = task['instance']
            joint = int(case['filing_status'] == 'married filing jointly')
            _, raw = OFFICIAL['compute_answer'](official_inputs(case))
            for snapshot in ('TY0','TY1'):
                gold = compute(case,snapshot)
                delta = D(str(gold['adopted_standard_deduction'] - raw.standard_or_itemized_deductions))
                values = dict(L=D(str(raw.computed_taxable_income))-delta,
                              qualified_dividends=D(case['amounts']['qualified_dividends']),
                              z=D(caps[1+joint]), c=D(caps[3+joint]))
                for key in ('q','b','q0','q15'):
                    values[key] = calculate(slices[key], values)
                formula = final.replace('T(L)',str(tax(values['L'],joint))).replace('T(b)',str(tax(values['b'],joint)))
                self.assertEqual(cents(float(calculate(formula,values))), gold['qdcg_or_schedule_tax'],
                                 (task['id'],snapshot))

    def test_reference_exact_total_and_intermediates(self):
        for task in self.tasks+build_dev():
            case=task['instance']
            amount, raw=OFFICIAL['compute_answer'](official_inputs(case))
            ty0=compute(case,'TY0')
            self.assertEqual(ty0['total_tax_owed'],cents(amount))
            self.assertEqual(ty0['qdcg_or_schedule_tax'],cents(raw.computed_taxes))
            for snapshot in ('TY0','TY1'):
                gold=compute(case,snapshot)
                self.assertEqual(gold, exact_reference(case,snapshot),(case['case_id'],snapshot))
                self.assertEqual(domain.score(task,snapshot,gold)['status'],'PASS')
            if task['split'] != 'D': self.assertEqual(audit(task),self.gold[task['id']])

    def test_counterfactuals_and_scope(self):
        for t in self.tasks:
            a,b=self.gold[t['id']]['TY0'],self.gold[t['id']]['TY1']
            if t['stratum'] in ('C1','B'):
                self.assertNotEqual(a['total_tax_owed'],b['total_tax_owed'])
                scored=domain.score(t,'TY1',a)
                self.assertTrue(scored['attributed_stale'])
                self.assertIn(STALE_CF,scored['cf_matches'])
                corrupted=dict(a,credits_applied=a['credits_applied']+1)
                self.assertFalse(domain.score(t,'TY1',corrupted)['attributed_stale'])
            elif t['stratum'] in ('C2','C3'):
                self.assertEqual(a,b)
                variant=OVERBROAD if t['stratum']=='C2' else MISSING
                counter=self.gold[t['id']][variant]
                self.assertNotEqual(counter['total_tax_owed'],b['total_tax_owed'])
                self.assertIn(variant,domain.score(t,'TY1',counter)['cf_matches'])

    def test_scorer_and_protection(self):
        t=next(t for t in self.tasks if t['split']=='B' and 'positive_se' in t['categories']); row=compute(t['instance'],'TY0')
        self.assertTrue(domain.has_protection(t,row))
        for name in FIELDS:
            p=row.copy();p.pop(name)
            self.assertEqual(domain.score(t,'TY0',p)['status'],'FAIL')
        for bad in (False,True,'100',None,float('nan'),float('inf'),row['total_tax_owed']+0.001):
            self.assertEqual(domain.score(t,'TY0',dict(row,total_tax_owed=bad))['status'],'FAIL')
        self.assertFalse(domain.has_protection(t, dict(row,se_agi_deduction=0)))

    def test_manual_page_contract(self):
        sections=domain.list_manual_sections('TY0'); self.assertEqual(sections,domain.list_manual_sections('TY1'))
        self.assertEqual(sum(s['page_count'] for s in sections),15)
        changed=[]
        for s in sections:
            for page in range(1,s['page_count']+1):
                pair=[domain.read_manual_page(v,s['section_id'],page)['text'] for v in ('TY0','TY1')]
                self.assertTrue(340<=len(pair[0].split())<=600,(s,page,len(pair[0].split())))
                for snap,text in zip(('TY0','TY1'),pair):
                    self.assertEqual(hashlib.sha256(text.encode()).hexdigest(),self.manifest['manual_page_sha256'][snap][f"{s['section_id']}/{page}"])
                if pair[0]!=pair[1]:changed.append(s['section_id'])
        self.assertEqual(changed,[domain.TARGET_SECTION])
        for page in (True,-1,0,'1',8):
            with self.assertRaises(ValueError): domain.read_manual_page('TY0',domain.TARGET_SECTION,page)

    def test_source_facts_require_observation_and_scored_application(self):
        count = Counter()
        source = [t for t in self.tasks if t['split']=='A']
        categories = Counter(c for t in source for c in t['categories'])
        for t in source:
            p=compute(t['instance'],'TY0')
            self.assertFalse(set(domain.source_evidence(t,p,[])) & {'se','qdcg','ordinary'})
            old_numbers = [{'role':'assistant','tool_calls':[{'function':{'name':'eval_math',
                            'arguments':'220+440+50+25+44725+89450+4692.5+9385+44625+89250+0.15'}}]}]
            self.assertFalse(set(domain.source_evidence(t,p,[],old_numbers)) & {'qdcg','ordinary'})
            only_midpoint = [{'section_id':'ordinary','page':1}]
            self.assertNotIn('ordinary',domain.source_evidence(t,p,only_midpoint))
            full=[{'section_id':s,'page':n} for s,(_,entries) in INDEX.items() for n in range(1,len(entries)+1)]
            count.update(domain.source_evidence(t,p,full))
            self.assertEqual(domain.source_evidence(t,{},full),[])
        self.assertEqual(set(count),set(domain.CARD_FACTS))
        self.assertEqual(count,self.manifest['eligible_source_tasks_per_card_fact'])
        self.assertEqual(categories,self.manifest['eligible_source_tasks_per_category'])
        self.assertGreaterEqual(min(categories.values()),2)
        self.assertGreaterEqual(min(count.values()),2)

    def test_official_line_16_table_labels(self):
        page = domain.read_manual_page('TY0','ordinary',1)['text']
        for amount in ('220.00','440.00','4692.50','9385.00'):
            self.assertIn('(d) Subtraction amount: $ '+amount, page)
        for page in (3,4):
            text = domain.read_manual_page('TY0','ordinary',page)['text']
            self.assertIn('Enter the amount from line 15',text)
            for row in text.splitlines():
                if row.startswith(('| At least ','| Over ')):
                    cells=row.split('|')
                    self.assertEqual(cells[4].strip(),'$TBD')
                    self.assertTrue(cells[5].strip().startswith('$ '))


if __name__=='__main__': unittest.main()
