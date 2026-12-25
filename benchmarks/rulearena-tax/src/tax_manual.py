"""Versioned page index into RuleArena tax/prompt.py at the pinned commit."""
from functools import lru_cache
from tax_solver import UPSTREAM

# One-based inclusive lines. Named sections retain original form or schedule
# ordering within each page. Form placeholders are neutral blank-form fields.
INDEX = {
    'income': ('Form 1040 income and Schedule 1 income adjustments', [[(2, 66), (302, 355)]]),
    'deduction': ('Form 1040 line 12 standard deduction', [[(67, 114)]]),
    # The upstream textual version explicitly labels (c) as the product and
    # (d) as the subtraction. The separate high-income prose variant labels
    # the income "rounded", so retain the upstream high-income table headers.
    'ordinary': ('Line 16 tax tables and computation worksheets', [
        [(518, 536)], [(537, 548)], [(160, 180)], [(117, 120), (160, 161), (181, 205)]]),
    'preferential': ('Qualified Dividends and Capital Gain Tax Worksheet', [[(206, 259)]]),
    'settlement': ('Tax, credits and payments including Schedules 2 and 3', [[(260, 301), (356, 400)]]),
    'business': ('Schedules C and SE business profit and self-employment tax', [[(945, 993)]]),
    'itemized': ('Schedule A itemized deductions', [[(54, 65), (107, 114), (879, 941)]]),
    'dependents': ('Schedule 8812 child and dependent credits', [[(1001, 1061)], [(1062, 1117)], [(1118, 1172)]]),
    'education': ('Form 8863 education credits', [[(781, 828)], [(829, 839), (843, 875)]]),
}
TARGET_SECTION = 'deduction'
WORKSHEET_NOTE = """Panel guide (L = worksheet line). Allocate unrounded dollars.
L1 is Form 1040 line 15 and includes eligible dividends and gains (L4).
L4 = L2 + L3
L5 = max(0, L1-L4)
L5 is the ordinary base, already excluding L4. L6 is the 0% ceiling.
L9 = max(0, min(L1,L6)-L5)
L10 = min(L1,L4)
L12 = L10-L9
L13 is the 15% ceiling.
L18 = 0.15 * min(L12, max(0, min(L1,L13)-(L5+L9)))
L21 taxes the 20% slice. L22 is ordinary tax on L5 alone. L24 is ordinary tax on L1. Each positive lookup below $100,000 uses its midpoint: 50*floor(amount/50)+25.
L23 = L22 + L18 + L21
L25 = min(L23,L24)
Both candidates are complete tax amounts. Copy the lower one to Form 1040 line 16. When all dividends and gains qualify for 0%, L23 equals the full ordinary tax on L5."""


@lru_cache(maxsize=1)
def _lines():
    return (UPSTREAM / 'prompt.py').read_text(encoding='utf-8').splitlines()


def list_manual_sections(snapshot):
    if snapshot not in ('TY0', 'TY1'):
        raise ValueError(snapshot)
    return [dict(section_id=i, title=title, page_count=len(pages)) for i, (title, pages) in INDEX.items()]


def read_manual_page(snapshot, section_id, page):
    if snapshot not in ('TY0', 'TY1') or section_id not in INDEX:
        raise ValueError('Unknown manual or section')
    title, pages = INDEX[section_id]
    if type(page) is not int or not 1 <= page <= len(pages):
        raise ValueError('Page is outside this section')
    raw = '\n\n'.join('\n'.join(_lines()[start-1:end]).strip() for start, end in pages[page-1])
    if section_id == 'preferential':
        raw = raw.replace('#### Qualified Dividends and Capital Gain Tax Worksheet—Line 16',
                          '#### Qualified Dividends and Capital Gain Tax Worksheet—Line 16\n\n' + WORKSHEET_NOTE, 1)
    if section_id == 'ordinary' and page in (3, 4):
        # Printed high-income rows have the subtraction constant in (c)
        # and a blank in (d). Transpose those two cells to match the original
        # header "Enter the amount from line 15" and the official solver.
        lines = raw.splitlines()
        for i, line in enumerate(lines):
            if line.startswith(('| At least ', '| Over ')):
                cells = line.split('|')
                assert len(cells) == 8 and cells[4].strip().startswith('$ ') and cells[5].strip() == '$TBD'
                cells[4], cells[5] = cells[5], cells[4]
                lines[i] = '|'.join(cells)
        raw = '\n'.join(lines)
    if snapshot == 'TY1' and section_id == TARGET_SECTION:
        old = '* Single or Married filing separately, $13,850'
        assert raw.count(old) == 1
        # Only Single filers with no age/blindness box receive the experimental change.
        raw = raw.replace(old, '* Single, $15,450\n* Married filing separately, $13,850')
    return dict(section_id=section_id, page=page, title=title, text=raw)
