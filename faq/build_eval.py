"""Validate the finalized FAQ evaluation set and write its human-readable review.

Checks provenance, split balance, gold coverage of all 38 knowledge-base entries,
and that no query was copied from an ECD training context. The knowledge base and
the earlier proposal in faq_eval_proposed.jsonl are read-only inputs.
"""
import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPACES = re.compile(r'\s+')
FIELDS = ('query_id', 'split', 'kind', 'expect_faq_ids', 'category', 'turns', 'source', 'note')
SPLITS = ('dev', 'test')
KINDS = ('answerable', 'unanswerable')
EXPECTED = {('dev', 'answerable'): 38, ('dev', 'unanswerable'): 10,
            ('test', 'answerable'): 38, ('test', 'unanswerable'): 10}


def read_jsonl(path):
    with Path(path).open(encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def flat(text):
    return SPACES.sub('', text)


def validate(rows, kb, candidates, proposed):
    """Return a list of human-readable problems; empty means the set is usable."""
    problems = []
    ids = {e['faq_id']: e for e in kb}
    questions = {flat(e['question']) for e in kb}
    answers = {flat(e['answer']) for e in kb}
    contexts = {flat(c['context']) for c in candidates}
    proposed_ids = {p['eval_id']: p for p in proposed}
    seen, primary = set(), defaultdict(list)

    for row in rows:
        qid = row.get('query_id', '<missing>')
        missing = [f for f in FIELDS if f not in row]
        if missing:
            problems.append(f'{qid}: missing fields {missing}')
            continue
        if row['split'] not in SPLITS or row['kind'] not in KINDS:
            problems.append(f"{qid}: bad split/kind {row['split']}/{row['kind']}")
        if not isinstance(row['turns'], list) or not row['turns'] \
                or any(not isinstance(t, str) or not t.strip() for t in row['turns']):
            problems.append(f'{qid}: turns must be a nonempty list of nonempty strings')
        if not row['note'].strip() or not row['source'].strip():
            problems.append(f'{qid}: source and note are required for provenance')
        if qid in seen:
            problems.append(f'{qid}: duplicate query_id')
        seen.add(qid)

        if row['kind'] == 'answerable':
            if not row['expect_faq_ids']:
                problems.append(f'{qid}: answerable query without expect_faq_ids')
            unknown = [f for f in row['expect_faq_ids'] if f not in ids]
            if unknown:
                problems.append(f'{qid}: unknown FAQ ids {unknown}')
            elif row['category'] != ids[row['expect_faq_ids'][0]]['category']:
                problems.append(f"{qid}: category {row['category']} disagrees with the primary target "
                                f"{ids[row['expect_faq_ids'][0]]['category']}")
            else:
                primary[row['expect_faq_ids'][0]].append(row['split'])
        else:
            if row['expect_faq_ids'] or row['category'] is not None:
                problems.append(f'{qid}: unanswerable query must have empty gold and null category')

        query = flat('\n'.join(row['turns']))
        if not query:
            problems.append(f'{qid}: empty query text')
        for label, pool in (('knowledge-base question', questions), ('training context', contexts),
                            ('knowledge-base answer', answers)):
            for text in pool:
                if query == text or query in text or text in query:
                    problems.append(f'{qid}: query overlaps a {label} (copied from ECD?)')
                    break

        reference = row['source'].split(':')[1].split()[0] if ':' in row['source'] else None
        if reference:
            item = proposed_ids.get(reference)
            if item is None:
                problems.append(f"{qid}: source references unknown {reference}")
            elif item['kind'] == 'no_answer' and row['kind'] != 'unanswerable':
                problems.append(f'{qid}: source {reference} was unanswerable')
            elif item['kind'] == 'answerable' and item['expect_faq_id'] not in row['expect_faq_ids']:
                problems.append(f"{qid}: source {reference} targeted {item['expect_faq_id']}")

    counts = Counter((r['split'], r['kind']) for r in rows)
    for key, want in EXPECTED.items():
        if counts[key] != want:
            problems.append(f'{key[0]}/{key[1]}: {counts[key]} items, expected {want}')
    for faq_id, splits in sorted(primary.items()):
        if sorted(splits) != ['dev', 'test']:
            problems.append(f'{faq_id}: covered by splits {splits}, expected one dev and one test query')
    uncovered = sorted(set(ids) - set(primary))
    if uncovered:
        problems.append(f'FAQ entries without a primary query: {uncovered}')
    duplicates = [q for q, n in Counter(flat('\n'.join(r['turns'])) for r in rows).items() if n > 1]
    if duplicates:
        problems.append(f'duplicate query texts: {duplicates}')
    return problems


def review_document(rows, kb, problems):
    ids = {e['faq_id']: e for e in kb}
    counts = Counter((r['split'], r['kind']) for r in rows)
    gold_sizes = Counter(len(r['expect_faq_ids']) for r in rows if r['kind'] == 'answerable')
    by_category = defaultdict(list)
    for row in rows:
        by_category[row['category'] or 'unanswerable'].append(row)

    lines = ['# FAQ evaluation review (December 8, 2026)', '',
             'Generated by `python faq/build_eval.py`; edit `faq/faq_eval.jsonl` and regenerate.',
             'Queries are authored customer messages. None is copied from an ECD training context,',
             'and the validator rejects any query that overlaps a source context, question or answer.',
             '',
             '| Split | Answerable | Unanswerable | Total |', '|---|---:|---:|---:|']
    for split in SPLITS:
        lines.append(f"| {split} | {counts[(split, 'answerable')]} | {counts[(split, 'unanswerable')]} "
                     f"| {counts[(split, 'answerable')] + counts[(split, 'unanswerable')]} |")
    lines += ['', f'Knowledge-base entries: {len(kb)}. Each entry is the primary target of exactly one',
              'development and one held-out query.', '',
              'Gold-set sizes among answerable queries:', '',
              '| Accepted FAQ ids | Queries |', '|---:|---:|']
    lines += [f'| {size} | {gold_sizes[size]} |' for size in sorted(gold_sizes)]
    lines += ['', 'Multiple accepted ids are used where two entries answer the same customer',
              'question interchangeably, so an equivalent answer is not scored as wrong.', '']

    order = ['shipping', 'returns', 'refunds', 'product', 'payment', 'order',
             'aftersales', 'promotion', 'unanswerable']
    for category in order:
        items = by_category.get(category)
        if not items:
            continue
        lines += [f'## {category}', '',
                  '| Query | Split | Kind | Turns | Accepted FAQ ids | Source |',
                  '|---|---|---|---|---|---|']
        for row in items:
            turns = ' ⏎ '.join(row['turns'])
            gold = ', '.join(row['expect_faq_ids']) or '—'
            lines.append(f"| {row['query_id']} | {row['split']} | {row['kind']} | {turns} | {gold} "
                         f"| {row['source']} |")
        lines.append('')
        if category != 'unanswerable':
            lines += ['| FAQ | Answer (verbatim, from the knowledge base) |', '|---|---|']
            covered = sorted({f for row in items for f in row['expect_faq_ids']})
            lines += [f'| {faq_id} | {ids[faq_id]["answer"]} |' for faq_id in covered]
            lines.append('')

    lines += ['## Validation', '']
    if problems:
        lines += [f'- {p}' for p in problems]
    else:
        lines.append('No problems found.')
    lines.append('')
    return '\n'.join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--eval', type=Path, default=ROOT / 'faq/faq_eval.jsonl')
    p.add_argument('--kb', type=Path, default=ROOT / 'faq/faq_kb.jsonl')
    p.add_argument('--candidates', type=Path, default=ROOT / 'faq/faq_candidates.jsonl')
    p.add_argument('--proposed', type=Path, default=ROOT / 'faq/faq_eval_proposed.jsonl')
    p.add_argument('--output', type=Path, default=ROOT / 'faq/faq_eval_review.md')
    a = p.parse_args()

    rows = read_jsonl(a.eval)
    kb = read_jsonl(a.kb)
    problems = validate(rows, kb, read_jsonl(a.candidates), read_jsonl(a.proposed))
    document = review_document(rows, kb, problems)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(document, encoding='utf-8', newline='\n')
    summary = {'items': len(rows), 'kb_entries': len(kb),
               'counts': {f'{s}/{k}': n for (s, k), n in sorted(Counter(
                   (r['split'], r['kind']) for r in rows).items())},
               'multi_gold_items': sum(len(r['expect_faq_ids']) > 1 for r in rows),
               'problems': problems}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if problems:
        raise SystemExit(f'{len(problems)} validation problems; see {a.output}')


if __name__ == '__main__':
    main()
