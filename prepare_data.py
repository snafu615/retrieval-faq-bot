"""Normalize ECD TSV using SQLite so full-corpus grouping fits in memory."""
import argparse
from contextlib import closing
from collections import Counter
import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile

def dump(f, row):
    f.write(json.dumps(row, ensure_ascii=False) + '\n')

def export_benchmark(raw, output, compact):
    """Preserve source occurrence boundaries, including repeated context text."""
    counts = {}
    for split, size in [('train', 2), ('valid', 2), ('test', 10)]:
        count = 0
        with (raw/split).open(encoding='utf-8-sig') as source, (output/f'benchmark_{split}.jsonl').open('w', encoding='utf-8') as dest:
            block = []
            for line in source:
                cells = line.rstrip('\r\n').split('\t')
                texts = [c.strip() for c in cells[1:]]
                if compact:
                    texts = [''.join(c.split()) for c in texts]
                block.append((int(cells[0]), texts[:-1], texts[-1]))
                if len(block) == size:
                    if [r[0] for r in block] != [1] + [0]*(size-1) or any(r[1] != block[0][1] for r in block):
                        raise ValueError(f'{split}: source block {count} violates expected candidate protocol')
                    dump(dest, {'context_id': f'{split}-{count:07d}', 'turns': block[0][1],
                                'context': '\n'.join(block[0][1]),
                                'candidates': [{'label': label, 'response': response} for label, _, response in block]})
                    count += 1
                    block = []
            if block:
                raise ValueError(f'{split}: incomplete candidate block')
        counts[split] = count
    return counts

def prepare(raw, output, compact=False):
    output.mkdir(parents=True, exist_ok=True)
    report = {'compact_word_spaces': compact, 'splits': {}}
    with tempfile.TemporaryDirectory() as temp, closing(sqlite3.connect(str(Path(temp) / 'audit.sqlite'))) as db:
        db.executescript('CREATE TABLE pairs(split TEXT, cid TEXT, turns TEXT, response TEXT, label INT); CREATE INDEX idx ON pairs(split,cid);')
        for split in ('train', 'valid', 'test'):
            source = raw / split
            digest = hashlib.sha256()
            count = 0
            with source.open('rb') as f:
                for number, line in enumerate(f, 1):
                    digest.update(line)
                    cells = line.decode('utf-8-sig').rstrip('\r\n').split('\t')
                    if len(cells) < 3 or cells[0] not in ('0', '1') or any(not c.strip() for c in cells[1:]):
                        raise ValueError(f'{source}:{number}: invalid label or empty text')
                    texts = [c.strip() for c in cells[1:]]
                    if compact:
                        texts = [''.join(c.split()) for c in texts]
                    turns = json.dumps(texts[:-1], ensure_ascii=False)
                    cid = hashlib.sha256(turns.encode()).hexdigest()
                    db.execute('INSERT INTO pairs VALUES (?,?,?,?,?)', (split, cid, turns, texts[-1], int(cells[0])))
                    count += 1
            db.commit()
            stats = {'rows': count, 'sha256': digest.hexdigest(), 'contexts': 0, 'triples': 0,
                     'candidate_counts': Counter(), 'positive_counts': Counter(), 'contradictory_responses': 0}
            with (output / f'{split}.jsonl').open('w', encoding='utf-8') as f:
                triples_file = (output / 'train_triples.jsonl').open('w', encoding='utf-8') if split == 'train' else None
                try:
                    for (cid,) in db.execute('SELECT DISTINCT cid FROM pairs WHERE split=? ORDER BY cid', (split,)):
                        rows = db.execute('SELECT turns,response,label FROM pairs WHERE split=? AND cid=? ORDER BY rowid', (split, cid)).fetchall()
                        turns = json.loads(rows[0][0])
                        positives = {r for _, r, label in rows if label == 1}
                        negatives = {r for _, r, label in rows if label == 0}
                        if not positives:
                            raise ValueError(f'{split} context {cid} has no positive')
                        stats['contexts'] += 1
                        stats['candidate_counts'][len(rows)] += 1
                        stats['positive_counts'][sum(label for _, _, label in rows)] += 1
                        stats['contradictory_responses'] += len(positives & negatives)
                        context = '\n'.join(turns)
                        dump(f, {'context_id': cid, 'turns': turns, 'context': context,
                                 'candidates': [{'response': r, 'label': label} for _, r, label in rows]})
                        if triples_file:
                            for pos in sorted(positives):
                                for neg in sorted(negatives - positives):
                                    dump(triples_file, {'context_id': cid, 'context': context,
                                          'positive_response': pos, 'negative_response': neg})
                                    stats['triples'] += 1
                finally:
                    if triples_file:
                        triples_file.close()
            stats['duplicate_rows'] = count - db.execute('SELECT COUNT(*) FROM (SELECT DISTINCT cid,response,label FROM pairs WHERE split=?)', (split,)).fetchone()[0]
            report['splits'][split] = stats
        report['overlap'] = {}
        for left, right in [('train', 'valid'), ('train', 'test'), ('valid', 'test')]:
            report['overlap'][f'{left}/{right}'] = {
                'contexts': db.execute('SELECT COUNT(*) FROM (SELECT cid FROM pairs WHERE split=? INTERSECT SELECT cid FROM pairs WHERE split=?)', (left, right)).fetchone()[0],
                'responses': db.execute('SELECT COUNT(*) FROM (SELECT response FROM pairs WHERE split=? INTERSECT SELECT response FROM pairs WHERE split=?)', (left, right)).fetchone()[0]}
        with (output / 'responses.jsonl').open('w', encoding='utf-8') as f:
            for (text,) in db.execute("SELECT DISTINCT response FROM pairs WHERE split='train' AND label=1 ORDER BY response"):
                dump(f, {'response_id': hashlib.sha256(text.encode()).hexdigest(), 'text': text, 'source': 'ECD/train'})
        db.close()
    (output / 'audit.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    return report

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--compact-word-spaces', action='store_true', help='Remove segmentation spaces; changes text, so keep fixed across experiments.')
    a = p.parse_args()
    report = prepare(a.raw, a.output, a.compact_word_spaces)
    report['benchmark_blocks'] = export_benchmark(a.raw, a.output, a.compact_word_spaces)
    (a.output/'audit.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report['benchmark_blocks']))
