"""Evaluate the frozen and fine-tuned encoders as FAQ retrieval engines.

Both models see the same 38-entry knowledge base and the same 96 queries. The
abstention threshold is calibrated on the development split alone, with a rule that
is fixed before any held-out query is scored, and is then applied unchanged to the
test split. Similarities are raw cosine values; they are never reported as
probabilities or confidence percentages.

This is a small, manually curated supplementary evaluation. It is not the official
ECD benchmark, and the benchmark results in results/finetune-full-cluster-242280
are untouched by this script.
"""
import argparse
import json
import platform
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'faq'))

from retrieval import (CONTEXT_MAX_LENGTH, MODELS, POOLING, RESPONSE_MAX_LENGTH,  # noqa: E402
                       FAQRetriever, rank, serialize_context, sha256)

POSITIVE_QUANTILE = 0.05   # worst 5% of answerable top similarities
NEGATIVE_QUANTILE = 0.95   # best 5% of unanswerable top similarities
CALIBRATION_RULE = ('midpoint of the 5th percentile of answerable top similarities and the '
                    '95th percentile of unanswerable top similarities, computed on the '
                    'development split only')
CATEGORY_ORDER = ('shipping', 'returns', 'refunds', 'product', 'payment', 'order',
                  'aftersales', 'promotion')
METRICS = ('top1_accuracy', 'mrr', 'recall@5', 'coverage', 'top1_accuracy_answered',
           'no_answer_precision', 'no_answer_recall', 'no_answer_f1')


def read_jsonl(path):
    with Path(path).open(encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def mean(values):
    return round(sum(values) / len(values), 6) if values else None


def calibrate(rows, top):
    """Fix the abstention threshold from the development split alone."""
    dev = [(r, float(t)) for r, t in zip(rows, top) if r['split'] == 'dev']
    positive = [t for r, t in dev if r['kind'] == 'answerable']
    negative = [t for r, t in dev if r['kind'] == 'unanswerable']
    if len(positive) != 38 or len(negative) != 10:
        raise ValueError(f'development split must hold 38 answerable and 10 unanswerable queries, '
                         f'found {len(positive)} and {len(negative)}')
    lower = float(np.quantile(positive, POSITIVE_QUANTILE))
    upper = float(np.quantile(negative, NEGATIVE_QUANTILE))
    return {'rule': CALIBRATION_RULE, 'split': 'dev', 'dev_queries': len(dev),
            'answerable_quantile': POSITIVE_QUANTILE, 'unanswerable_quantile': NEGATIVE_QUANTILE,
            'answerable_low': round(lower, 6), 'unanswerable_high': round(upper, 6),
            'threshold': round((lower + upper) / 2, 6),
            'answerable_range': [round(min(positive), 6), round(max(positive), 6)],
            'unanswerable_range': [round(min(negative), 6), round(max(negative), 6)]}


def score_rows(rows, entries, scores, threshold, top_k):
    """One record per query: the rank of the best accepted entry and the abstention decision."""
    index_of = {e['faq_id']: position for position, e in enumerate(entries)}
    records = []
    for i, row in enumerate(rows):
        gold = {index_of[faq_id] for faq_id in row['expect_faq_ids']}
        order = rank(scores[i], gold)
        best = int(order[0])
        top = float(scores[i][best])
        record = {'query_id': row['query_id'], 'split': row['split'], 'kind': row['kind'],
                  'category': row['category'], 'turns': row['turns'],
                  'expect_faq_ids': row['expect_faq_ids'],
                  'top_faq_id': entries[best]['faq_id'], 'top_similarity': round(top, 6),
                  'abstained': bool(top < threshold),
                  'top_k': [{'faq_id': entries[j]['faq_id'],
                             'similarity': round(float(scores[i][j]), 6),
                             'accepted': j in gold} for j in order[:top_k]]}
        record['gold_rank'] = (min(k for k, j in enumerate(order, 1) if j in gold)
                               if gold else None)
        records.append(record)
    return records


def summarize(records):
    """Answerable retrieval quality and unanswerable abstention, kept apart."""
    answerable = [r for r in records if r['kind'] == 'answerable']
    unanswerable = [r for r in records if r['kind'] == 'unanswerable']
    answered = [r for r in answerable if not r['abstained']]
    # Positive class of the no-answer decision is "the system abstains".
    correct = sum(r['abstained'] for r in unanswerable)
    wrong = sum(r['abstained'] for r in answerable)
    precision = round(correct / (correct + wrong), 6) if correct + wrong else None
    recall = round(correct / len(unanswerable), 6) if unanswerable else None
    if precision is None or recall is None:
        f1 = None
    elif precision + recall:
        f1 = round(2 * precision * recall / (precision + recall), 6)
    else:
        f1 = 0.
    return {'answerable_queries': len(answerable),
            'top1_accuracy': mean([r['gold_rank'] == 1 for r in answerable]),
            'mrr': mean([1 / r['gold_rank'] for r in answerable]),
            'recall@5': mean([r['gold_rank'] <= 5 for r in answerable]),
            'answered': len(answered),
            'coverage': mean([not r['abstained'] for r in answerable]),
            'top1_accuracy_answered': mean([r['gold_rank'] == 1 for r in answered]),
            'unanswerable_queries': len(unanswerable),
            'abstained_correctly': correct, 'answered_wrongly': wrong,
            'no_answer_precision': precision, 'no_answer_recall': recall, 'no_answer_f1': f1}


def by_category(records):
    groups = defaultdict(list)
    for record in records:
        if record['kind'] == 'answerable':
            groups[record['category']].append(record)
    ordered = [c for c in CATEGORY_ORDER if c in groups] + sorted(set(groups) - set(CATEGORY_ORDER))
    return {category: {'queries': len(groups[category]),
                       'top1_accuracy': mean([r['gold_rank'] == 1 for r in groups[category]]),
                       'mrr': mean([1 / r['gold_rank'] for r in groups[category]]),
                       'recall@5': mean([r['gold_rank'] <= 5 for r in groups[category]]),
                       'abstained': sum(r['abstained'] for r in groups[category])}
            for category in ordered}


def examples(records, entries, split, limit=6):
    """Representative held-out successes, failures and the closest unanswerable queries."""
    by_id = {e['faq_id']: e for e in entries}
    held = [r for r in records if r['split'] == split]

    def card(record):
        entry = by_id[record['top_faq_id']]
        return {'query_id': record['query_id'], 'turns': record['turns'],
                'expect_faq_ids': record['expect_faq_ids'], 'gold_rank': record['gold_rank'],
                'retrieved_faq_id': record['top_faq_id'], 'similarity': record['top_similarity'],
                'abstained': record['abstained'], 'retrieved_category': entry['category'],
                'retrieved_answer': entry['answer'],
                'accepted_answers': [by_id[f]['answer'] for f in record['expect_faq_ids']]}

    answerable = [r for r in held if r['kind'] == 'answerable']
    successes = sorted((r for r in answerable if r['gold_rank'] == 1),
                       key=lambda r: -r['top_similarity'])
    failures = sorted((r for r in answerable if r['gold_rank'] != 1),
                      key=lambda r: (-r['gold_rank'], -r['top_similarity']))
    closest = sorted((r for r in held if r['kind'] == 'unanswerable'),
                     key=lambda r: -r['top_similarity'])
    return {'split': split, 'limit': limit, 'failure_count': len(failures),
            'successes': [card(r) for r in successes[:limit]],
            'failures': [card(r) for r in failures[:limit]],
            'unanswerable_closest': [card(r) for r in closest[:limit]]}


def compare(output, kb_sha256, eval_sha256):
    """Write the frozen/fine-tuned comparison once both runs exist."""
    reports = {}
    for tag in ('frozen', 'finetuned'):
        path = output / tag / 'metrics.json'
        if not path.exists():
            return None
        report = json.loads(path.read_text(encoding='utf-8'))
        if report['kb_sha256'] != kb_sha256 or report['eval_sha256'] != eval_sha256:
            raise ValueError(f'{tag} was evaluated on different data; rerun both encoders')
        reports[tag] = report
    result = {'kb_entries': reports['frozen']['kb_entries'], 'queries': reports['frozen']['queries'],
              'kb_sha256': kb_sha256, 'eval_sha256': eval_sha256,
              'threshold': {tag: reports[tag]['abstention']['threshold'] for tag in reports},
              'threshold_note': 'calibrated per encoder on the FAQ development split only',
              'splits': {}}
    for split in ('dev', 'test'):
        block = {}
        for metric in METRICS:
            frozen = reports['frozen']['splits'][split][metric]
            tuned = reports['finetuned']['splits'][split][metric]
            block[metric] = {'frozen': frozen, 'fine_tuned': tuned,
                             'absolute_improvement': (round(tuned - frozen, 6)
                                                      if None not in (frozen, tuned) else None)}
        result['splits'][split] = block
    result['test_by_category'] = {}
    categories = reports['finetuned']['by_category']['test']
    for category in categories:
        block = {'queries': categories[category]['queries']}
        for metric in ('top1_accuracy', 'mrr', 'recall@5'):
            block[metric] = {'frozen': reports['frozen']['by_category']['test'][category][metric],
                             'fine_tuned': categories[category][metric]}
        result['test_by_category'][category] = block
    (output / 'comparison.json').write_text(json.dumps(result, indent=2, ensure_ascii=False),
                                            encoding='utf-8')
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tag', choices=sorted(MODELS), default='finetuned')
    p.add_argument('--model', help='Checkpoint directory overriding the one registered for --tag')
    p.add_argument('--device', default='cpu')
    p.add_argument('--kb', type=Path, default=ROOT / 'faq/faq_kb.jsonl')
    p.add_argument('--eval', type=Path, default=ROOT / 'faq/faq_eval.jsonl')
    p.add_argument('--cache', type=Path, help='Embedding cache, default results/faq/faq_embeddings_<tag>.pt')
    p.add_argument('--output', type=Path, default=ROOT / 'results/faq/retrieval-eval')
    p.add_argument('--context-max-length', type=int, default=CONTEXT_MAX_LENGTH)
    p.add_argument('--response-max-length', type=int, default=RESPONSE_MAX_LENGTH)
    p.add_argument('--top-k', type=int, default=5)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--rebuild', action='store_true', help='Re-encode the answers instead of using the cache')
    a = p.parse_args()
    if a.top_k < 1 or a.batch_size < 1:
        p.error('--top-k and --batch-size must be positive')
    import torch
    import transformers
    started = time.perf_counter()
    rows, entries = read_jsonl(a.eval), read_jsonl(a.kb)
    retriever = FAQRetriever(model=a.model or MODELS[a.tag], device=a.device, kb_path=a.kb,
                             tag=a.tag, cache_path=a.cache, context_max_length=a.context_max_length,
                             response_max_length=a.response_max_length, batch_size=a.batch_size,
                             rebuild=a.rebuild)
    scores = retriever.similarity(retriever.encode_contexts([serialize_context(r['turns']) for r in rows]))
    calibration = calibrate(rows, scores.max(axis=1))
    records = score_rows(rows, entries, scores, calibration['threshold'], a.top_k)

    out = a.output / a.tag
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'predictions.jsonl').open('w', encoding='utf-8', newline='\n') as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + '\n')
    weights = Path(retriever.model) / 'model.safetensors'
    report = {'tag': a.tag, 'splits': {}, 'by_category': {}, 'abstention': calibration,
              'queries': len(rows), 'kb_entries': len(entries),
              'config': {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
              'kb_sha256': retriever.kb_sha256, 'eval_sha256': sha256(a.eval),
              'model': retriever.model,
              'model_weights_sha256': sha256(weights) if weights.exists() else None,
              'cache': str(retriever.cache_path), 'answer_matrix': list(retriever.matrix.shape),
              'answer_norm_max_drift': round(retriever.norm_drift, 9),
              'pooling': POOLING, 'truncation': retriever.encoder.tokenizer.truncation_side,
              'tie_policy': 'non-gold first',
              'similarity_scale': 'raw cosine in [-1, 1]; not a calibrated probability',
              'python': platform.python_version(), 'torch': torch.__version__,
              'transformers': transformers.__version__,
              'elapsed_seconds': round(time.perf_counter() - started, 2),
              'gpu': torch.cuda.get_device_name(retriever.encoder.device)
              if retriever.encoder.device.type == 'cuda' else None}
    for split in ('dev', 'test'):
        held = [r for r in records if r['split'] == split]
        report['splits'][split] = summarize(held)
        report['by_category'][split] = by_category(held)
    (out / 'metrics.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    (out / 'examples.json').write_text(json.dumps(examples(records, entries, 'test'),
                                                  indent=2, ensure_ascii=False), encoding='utf-8')
    comparison = compare(a.output, report['kb_sha256'], report['eval_sha256'])
    print(json.dumps({'tag': a.tag, 'threshold': calibration['threshold'],
                      'dev': report['splits']['dev'], 'test': report['splits']['test'],
                      'comparison': bool(comparison),
                      'elapsed_seconds': report['elapsed_seconds']}, indent=2))


if __name__ == '__main__':
    main()
