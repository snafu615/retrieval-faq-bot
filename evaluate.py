"""Candidate response-selection baseline; never searches the training bank."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import time

def metrics(scores, labels):
    if len(scores) != len(labels) or not scores or not any(labels):
        raise ValueError('Need equal nonempty scores/labels and a relevant candidate')
    # Pessimistic ties prevent positive-first source order inflating results.
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], labels[i], i))
    ranks = [rank for rank, i in enumerate(order, 1) if labels[i]]
    n = len(ranks)
    return {'recall@1': sum(r <= 1 for r in ranks)/n,
            'recall@5': sum(r <= 5 for r in ranks)/n,
            'mrr@10': 1/ranks[0] if ranks[0] <= 10 else 0.,
            'map': sum(i/r for i, r in enumerate(ranks, 1))/n}

def comparison(data, predictions, training_data, baseline_predictions):
    """Aggregate saved predictions; no additional model inference or selection."""
    def key(text):
        return hashlib.sha256(text.encode('utf-8')).hexdigest()
    with training_data.open(encoding='utf-8') as f:
        seen = {key(json.loads(line)['context']) for line in f}
    totals = {name: {'all': {}, 'unseen': {}} for name in ('frozen', 'fine_tuned')}
    count = unseen = 0
    with data.open(encoding='utf-8') as src, predictions.open() as pred, baseline_predictions.open() as base:
        from itertools import zip_longest
        for raw, p, b in zip_longest(src, pred, base):
            if None in (raw, p, b):
                raise ValueError('Prediction count mismatch')
            row, p, b = map(json.loads, (raw, p, b))
            if not row['context_id'] == p['context_id'] == b['context_id']:
                raise ValueError('Prediction group mismatch')
            novel = key(row['context']) not in seen
            count += 1
            unseen += novel
            labels = [c['label'] for c in row['candidates']]
            for name, result in [('frozen', b), ('fine_tuned', p)]:
                values = metrics(result['scores'], labels)
                for scope in (['all', 'unseen'] if novel else ['all']):
                    for metric, value in values.items():
                        totals[name][scope][metric] = totals[name][scope].get(metric, 0.)+value
    result = dict(groups=count, unseen_groups=unseen)
    for scope, n in [('all', count), ('unseen', unseen)]:
        result[scope] = {name: {k:v/n for k,v in scopes[scope].items()} if n else {}
                         for name, scopes in totals.items()}
        result[scope]['absolute_improvement'] = {k:result[scope]['fine_tuned'][k]-v for k,v in result[scope]['frozen'].items()}
    return result

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--model', default='BAAI/bge-small-zh-v1.5')
    p.add_argument('--revision')
    p.add_argument('--device', default='cpu')
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--context-max-length', type=int, default=256)
    p.add_argument('--response-max-length', type=int, default=128)
    p.add_argument('--query-instruction', default='')
    p.add_argument('--limit', type=int, help='Smoke run only; do not report as full benchmark')
    p.add_argument('--training-data', type=Path)
    p.add_argument('--baseline-predictions', type=Path)
    a = p.parse_args()
    if a.batch_size < 1 or (a.limit is not None and a.limit < 1):
        p.error('batch-size and limit must be positive')
    import torch
    import transformers
    from model import Encoder
    torch.manual_seed(42)
    encoder = Encoder(a.model, a.device, a.revision)
    started = time.perf_counter()
    a.output.mkdir(parents=True, exist_ok=True)
    totals, count = {}, 0
    with a.data.open(encoding='utf-8') as source, (a.output / 'predictions.jsonl').open('w', encoding='utf-8') as dest:
        for line in source:
            row = json.loads(line)
            candidates = row['candidates']
            q = encoder.encode([a.query_instruction + row['context']], a.context_max_length, a.batch_size)
            r = encoder.encode([c['response'] for c in candidates], a.response_max_length, a.batch_size)
            scores = (q @ r.T)[0].tolist()
            result = metrics(scores, [c['label'] for c in candidates])
            for key, value in result.items():
                totals[key] = totals.get(key, 0) + value
            dest.write(json.dumps({'context_id': row['context_id'], 'scores': scores, 'metrics': result}) + '\n')
            count += 1
            if a.limit and count >= a.limit:
                break
    if not count:
        raise ValueError('Empty evaluation set')
    digest = hashlib.sha256()
    with a.data.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            digest.update(chunk)
    report = {'metrics': {k: v/count for k, v in totals.items()}, 'contexts': count,
              'config': {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
              'data_sha256': digest.hexdigest(), 'resolved_model_commit': getattr(encoder.model.config, '_commit_hash', None),
              'python': platform.python_version(), 'torch': torch.__version__, 'transformers': transformers.__version__,
              'elapsed_seconds': time.perf_counter() - started,
              'gpu': torch.cuda.get_device_name(encoder.device) if encoder.device.type == 'cuda' else None,
              'peak_gpu_memory_mb': torch.cuda.max_memory_allocated(encoder.device)/2**20 if encoder.device.type == 'cuda' else None,
              'tie_policy': 'negative first', 'pooling': 'normalized CLS', 'truncation': 'left'}
    (a.output / 'metrics.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    if a.training_data and a.baseline_predictions:
        baseline_report = json.loads(a.baseline_predictions.with_name('metrics.json').read_text())
        if baseline_report['data_sha256'] != report['data_sha256']:
            raise ValueError('Frozen baseline used different test data')
        result = comparison(a.data, a.output/'predictions.jsonl', a.training_data, a.baseline_predictions)
        (a.output/'comparison.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))

if __name__ == '__main__':
    main()
