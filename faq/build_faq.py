"""Validate the curated FAQ candidates, build the knowledge base and embed its answers.

The encoder is imported from the project's model.py, so tokenizer settings,
normalized CLS pooling and L2 normalization are identical to benchmark
evaluation. The trained checkpoint is only read; nothing is fine-tuned here.
"""
import argparse
import hashlib
import json
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CATEGORIES = ('shipping', 'returns', 'refunds', 'product', 'payment', 'order',
              'aftersales', 'promotion')
SOURCE = 'ECD/train'


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load_candidates(path):
    rows = [json.loads(line) for line in Path(path).open(encoding='utf-8')]
    if not rows:
        raise ValueError('No candidates')
    ids = [r['group_id'] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate group_id in candidates')
    for r in rows:
        if r['category'] not in CATEGORIES:
            raise ValueError(f"Unknown category {r['category']!r} for {r['group_id']}")
        if not r['positive_response'].strip() or not r['question'].strip():
            raise ValueError(f"Empty text in {r['group_id']}")
    return rows


def verify_against_source(rows, train_path):
    """Every candidate must reproduce its training group exactly."""
    wanted = {r['group_id'] for r in rows}
    found = {}
    with Path(train_path).open(encoding='utf-8') as f:
        for line in f:
            row = json.loads(line)
            if row['context_id'] in wanted:
                found[row['context_id']] = row
                if len(found) == len(wanted):
                    break
    missing = sorted(wanted - set(found))
    if missing:
        raise ValueError(f'Groups not found in training data: {missing}')
    for r in rows:
        row = found[r['group_id']]
        labels = [c['label'] for c in row['candidates']]
        if labels.count(1) != 1:
            raise ValueError(f"{r['group_id']} does not have exactly one positive")
        positive = next(c['response'] for c in row['candidates'] if c['label'] == 1)
        if positive != r['positive_response']:
            raise ValueError(f"{r['group_id']} positive text differs from source")
        if '\n'.join(row['turns']) != r['context']:
            raise ValueError(f"{r['group_id']} context differs from source")
        if row['turns'][-1] != r['question']:
            raise ValueError(f"{r['group_id']} question is not the last source turn")


def build_kb(rows):
    kb = []
    for index, r in enumerate(rows, 1):
        kb.append({'faq_id': f'faq-{index:03d}',
                   'category': r['category'],
                   'question': r['question'],
                   'answer': r['positive_response'],
                   'retrieval_text': r['positive_response'],
                   'source': SOURCE,
                   'source_id': r['group_id']})
    return kb


def token_stats(texts, tokenizer):
    lengths = [len(tokenizer(t, add_special_tokens=True)['input_ids']) for t in texts]
    ordered = sorted(lengths)
    return {'min': min(lengths), 'max': max(lengths),
            'mean': round(statistics.mean(lengths), 2),
            'median': statistics.median(lengths),
            'p95': ordered[int(len(ordered) * .95)],
            'over_128': sum(v > 128 for v in lengths),
            'lengths': lengths}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=ROOT / 'data/processed/full')
    p.add_argument('--candidates', type=Path, default=ROOT / 'faq/faq_candidates.jsonl')
    p.add_argument('--output', type=Path, default=ROOT / 'faq/faq_kb.jsonl')
    p.add_argument('--model', default=str(ROOT / 'results/finetune-full-cluster-242280/best_model'))
    p.add_argument('--tag', default='finetuned')
    p.add_argument('--device', default='cuda')
    p.add_argument('--response-max-length', type=int, default=128)
    p.add_argument('--embedding-output', type=Path, default=ROOT / 'results/faq')
    p.add_argument('--parity-groups', type=int, default=0,
                   help='If >0, compare Encoder scores with an evaluate.py run on this many test groups')
    a = p.parse_args()

    rows = load_candidates(a.candidates)
    verify_against_source(rows, a.data / 'benchmark_train.jsonl')
    kb = build_kb(rows)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in kb),
                        encoding='utf-8', newline='\n')
    print(f'{len(kb)} FAQ entries written to {a.output}')

    import torch
    import transformers
    from model import Encoder
    started = time.perf_counter()
    encoder = Encoder(a.model, a.device)
    lengths = token_stats([r['retrieval_text'] for r in kb], encoder.tokenizer)
    print('answer token stats', {k: v for k, v in lengths.items() if k != 'lengths'})
    embeddings = encoder.encode([r['retrieval_text'] for r in kb], a.response_max_length)
    norms = embeddings.norm(dim=1)
    if not bool(torch.isfinite(embeddings).all()):
        raise RuntimeError('Non-finite answer embeddings')
    if not bool(torch.allclose(norms, torch.ones_like(norms), atol=1e-4)):
        raise RuntimeError(f'Answer embeddings are not unit length: {norms.min()}, {norms.max()}')

    # Reload from disk and re-encode three answers: the saved vectors must reproduce.
    reloaded = Encoder(a.model, a.device)
    probe = [0, len(kb) // 2, len(kb) - 1]
    probe_vectors = reloaded.encode([kb[i]['retrieval_text'] for i in probe], a.response_max_length)
    probe_diff = (probe_vectors - embeddings[probe]).abs().max().item()
    # Batch padding changes GPU reduction order, so reload agreement is ~1e-7, not bitwise.
    if probe_diff > 1e-5:
        raise RuntimeError(f'Re-encoded answers differ: {probe_diff}')

    a.embedding_output.mkdir(parents=True, exist_ok=True)
    digest = sha256(a.output)
    payload = {'faq_ids': [r['faq_id'] for r in kb],
               'embeddings': embeddings,
               'kb_sha256': digest,
               'model': str(a.model),
               'max_length': a.response_max_length,
               'pooling': 'normalized CLS'}
    tensor_path = a.embedding_output / f'faq_embeddings_{a.tag}.pt'
    torch.save(payload, tensor_path)
    meta = {'tag': a.tag, 'kb': str(a.output), 'kb_sha256': digest, 'entries': len(kb),
            'model': str(a.model),
            'model_weights_sha256': sha256(Path(a.model) / 'model.safetensors'),
            'device': a.device,
            'gpu': torch.cuda.get_device_name() if a.device == 'cuda' else None,
            'max_length': a.response_max_length, 'pooling': 'normalized CLS',
            'truncation': encoder.tokenizer.truncation_side,
            'embedding_shape': list(embeddings.shape),
            'embedding_dtype': str(embeddings.dtype),
            'norm_min': round(norms.min().item(), 8), 'norm_max': round(norms.max().item(), 8),
            'reload_probe_max_abs_diff': probe_diff,
            'answer_tokens': {k: v for k, v in lengths.items() if k != 'lengths'},
            'torch': torch.__version__, 'transformers': transformers.__version__,
            'python': platform.python_version(),
            'seconds': round(time.perf_counter() - started, 2)}
    (a.embedding_output / f'faq_embeddings_{a.tag}.json').write_text(
        json.dumps(meta, indent=2), encoding='utf-8')

    if a.parity_groups:
        out = a.embedding_output / f'parity_{a.tag}'
        subprocess.run([sys.executable, 'evaluate.py', '--model', a.model,
                        '--device', a.device, '--data', str(a.data / 'benchmark_test.jsonl'),
                        '--output', str(out), '--limit', str(a.parity_groups),
                        '--batch-size', '32'], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
        worst = 0.
        with (a.data / 'benchmark_test.jsonl').open(encoding='utf-8') as src, \
                (out / 'predictions.jsonl').open() as pred:
            for line, saved in zip(src, pred):
                row, saved = json.loads(line), json.loads(saved)
                q = encoder.encode([row['context']], 256)
                r = encoder.encode([c['response'] for c in row['candidates']], 128)
                direct = (q @ r.T)[0].tolist()
                worst = max(worst, max(abs(x - y) for x, y in zip(direct, saved['scores'])))
        (out / 'parity.json').write_text(json.dumps(
            {'groups': a.parity_groups, 'max_abs_diff': worst,
             'identical_within_1e_5': worst <= 1e-5, 'encoder': a.model}, indent=2),
            encoding='utf-8')
        print(f'parity: {a.parity_groups} groups, max abs diff {worst}')
    print(json.dumps({k: meta[k] for k in ('entries', 'embedding_shape', 'answer_tokens',
                                           'seconds')}, indent=2))


if __name__ == '__main__':
    main()
