"""Full-encoder ECD training; validation-only checkpoint selection."""
import argparse
import hashlib
import json
import math
import platform
import random
import time
import subprocess
import sys
from pathlib import Path

import torch
import transformers
from transformers import get_linear_schedule_with_warmup
from model import Encoder
from evaluate import metrics

REVISION = '7999e1d3359715c523056ef9478215996d62a620'

def rows(path):
    with Path(path).open(encoding='utf-8') as f:
        for line in f:
            yield json.loads(line)

def fingerprint(*parts):
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False).encode()).hexdigest()

def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')

def sample_training(path, size, seed):
    positives, contexts = set(), set()
    for row in rows(path):
        q = row['context']
        contexts.add(fingerprint(q))
        for c in row['candidates']:
            if c['label'] == 1:
                positives.add(fingerprint(q, c['response']))
    rng = random.Random(seed)
    sample, seen = [], set()
    counts = dict(original=0, duplicate=0, conflicting_negative=0, eligible=0)
    for row in rows(path):
        q = row['context']
        cs = row['candidates']
        if len(cs) != 2 or [c['label'] for c in cs] != [1, 0]:
            raise ValueError('Training requires original two-candidate groups')
        counts['original'] += 1
        pos, neg = [c['response'] for c in cs]
        if fingerprint(q, neg) in positives:
            counts['conflicting_negative'] += 1
            continue
        key = fingerprint(q, pos, neg)
        if key in seen:
            counts['duplicate'] += 1
            continue
        seen.add(key)
        counts['eligible'] += 1
        item = dict(group_id=row['context_id'], context=q, positive=pos, negative=neg)
        if size is None or len(sample) < size:
            sample.append(item)
        else:
            j = rng.randrange(counts['eligible'])
            if j < size:
                sample[j] = item
    if size is not None and len(sample) != size:
        raise ValueError('Requested sample larger than eligible corpus')
    return sample, contexts, counts

@torch.inference_mode()
def validate(encoder, path, contexts, margin):
    encoder.model.eval()
    totals, unseen = {}, {}
    count = novel = 0
    for row in rows(path):
        q = encoder.encode([row['context']], 256)
        scores = (q @ encoder.encode([c['response'] for c in row['candidates']], 128).T)[0].tolist()
        labels = [c['label'] for c in row['candidates']]
        if labels != [1, 0]:
            raise ValueError('Validation requires original two-candidate groups')
        pos, neg = scores
        gap = pos-neg
        values = metrics(scores, labels) | {'ranking_loss': max(0., margin-gap),
            'positive_similarity': pos, 'negative_similarity': neg, 'gap': gap,
            'margin_satisfied': float(gap >= margin)}
        for key, value in values.items():
            totals[key] = totals.get(key, 0.) + value
        count += 1
        if fingerprint(row['context']) not in contexts:
            novel += 1
            for key, value in values.items():
                unseen[key] = unseen.get(key, 0.) + value
    if not count:
        raise ValueError('Empty validation data')
    return {'groups': count, 'all': {k:v/count for k,v in totals.items()},
            'unseen_groups': novel, 'unseen': {k:v/novel for k,v in unseen.items()} if novel else {}}

def plot_history(history, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(9, 3))
    epochs = [r['epoch'] for r in history]
    axes[0].plot(epochs, [r['train_loss'] for r in history], 'o-', label='train')
    axes[0].plot(epochs, [r['validation']['all']['ranking_loss'] for r in history], 'o-', label='validation')
    axes[0].set_ylabel('Margin ranking loss')
    axes[1].plot(epochs, [r['validation']['all']['recall@1'] for r in history], 'o-', label='validation R@1')
    axes[1].plot(epochs, [r['validation']['unseen']['recall@1'] for r in history], 'o-', label='unseen R@1')
    for ax in axes:
        ax.set_xlabel('Epoch')
        ax.legend()
    fig.tight_layout()
    fig.savefig(output/'curves.png', dpi=150)
    plt.close(fig)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=Path('data/processed/full'))
    p.add_argument('--model', default='BAAI/bge-small-zh-v1.5', help='Pinned original checkpoint ID or staged local directory')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--subset-size', type=int, default=5000)
    p.add_argument('--full', action='store_true', help='Use all eligible original training triples')
    p.add_argument('--final-test', action='store_true', help='Evaluate best model once after training')
    p.add_argument('--epochs', type=int, default=3)
    p.add_argument('--learning-rate', type=float, default=1e-5)
    p.add_argument('--margin', type=float, default=.2)
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--accumulation', type=int, default=8)
    p.add_argument('--seed', type=int, default=42)
    a = p.parse_args()
    if min(a.subset_size, a.epochs, a.batch_size, a.accumulation) < 1:
        p.error('Sizes, epochs and accumulation must be positive')
    if a.output.exists():
        p.error('Use a fresh output directory to avoid mixing runs')
    a.output.mkdir(parents=True)
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.cuda.manual_seed_all(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    run_started = time.perf_counter()
    sample, contexts, counts = sample_training(a.data/'benchmark_train.jsonl', None if a.full else a.subset_size, a.seed)
    with (a.output/'sample.jsonl').open('w', encoding='utf-8') as f:
        for item in sample:
            f.write(json.dumps(item, ensure_ascii=False)+'\n')
    encoder = Encoder(a.model, 'cuda', REVISION)
    model = encoder.model
    unused = []
    for name, param in model.named_parameters():
        if name.startswith('pooler.'):
            param.requires_grad_(False)
            unused.append(name)
    parameters = [v for v in model.parameters() if v.requires_grad]
    config = {k:str(v) if isinstance(v, Path) else v for k,v in vars(a).items()}
    config.update(revision=REVISION, examples_used=len(sample), counts=counts, total_parameters=sum(v.numel() for v in model.parameters()),
                  trainable_parameters=sum(v.numel() for v in parameters), unused_parameters=unused,
                  torch=torch.__version__, transformers=transformers.__version__, python=platform.python_version(),
                  gpu=torch.cuda.get_device_name(), effective_batch_size=a.batch_size*a.accumulation,
                  precision='FP16 autocast; FP32 validation', weight_decay=.01, warmup_fraction=.1,
                  context_length=256, response_length=128, pooling='normalized CLS', truncation='left', query_instruction='')
    for split in ('train', 'valid'):
        digest = hashlib.sha256()
        with (a.data/f'benchmark_{split}.jsonl').open('rb') as f:
            for chunk in iter(lambda:f.read(1024*1024), b''):
                digest.update(chunk)
        config[f'{split}_sha256'] = digest.hexdigest()
    save_json(a.output/'config.json', config)
    print(json.dumps(config), flush=True)
    baseline = validate(encoder, a.data/'benchmark_valid.jsonl', contexts, a.margin)
    save_json(a.output/'baseline_validation.json', baseline)
    batches = math.ceil(len(sample)/a.batch_size)
    steps_per_epoch = math.ceil(batches/a.accumulation)
    optimizer = torch.optim.AdamW(parameters, lr=a.learning_rate, weight_decay=.01)
    scheduler = get_linear_schedule_with_warmup(optimizer, math.ceil(.1*steps_per_epoch*a.epochs), steps_per_epoch*a.epochs)
    scaler = torch.amp.GradScaler('cuda')
    history, best, updates = [], -1., 0
    lr_log = (a.output/'optimizer_steps.jsonl').open('w', buffering=1)
    health = {}
    for epoch in range(1, a.epochs+1):
        model.train()
        random.Random(a.seed+epoch).shuffle(sample)
        optimizer.zero_grad(set_to_none=True)
        loss_sum, started = 0., time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        before = parameters[0].detach().clone() if epoch == 1 else None
        for batch in range(batches):
            items = sample[batch*a.batch_size:(batch+1)*a.batch_size]
            window_start = (batch//a.accumulation)*a.accumulation*a.batch_size
            window_size = min(a.accumulation*a.batch_size, len(sample)-window_start)
            with torch.autocast('cuda', dtype=torch.float16):
                q = encoder.embed([r['context'] for r in items], 256)
                pos = encoder.embed([r['positive'] for r in items], 128)
                neg = encoder.embed([r['negative'] for r in items], 128)
                loss = torch.relu(a.margin-(q*pos).sum(1)+(q*neg).sum(1)).mean()
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite loss')
            if not health:
                for v in (q, pos, neg):
                    v.retain_grad()
            scaler.scale(loss*len(items)/window_size).backward()
            if not health:
                health['branch_gradients'] = [bool(torch.isfinite(v.grad).all() and v.grad.abs().sum() > 0) for v in (q,pos,neg)]
                health['missing_gradients'] = [n for n,v in model.named_parameters() if v.requires_grad and v.grad is None]
                if not all(health['branch_gradients']) or health['missing_gradients']:
                    raise RuntimeError(f'Gradient verification failed: {health}')
            loss_sum += loss.item()*len(items)
            if (batch+1)%a.accumulation == 0 or batch+1 == batches:
                scaler.unscale_(optimizer)
                norm = torch.nn.utils.clip_grad_norm_(parameters, 1.)
                old_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= old_scale:
                    scheduler.step()
                    updates += 1
                    lr_log.write(json.dumps(dict(step=updates, epoch=epoch, learning_rate=optimizer.param_groups[0]['lr']))+'\n')
                    if before is not None:
                        health['finite_gradient_norm'] = bool(torch.isfinite(norm))
                        health['parameter_updated'] = not torch.equal(before, parameters[0].detach())
                        if health['parameter_updated']:
                            before = None
                optimizer.zero_grad(set_to_none=True)
            if (batch+1)%1000 == 0 or batch+1 == batches:
                print(f'epoch={epoch} batch={batch+1}/{batches} loss={loss_sum/((batch+1)*a.batch_size):.5f}', flush=True)
        torch.cuda.synchronize()
        elapsed = time.perf_counter()-started
        validation = validate(encoder, a.data/'benchmark_valid.jsonl', contexts, a.margin)
        record = dict(epoch=epoch, train_loss=loss_sum/len(sample), validation=validation,
                      optimizer_steps=updates, training_seconds=elapsed, triplets_per_second=len(sample)/elapsed,
                      learning_rate=optimizer.param_groups[0]['lr'],
                      peak_gpu_memory_mb=torch.cuda.max_memory_allocated()/2**20)
        history.append(record)
        save_json(a.output/'history.json', history)
        save_json(a.output/'gradient_health.json', health)
        print(json.dumps(record), flush=True)
        if a.full:
            model.save_pretrained(a.output/f'epoch_{epoch}')
            encoder.tokenizer.save_pretrained(a.output/f'epoch_{epoch}')
        if validation['all']['recall@1'] > best:
            best = validation['all']['recall@1']
            model.save_pretrained(a.output/'best_model')
            encoder.tokenizer.save_pretrained(a.output/'best_model')
            save_json(a.output/'best.json', record)
        plot_history(history, a.output)
    lr_log.close()
    if not health.get('parameter_updated'):
        raise RuntimeError('No parameter update verified')
    reloaded = Encoder(str(a.output/'best_model'), 'cuda')
    check = reloaded.encode(['商品 可以 退货 吗'], 256)
    if not bool(torch.isfinite(check).all()) or check.shape[1] != 512:
        raise RuntimeError('Checkpoint reload failed')
    save_json(a.output/'checkpoint_check.json', {'loaded':True, 'dimensions':512})
    plot_history(history, a.output)
    save_json(a.output/'runtime.json', dict(training_and_validation_seconds=time.perf_counter()-run_started,
              peak_gpu_memory_mb=max(r['peak_gpu_memory_mb'] for r in history)))
    if a.final_test:
        # Separate process releases training VRAM and uses exactly the baseline evaluator.
        del reloaded, encoder, model, optimizer, parameters
        torch.cuda.empty_cache()
        subprocess.run([sys.executable, str(Path(__file__).with_name('evaluate.py')),
            '--model', str(a.output/'best_model'), '--device', 'cuda',
            '--data', str(a.data/'benchmark_test.jsonl'), '--output', str(a.output/'test'),
            '--training-data', str(a.data/'benchmark_train.jsonl'),
            '--baseline-predictions', 'results/baseline-cuda/test/predictions.jsonl'], check=True)

if __name__ == '__main__':
    main()
