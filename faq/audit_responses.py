"""Audit the ECD positive-response bank before treating it as an FAQ knowledge base.

Reads benchmark_*.jsonl (occurrence-level truth) and responses.jsonl (the exact
deduplicated training-positive bank) and writes deterministic statistics to JSON.
No model is trained or modified; the tokenizer is used only to measure length.
"""
import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
import statistics

DIGITS = re.compile(r'\d+')
SPACES = re.compile(r'\s+')
PUNCT = re.compile(r'[\W_]+', re.UNICODE)

# Heuristic markers are literal segments of the segmented corpus text.
GREETING = ('你好', '您好', '您 好', '在 的', '在的', '欢迎', '亲 在', '早上 好',
            '晚上 好', '晚安', '谢谢', '谢 谢', '感谢 您', '辛苦 了', '88', '再见')
ACK = ('好 的', '好的', '嗯', '恩恩', '是的', '对 的', '可以', '行', '收到',
       '稍等', '马上', '帮 您', '已经', '会给 您', '给您', '不 客气', '不客气',
       '麻烦', '尽快', '反馈', '备注', '安排', '查 一下', '看 一下', '放心')
INFO = ('发货', '发 货', '包邮', '运费', '运 费', '快递', '物流', '退货', '退 货',
        '换货', '退款', '退 款', '尺码', '尺寸', '颜色', '库存', '补货', '优惠券',
        '优惠', '活动', '价格', '价钱', '保修', '质保', '质量', '面料', '材质', '成分',
        '地址', '发票', '支付', '付款', '下单', '单号', '到货', '签收', '承诺',
        '规定', '政策', '保证', '时间', '电话', '小时', '天', '元', '块', '包换')

LENGTH_BUCKETS = [(0, 4), (5, 9), (10, 19), (20, 39), (40, 79), (80, 10**9)]


def flat_markers(markers):
    """Markers are matched against space-free text, so both sides are normalised."""
    return tuple(dict.fromkeys(SPACES.sub('', m) for m in markers))


GREETING_FLAT = flat_markers(GREETING)
ACK_FLAT = flat_markers(ACK)
INFO_FLAT = flat_markers(INFO)

TOPIC_MARKERS = {
    'shipping': ('发货', '快递', '物流', '包邮', '运费', '邮费', '派送', '到货', '签收',
                 '申通', '韵达', '圆通', '中通', '顺丰', '邮政', 'EMS'),
    'returns': ('退货', '换货', '退换', '七天', '7 天'),
    'refunds': ('退款', '退钱', '差价', '返现'),
    'product': ('尺码', '尺寸', '颜色', '材质', '面料', '成分', '规格', '型号', '库存',
                '补货', '现货', '重量', '净含量', '保质期', '生产日期'),
    'payment': ('付款', '支付', '支付宝', '微信', '花呗', '花 呗', '信用卡', '货到付款', '改价'),
    'order': ('下单', '地址', '订单', '备注', '取消', '拍下'),
    'aftersales': ('售后', '保修', '质保', '破损', '补发', '赔偿', '投诉', '评价', '差评', '漏发'),
    'promotion': ('优惠', '活动', '券', '秒杀', '聚 划算'),
}
LONG_DIGITS = re.compile(r'\d{8,}')


def iter_rows(path):
    with Path(path).open(encoding='utf-8') as f:
        for line in f:
            yield json.loads(line)


def percentiles(values, points=(50, 75, 90, 95, 99)):
    ordered = sorted(values)
    return {f'p{p}': ordered[min(len(ordered) - 1, int(len(ordered) * p / 100))]
            for p in points}


def bucket_counts(values):
    out = {}
    for low, high in LENGTH_BUCKETS:
        label = f'{low}-{high}' if high < 10**9 else f'{low}+'
        out[label] = sum(low <= v <= high for v in values)
    return out


def is_informative(text):
    if DIGITS.search(text):
        return True
    flat = SPACES.sub('', text)
    return any(marker in flat for marker in INFO_FLAT)


def classify(text):
    flat = SPACES.sub('', text)
    if is_informative(text):
        return 'information-bearing'
    if any(marker in flat for marker in GREETING_FLAT) and len(text) <= 24:
        return 'greeting/small talk'
    if any(marker in flat for marker in ACK_FLAT) and len(text) <= 24:
        return 'generic acknowledgement'
    return 'other short/unclassified'


def template_key(text):
    """Digit- and spacing-insensitive form used to expose templates."""
    return DIGITS.sub('#', SPACES.sub('', text))


def masked_core(text):
    """What is left of a response once digits, spaces and punctuation are removed."""
    return PUNCT.sub('', DIGITS.sub('#', SPACES.sub('', text)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=Path('data/processed/full'))
    p.add_argument('--output', type=Path, default=Path('faq/response_bank_audit.json'))
    p.add_argument('--tokenizer', default='models/bge-small-zh-v1.5')
    p.add_argument('--top', type=int, default=25)
    a = p.parse_args()

    report, occurrences = {}, Counter()
    splits = {}
    for split in ('train', 'valid', 'test'):
        groups = positives = 0
        for row in iter_rows(a.data / f'benchmark_{split}.jsonl'):
            groups += 1
            for c in row['candidates']:
                if c['label'] == 1:
                    positives += 1
                    if split == 'train':
                        occurrences[c['response']] += 1
        splits[split] = {'groups': groups, 'positive_rows': positives}
    report['splits'] = splits
    report['positive_rows_total'] = sum(v['positive_rows'] for v in splits.values())
    report['train_positive_rows'] = splits['train']['positive_rows']

    bank = [r['text'] for r in iter_rows(a.data / 'responses.jsonl')]
    report['bank_records'] = len(bank)
    report['bank_matches_train_counter'] = set(bank) == set(occurrences)
    report['unique_exact'] = len(set(bank))
    report['unique_space_insensitive'] = len({SPACES.sub('', t) for t in bank})
    report['unique_punct_insensitive'] = len({PUNCT.sub('', t) for t in bank})

    multiplicity = [occurrences[t] for t in bank]
    report['occurrences_per_unique'] = {
        'mean': round(statistics.mean(multiplicity), 3),
        'median': statistics.median(multiplicity),
        'max': max(multiplicity),
        'once_only': sum(m == 1 for m in multiplicity),
        'share_from_top_100': round(sum(sorted(multiplicity, reverse=True)[:100]) / sum(multiplicity), 4)}

    chars = [len(t) for t in bank]
    report['char_length'] = {'min': min(chars), 'max': max(chars),
                             'mean': round(statistics.mean(chars), 2),
                             'median': statistics.median(chars), **percentiles(chars),
                             'buckets_unique': bucket_counts(chars),
                             'buckets_occurrence_weighted': bucket_counts(
                                 [len(t) for t in occurrences.elements()])}

    tokenizer = None
    if a.tokenizer:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(a.tokenizer)
        tokenizer.truncation_side = 'left'  # same policy as model.py
        report['tokenizer'] = {'path': a.tokenizer,
                               'truncation_side': tokenizer.truncation_side,
                               'response_max_length': 128}
        lengths = []
        for start in range(0, len(bank), 512):
            enc = tokenizer(bank[start:start + 512], add_special_tokens=True)
            lengths.extend(len(ids) for ids in enc['input_ids'])
        report['token_length'] = {'min': min(lengths), 'max': max(lengths),
                                  'mean': round(statistics.mean(lengths), 2),
                                  'median': statistics.median(lengths),
                                  **percentiles(lengths),
                                  'buckets_unique': bucket_counts(lengths),
                                  'over_96': sum(v > 96 for v in lengths),
                                  'over_128_truncated': sum(v > 128 for v in lengths),
                                  'share_over_128': round(sum(v > 128 for v in lengths) / len(lengths), 6)}

    report['most_frequent'] = [
        {'text': t, 'occurrences': n, 'share_of_positive_rows': round(n / splits['train']['positive_rows'], 5)}
        for t, n in occurrences.most_common(a.top)]

    templates = defaultdict(lambda: {'occurrences': 0, 'forms': 0, 'variants': set()})
    for text, count in occurrences.items():
        entry = templates[template_key(text)]
        entry['occurrences'] += count
        entry['forms'] += 1
        if len(entry['variants']) < 4:
            entry['variants'].add(text)
    ranked = sorted(templates.items(), key=lambda kv: -kv[1]['occurrences'])[:a.top]
    report['templates'] = [
        {'template': key, 'occurrences': v['occurrences'], 'distinct_raw_forms': v['forms'],
         'variants': sorted(v['variants'])} for key, v in ranked]
    report['template_families'] = sorted(
        ({'template': key, 'forms': v['forms'], 'occurrences': v['occurrences']}
         for key, v in templates.items() if v['forms'] >= 5),
        key=lambda r: -r['forms'])[:15]

    classes = Counter()
    classes_occ = Counter()
    for text in bank:
        label = classify(text)
        classes[label] += 1
        classes_occ[label] += occurrences[text]
    report['classes'] = {
        'rule': {'information_bearing': 'contains a digit or a policy/shipping/return/product keyword',
                 'greeting/small_talk': 'greeting marker and <=24 chars and no information marker',
                 'generic_acknowledgement': 'acknowledgement marker and <=24 chars and no information marker',
                 'other': 'everything else'},
        'unique': dict(classes),
        'unique_share': {k: round(v / len(bank), 4) for k, v in classes.items()},
        'occurrence_weighted': dict(classes_occ),
        'occurrence_share': {k: round(v / sum(classes_occ.values()), 4) for k, v in classes_occ.items()}}

    space_groups = defaultdict(list)
    for text in bank:
        space_groups[SPACES.sub('', text)].append(text)
    duplicated = [(k, v) for k, v in space_groups.items() if len(v) > 1]
    report['spacing_variants'] = {'groups': len(duplicated),
                                  'examples': [sorted(v) for _, v in duplicated[:8]]}
    punct_groups = defaultdict(list)
    for text in bank:
        punct_groups[PUNCT.sub('', text)].append(text)
    punct_dup = [(k, v) for k, v in punct_groups.items() if len(set(SPACES.sub('', x) for x in v)) > 1]
    report['punct_variants'] = {'groups': len(punct_dup),
                                'examples': [sorted(set(v))[:4] for _, v in punct_dup[:8]]}

    long_informative = sorted((t for t in bank if len(t) >= 15 and is_informative(t)),
                              key=lambda t: (-occurrences[t], -len(t)))[:a.top]
    report['substantive_examples'] = [{'text': t, 'occurrences': occurrences[t]} for t in long_informative]

    skipped = [text for text in bank if not is_informative(text) and len(text) <= 6]
    report['very_short_examples'] = [{'text': t, 'occurrences': occurrences[t]}
                                     for t in sorted(skipped, key=lambda t: -occurrences[t])[:10]]

    coverage = []
    total_occurrences = sum(occurrences.values())
    for topic, markers in TOPIC_MARKERS.items():
        matched = [t for t in bank if any(m in t for m in markers)]
        covered = sum(occurrences[t] for t in matched)
        coverage.append({'topic': topic, 'markers': list(markers),
                         'unique_responses': len(matched),
                         'unique_share': round(len(matched) / len(bank), 4),
                         'occurrences': covered,
                         'occurrence_share': round(covered / total_occurrences, 4),
                         'unique_15plus_chars': sum(len(t) >= 15 for t in matched)})
    report['topic_coverage'] = {
        'rule': 'response text contains any literal topic marker; topics overlap and are not exclusive',
        'topics': sorted(coverage, key=lambda r: -r['occurrences'])}

    placeholder = [t for t in bank if not masked_core(t)]
    order_like = [t for t in bank if LONG_DIGITS.search(SPACES.sub('', t))]
    report['junk_signals'] = {
        'rule': 'placeholder = digits/spaces/punctuation only; order_like = a raw run of 8+ digits',
        'placeholder_only': {'unique': len(placeholder),
                             'occurrences': sum(occurrences[t] for t in placeholder),
                             'examples': [{'text': t, 'occurrences': occurrences[t]}
                                          for t in sorted(placeholder, key=lambda t: -occurrences[t])[:5]]},
        'contains_order_like_number': {'unique': len(order_like),
                                       'occurrences': sum(occurrences[t] for t in order_like),
                                       'examples': [{'text': t[:80], 'occurrences': occurrences[t]}
                                                    for t in sorted(order_like, key=lambda t: -occurrences[t])[:5]]}}

    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items()
                      if k not in ('most_frequent', 'templates', 'substantive_examples',
                                   'very_short_examples')}, ensure_ascii=False, indent=2))
    print('\nTOP FREQUENT')
    for row in report['most_frequent'][:15]:
        print(f"{row['occurrences']:>7}  {row['text']}")
    print('\nTOP TEMPLATES')
    for row in report['templates'][:12]:
        print(f"{row['occurrences']:>7}  {row['distinct_raw_forms']}  {row['template'][:60]}")
    print('\nSUBSTANTIVE')
    for row in report['substantive_examples'][:15]:
        print(f"{row['occurrences']:>7}  {row['text']}")
    print('\nSHORT')
    for row in report['very_short_examples']:
        print(f"{row['occurrences']:>7}  {row['text']!r}")
    print('\nSPACING VARIANTS')
    for row in report['spacing_variants']['examples']:
        print(row)
    print('\nPUNCT VARIANTS')
    for row in report['punct_variants']['examples']:
        print(row)


if __name__ == '__main__':
    main()
