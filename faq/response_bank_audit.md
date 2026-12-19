# Response bank audit (December 8, 2026)

The FAQ knowledge base has to come from the corpus we already have, so this
audit measures what the positive-response bank actually contains before any of it
is treated as a customer-service answer. Nothing is trained, filtered or
rewritten; the model and every existing result are untouched.

Reproduce with `.\.venv\Scripts\python.exe faq/audit_responses.py`. All numbers
below are read from `faq/response_bank_audit.json`, which the script rewrites
deterministically from `data/processed/full`.

## What was counted

Two different populations, deliberately kept apart:

- **Labeled positives** across the three benchmark splits, counted at the
  occurrence level from `benchmark_*.jsonl`.
- **The response bank** `responses.jsonl`: exact-deduplicated *training* positives
  only. It is the current candidate pool for a knowledge base.

| Split | Groups | Positive rows |
|---|---:|---:|
| Train | 500,000 | 500,000 |
| Validation | 5,000 | 5,000 |
| Test | 1,000 | 1,000 |
| Total | 506,000 | 506,000 |

The bank holds **109,038** records and its text set is exactly the set of
training positives (checked, `bank_matches_train_counter: true`). Validation and
test positives are not in the bank.

## Size and duplication

| Measure | Value |
|---|---:|
| Bank records | 109,038 |
| Unique exact strings | 109,038 |
| Unique ignoring spaces | 109,014 |
| Unique ignoring spaces and punctuation | 108,876 |
| Mean occurrences per unique response | 4.59 |
| Median occurrences | 2 |
| Max occurrences | 18,881 |
| Unique responses seen exactly once | 39,695 (36.4%) |
| Rows contributed by the top 100 responses | 156,200 (31.24%) |

Deduplication is already applied, so there are no exact duplicate records. What
remains is heavy **repetition**: one response ("您好") accounts for 3.78% of all
training positives, and the 100 most frequent strings cover nearly a third of the
corpus. At the other end 39,695 responses appear once, contributing only 7.9% of
rows. The bank therefore looks large by record count but is dominated by a small
set of conversational filler.

Space- and punctuation-insensitive collapsing removes only 162 strings
(109,038 → 108,876). Near-duplication in this corpus is not primarily
orthographic.

## Length distribution

Characters, over the 109,038 unique responses:

| Measure | Value |
|---|---:|
| Min / median / mean | 1 / 19 / 25.32 |
| p75 / p90 / p95 / p99 | 31 / 48 / 65 / 111 |
| Max | 550 |

| Characters | Unique | Share | Occurrence-weighted | Share |
|---|---:|---:|---:|---:|
| 0-4 | 1,836 | 1.68% | 75,581 | 15.12% |
| 5-9 | 13,149 | 12.06% | 147,627 | 29.53% |
| 10-19 | 39,899 | 36.59% | 118,242 | 23.65% |
| 20-39 | 37,757 | 34.63% | 99,993 | 20.00% |
| 40-79 | 13,216 | 12.12% | 44,151 | 8.83% |
| 80+ | 3,181 | 2.92% | 14,406 | 2.88% |

Tokens, BGE sentencepiece with specials, left truncation configured as in
`model.py`: min 3, median 14, mean 17.57, p90 31, p95 41, p99 70, max 330.
Only **70** unique responses (0.064%) exceed the 128-token response budget and
would be truncated; 307 exceed 96.

Read together, the two tables matter more than either alone: short strings
dominate by occurrence, long strings dominate by type. The modal training
positive is a 5–9 character acknowledgement, while most of the *distinct* text is
mid-length and information-bearing.

## Most frequent responses

| Occurrences | Share of rows | Text |
|---:|---:|---|
| 18,881 | 3.78% | 您好 |
| 15,899 | 3.18% | 好 的 呢 |
| 12,065 | 2.41% | 好 的 |
| 11,377 | 2.28% | 嗯 嗯 亲 |
| 8,206 | 1.64% | 好 的 亲 |
| 5,620 | 1.12% | 恩恩 |
| 4,794 | 0.96% | 不 客气 哦 |
| 4,419 | 0.88% | 嗯 嗯 |
| 3,700 | 0.74% | 亲请 核对 一下 收货 地址 哦 |
| 3,434 | 0.69% | 嗯 嗯 好 的 |
| 3,056 | 0.61% | 是 的 呢 |
| 2,821 | 0.56% | 好 的 亲亲 |
| 2,587 | 0.52% | 是 的 |
| 2,542 | 0.51% | 对 的 亲 |
| 2,332 | 0.47% | 可以 的 |
| 2,120 | 0.42% | 是 的 哦 |

The first eight entries are greetings, echo confirmations and sign-offs. The
first string with any operational content is `亲请 核对 一下 收货 地址 哦` at rank
nine, and it is a boilerplate reminder rather than an answer to a question.

## Generic templates and phrase families

Masking digits and spaces exposes the reusable skeletons. The dominant families
(`#` = one digit run):

| Occurrences | Distinct raw forms | Template | What it is |
|---:|---:|---|---|
| 3,297 | 455 | `#` | a bare number, price, size or order ID |
| 162 | 42 | `#哦` | a bare number with a soft particle |
| 73 | 24 | `您好#` | greeting plus a number |
| 89 | 22 | `#包` | pack count |
| 204 | 21 | `#的` | size or count plus particle |
| 175 | 19 | `#g` | weight in grams |
| 155 | 19 | `#包哦` | pack count, polite |
| 114 | 18 | `#元哦` | price, polite |
| 100 | 12 | `#天` | day count |
| 59 | 11 | `#g哦` | weight, polite |

Two consequences. First, the `#` family is a **placeholder bucket**: 455
distinct strings covering 3,297 rows carry no retrievable semantics on their own.
Second, the other families show that shop-specific numbers (prices, weights,
sizes, lead times) are baked into the answer text. A bank line like
`#包哦` is only meaningful together with the product context that produced it, so
it cannot be lifted into a generic FAQ entry.

Politeness frames are equally formulaic and are shared by most information-bearing
answers: `客官`, `亲`, `亲亲`, `亲爱 哒`, `哦`, `呢`, `哈`, sentence-final
`哦 亲`. This is why answer embeddings cluster even when the policy content
differs, and it is the main reason the fine-tuned encoder is worth having.

## Duplicate and near-duplicate examples

Exact duplicates: none, by construction of `responses.jsonl`.

Whitespace variants — 24 groups collapse once spaces are removed. These are
segmentation artifacts, for example:

- `买 二份 　 才 送 哦` / `买 二份 才 送 哦`
- `亲 　 可以 试下 哦` / `亲 可以 试下 哦`
- `亲 　 拍 下 照片` / `亲拍 下 照片`

Punctuation variants — 118 groups collapse once punctuation is removed. This set
is **not** harmless. Removing punctuation changes meaning in these pairs:

- `1 - 2 天` / `12 天`
- `2 - 3 天 左右 哦` / `23 天 左右 哦`
- `3 - 4 天 哦` / `34 天 哦`
- `10 - 20` / `1020`
- `0573 - 82811777` / `057382811777`

The same corruption exists inside longer answers: the bank contains
`一般 拍下 后 35 天 左右 能 发货 哦` and `亲亲 拍下 后 35 天 发货 哦`, where the
source almost certainly meant 3–5 days. The hyphen was a separate token and was
dropped during corpus construction. Such strings are **digit-corrupted** and must
not be quoted as policy; the curation step excluded them for that reason.

Digit-only duplication is the largest near-duplicate family: same skeleton, one
number different. `#天` has 12 raw forms, `#元哦` has 18, `#包` has 22.

## Response classes

A marker-based rule (`faq/audit_responses.py`): a response is
information-bearing if it contains a digit or a shipping/return/product/payment
keyword; otherwise greeting and acknowledgement markers separate the two filler
classes; everything left is unclassified. The rule is intentionally simple and
auditable, not a trained classifier.

| Class | Unique | Share of unique | Occurrence-weighted | Share of rows |
|---|---:|---:|---:|---:|
| Information-bearing | 58,785 | 53.91% | 182,990 | 36.60% |
| Generic acknowledgement | 14,027 | 12.86% | 159,982 | 32.00% |
| Greeting / small talk | 2,656 | 2.44% | 31,936 | 6.39% |
| Other short/unclassified | 33,570 | 30.79% | 125,092 | 25.02% |

The "other" bucket is mostly plain confirmations that miss the marker lists
(`恩 呢`, `没有 哦`, `客气 啦`, `好 了 哦`, `您 客气 了 呢`, `没事儿 的 呢`) plus a
minority of longer, non-policy text such as product background. It is filler for
retrieval purposes, not knowledge.

So roughly **38.4% of rows are greetings or pure acknowledgements**, and only
about a third of rows carry operational content. Both readings are consistent
because the same phrase types differ in multiplicity.

## Topic coverage

Literal-marker counts over the bank; topics overlap, so shares are not additive.

| Topic | Unique | Share of unique | Occurrences | Share of rows |
|---|---:|---:|---:|---:|
| Shipping / delivery | 20,321 | 18.64% | 65,853 | 13.17% |
| Order processing | 11,984 | 10.99% | 48,905 | 9.78% |
| Promotion / coupons | 7,837 | 7.19% | 21,030 | 4.21% |
| Product | 3,983 | 3.65% | 11,889 | 2.38% |
| Payment | 2,782 | 2.55% | 11,595 | 2.32% |
| Refunds | 4,002 | 3.67% | 11,021 | 2.20% |
| After-sales / damage | 2,114 | 1.94% | 5,726 | 1.15% |
| Returns / exchanges | 739 | 0.68% | 2,442 | 0.49% |

Coverage is very uneven. Shipping and order questions are the bulk of the
operational corpus; returns and exchanges — the topic people most expect a
customer-service FAQ to answer — are represented by **739 unique responses
(0.68%)**. Anything about a return window, return freight or return paperwork has
to be assembled from a small number of long answers, and there is no room to
choose between competing phrasings.

## Junk and privacy signals

| Signal | Unique | Occurrences |
|---|---:|---:|
| Digits, spaces and punctuation only | 484 | 3,463 |
| Contains an 8+ digit number | 2,570 | 7,044 |

The first group includes bare order IDs such as `528690173109` (237 rows) and
size strings such as `1520`, `1020`. The second group embeds customer order
numbers inside answers. Both are non-reusable, and the order IDs are per-customer
data that must never appear in a knowledge base.

## Representative substantive answers

Drawn from the bank as-is, most frequent informative responses of 15+ characters:

- `韵达 邮政 EMS 仓库 按 收件 地址 包裹 重量 选择 合适 的 快递 除 EMS 外 另外 2 家 快递 不 指定 哦` (1,141 rows)
- `不好意思 由于 过年 之前 订单 量 巨大 会 在 48 小时 内 按照 亲亲 拍 下 订单 的 时间 顺序 发货 的 哦 不要 着急 早 拍 早 发货 哦` (592 rows)
- `活动 期间 72 小时 内 发货 正常 付款 时间 在 15 : 00 之前 的 订单 当天 发货 15 : 00 之后 的 订单 次日 发货 最晚 不 超过 72 小时 哦 ...` (488 rows)
- `亲爱 哒 客官 小店 是从 浙江 嘉兴 发货 的 哦 一般 发货 后 3 - 5 天 就 能 到 您 那边 呢 ...` (269 rows)
- `客官 一份 6 个装 共 360g 左右 哦 买二送 一是 指 1 同一 口味 购买 两份 送 同款 一份 ...` (243 rows)

These are genuine agent replies with concrete operational detail: carrier lists,
dispatch cutoffs, transit ranges, origin warehouse, promotion mechanics. They are
also shop-specific, occasionally ambiguous about the product, and phrased for a
single conversation.

## Is this enough for an FAQ knowledge base?

Partly, and with qualifications that shape the curation step.

1. **Enough raw material exists**, but it is concentrated: about 58.8k unique
   information-bearing responses, of which a useful subset is long enough to be
   self-contained and free of per-customer data.
2. **Most of the bank is unusable as-is** — greetings, acknowledgements and
   other non-answer filler make up 46.1% of unique responses and 63.4% of rows,
   and none of it would retrieve usefully for a real question.
3. **Quality filtering is not optional.** A useful entry must be
   self-contained, contain no order ID, no product-specific pricing that the
   question did not ask for, and no digit-corrupted range.
4. **Never claim universality.** Every one of these replies was written by one
   shop for one order. The curated file records provenance per entry so the
   project can say "this is a historical ECD answer", not "this is shop policy".
5. **Returns is the weak spot.** With 739 unique candidates, a FAQ demo will
   either accept thin coverage there or label those answers as illustrative.

The curated set follows from this: 38 entries, all information-bearing, all with
a short display question and a preserved source group. See
[faq_audit_report.md](faq_audit_report.md) for the selection rules, the knowledge
base format and the model compatibility checks.
