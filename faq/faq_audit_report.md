# FAQ knowledge base report (December 8, 2026)

Scope: turn the ECD positive-response bank into a small, reviewable FAQ knowledge
base for a Chinese e-commerce customer-service retrieval demo, and check that the
fine-tuned encoder can serve it. Nothing here trains or modifies the model, and no
existing benchmark artifact is touched. Every new output is written under `faq/`
or `results/faq/`.

Background numbers come from [response_bank_audit.md](response_bank_audit.md) and
`faq/response_bank_audit.json`.

## Artifacts

| Path | Role |
|---|---|
| `faq/audit_responses.py` | Bank audit; writes `response_bank_audit.json` |
| `faq/response_bank_audit.json` | Machine-readable audit numbers |
| `faq/response_bank_audit.md` | Written audit report |
| `faq/faq_candidates.jsonl` | Reviewable candidate shortlist with provenance |
| `faq/build_faq.py` | Validates candidates, builds the KB, embeds and verifies |
| `faq/faq_kb.jsonl` | The knowledge base, 38 entries |
| `faq/faq_eval_proposed.jsonl` | Proposed independent FAQ evaluation set |
| `results/faq/faq_embeddings_finetuned.pt` | Precomputed answer vectors plus IDs and hash |
| `results/faq/faq_embeddings_finetuned.json` | Encoding metadata |
| `results/faq/parity_finetuned/` | `evaluate.py` cross-check of the same scores |
| `results/faq/checkpoint-test/` | Full test re-evaluation of the shipped checkpoint |

The original bank (`data/processed/full/responses.jsonl`) is read-only input. No
response was deleted, edited or reordered anywhere in the pipeline.

## 1. Candidate selection

### Where candidates came from

The bank is dominated by filler, so selection started from responses that are both
information-bearing and long enough to be self-contained (>=15 characters,
contains a digit or a policy keyword). Topic markers over that filtered pool gave a
first pass: shipping 17,958 responses, order processing 9,655, product 3,656,
refunds 3,615, payment 2,523, after-sales 1,900, returns 665. These counts are lower
than the unfiltered coverage table in the audit, because the pool drops short
replies and replies that touch several topics. Keyword lookups inside those pools
then located the specific rules worth showing (free-shipping threshold, dispatch
cutoff, carrier policy, return freight, invoice timing, coupon limits).

Candidate text was **taken programmatically from `benchmark_train.jsonl` by group
ID**, never retyped. `faq/build_faq.py` re-checks every candidate against the
source file: the group must exist, hold exactly one positive, and its context,
last turn and positive text must match the candidate file byte for byte. A
candidate that drifted from the corpus would abort the build.

### Inclusion rules

1. The answer is information-bearing and self-contained: it still answers the
   question without the preceding turns.
2. It states a concrete operational rule — threshold, deadline, carrier, condition,
   procedure — instead of only confirming or promising.
3. It carries no per-customer data: no order ID, phone number, buyer address.
4. It contains no digit-corrupted quantity (see below).
5. Its final user turn can serve as a display question for that rule.
6. No duplicate group and no duplicate answer text.
7. The topic mix stays close to what the bank can actually support.

The `reason` field states why an entry was kept. It never asserts that the reply is
current shop policy.

### Result

38 entries: shipping 7, returns 6, product 6, after-sales 6, refunds 4, payment 3,
order processing 3, promotion 3. Category assignment follows the dominant rule in
the answer, not the literal wording of the question — `faq-035` is filed under
after-sales because it is about damaged-parcel acceptance, even though the buyer
only asked for sturdier packaging.

### Rejected candidates

Seven groups passed the keyword screen but were dropped after reading them. They
are the reason the shortlist is smaller than the audit pool:

| Group | Reply | Why rejected |
|---|---|---|
| `train-0214731` | `拍下 后 35 天 发货 哦` | Digit corruption: the source meant 3–5 days. |
| `train-0321239` | `1820 的 尺寸` … `1020` … `1520` | Run-together dimensions, meaning unrecoverable. |
| `train-0026555` | `客官 可以 用花 呗 的 不过 不能 代付 的 哦` | Final turn is `嗯`; no display question. |
| `train-0020948` | `花 呗 账户 里 有钱 到 还款 时间 系统 会 自动 …` | Answer belongs to an earlier turn; final turn is not its question. |
| `train-0001830` | `您 付款 后 我 这边 才能 改 地址 哦` | Final turn is `可以 吗`, which fits any topic. |
| `train-0000203` | `… 所有 订单 都 不 修改 地址 及 指定 快递 …` | Same ambiguous `可以 吗` tail, plus a temporary campaign rule. |
| `train-0031276` | `您 收到 的 货 包装袋 有 破损 您 申请 下 换货 哦` | Buyer's turn is a complaint about the conversation, not the topic. |

Two entries that were kept still carry punctuation damage from corpus
construction: `faq-001` renders the 15:30 cutoff as `15 30`, which stays readable,
and `faq-009` was kept at 130 tokens despite truncation (section 3). Any future
curation pass should treat lost colons and hyphens as a first-class exclusion
signal.

### Calibration statement

These are historical replies written by individual Taobao shops for individual
orders. The knowledge base therefore says "an ECD agent answered this", not "this
shop's policy is". The project should present any demo answer as retrieved
historical text, and a real deployment would need the shop's own policy
confirmation. This is the same caveat `README.md` already records about ECD being
response selection rather than policy FAQ.

## 2. Knowledge base format

One JSON object per line, UTF-8, no BOM, keys in a fixed order:

| Field | Type | Meaning |
|---|---|---|
| `faq_id` | string | Stable ID, `faq-001` … `faq-038`, assigned in candidate order |
| `category` | string | One of `shipping`, `returns`, `refunds`, `product`, `payment`, `order`, `aftersales`, `promotion` |
| `question` | string | Final user turn of the source group; display and inspection only |
| `answer` | string | Verbatim positive response from `benchmark_train.jsonl` |
| `retrieval_text` | string | Text that is embedded; equals `answer` for now |
| `source` | string | `ECD/train` |
| `source_id` | string | Original training group ID, e.g. `train-0000447` |

Example (`faq/faq_kb.jsonl`, line 2):

```json
{"faq_id": "faq-002", "category": "shipping", "question": "满 多少 baoyou", "answer": "本店 坚果 订单 满 68 包邮除 宁夏 青海 内蒙古 海南 新疆 西藏 满 168 包邮", "retrieval_text": "本店 坚果 订单 满 68 包邮除 宁夏 青海 内蒙古 海南 新疆 西藏 满 168 包邮", "source": "ECD/train", "source_id": "train-0000447"}
```

`retrieval_text` equals `answer` because the encoder was trained with a full
conversation as the query and the agent reply as the candidate. The answer side is
therefore the in-domain side, and it is what the model matches question-like
queries against. Keeping the original `question` field is honest but would not
help retrieval: those turns are multi-turn fragments (`可以 吗`, `包邮 吗`) that
were never an answer candidate during training.

If a later experiment wants `retrieval_text` = answer + question, it must
re-embed the KB and re-run the same evaluation protocol before any result is
quoted. Do not mix embeddings from two `retrieval_text` variants in one index.

## 3. Compatibility with the trained checkpoint

### Same code path

`faq/build_faq.py` imports `Encoder` from the project's `model.py`, which is the
class `evaluate.py` uses. Tokenizer (`AutoTokenizer` from
`models/bge-small-zh-v1.5`), `truncation_side = 'left'`, normalized CLS pooling
(`last_hidden_state[:, 0]`, cast to float, L2-normalized) and the absence of a
query instruction are therefore not re-implemented — they are the benchmark path.
The checkpoint is loaded read-only; no parameter is updated.

### Score parity against `evaluate.py`

`build_faq.py --parity-groups 20` runs `evaluate.py` on the first 20 test groups,
then recomputes every context/response score directly with `Encoder.encode` and
compares. Result in `results/faq/parity_finetuned/parity.json` (with the encoder
path elided):

```json
{
  "groups": 20,
  "max_abs_diff": 0.0,
  "identical_within_1e_5": true
}
```

Zero difference, not merely within tolerance.

### End-to-end checkpoint check

The shipped checkpoint re-evaluated on all 1,000 test groups on this machine
(RTX 3060, torch 2.12.0+cu126, transformers 5.10.2, Python 3.13.5) reproduces the
cluster run exactly: Recall@1 **0.4220**, Recall@5 **0.8510**, MRR@10 = MAP
**0.6027380952380954**. Compare `results/faq/checkpoint-test/metrics.json` with
`results/finetune-full-cluster-242280/test/metrics.json`, which came from a
different stack (RTX 5090, torch 2.7.1+cu128, transformers 4.57.6, Python 3.12).
The checkpoint is correctly reloadable and numerically portable.

### Answer lengths and truncation

`faq/build_faq.py` encodes `retrieval_text` at 128 tokens with left truncation, the
same budget as training and evaluation.

| Measure | Value |
|---|---:|
| Answers | 38 |
| Tokens: min / median / mean | 13 / 33.5 / 43.08 |
| Tokens: p95 / max | 96 / 130 |
| Answers exceeding 128 tokens | 1 |

| FAQ | Category | Tokens |
|---|---:|---:|
| faq-001 | shipping | 96 |
| faq-002 | shipping | 30 |
| faq-003 | shipping | 33 |
| faq-004 | shipping | 40 |
| faq-005 | shipping | 61 |
| faq-006 | shipping | 41 |
| faq-007 | shipping | 76 |
| faq-008 | returns | 84 |
| faq-009 | returns | **130 (truncated)** |
| faq-010 | returns | 17 |
| faq-011 | returns | 36 |
| faq-012 | returns | 62 |
| faq-013 | returns | 25 |
| faq-014 | refunds | 38 |
| faq-015 | refunds | 54 |
| faq-016 | refunds | 21 |
| faq-017 | refunds | 74 |
| faq-018 | product | 41 |
| faq-019 | product | 40 |
| faq-020 | product | 32 |
| faq-021 | product | 28 |
| faq-022 | product | 29 |
| faq-023 | product | 56 |
| faq-024 | payment | 20 |
| faq-025 | payment | 25 |
| faq-026 | payment | 28 |
| faq-027 | order | 21 |
| faq-028 | order | 15 |
| faq-029 | order | 79 |
| faq-030 | aftersales | 31 |
| faq-031 | aftersales | 34 |
| faq-032 | aftersales | 13 |
| faq-033 | aftersales | 31 |
| faq-034 | aftersales | 24 |
| faq-035 | aftersales | 89 |
| faq-036 | promotion | 37 |
| faq-037 | promotion | 14 |
| faq-038 | promotion | 32 |

Only `faq-009` (return-package paperwork) exceeds the budget: 130 tokens, so left
truncation removes the two opening `亲` tokens and the embedded sequence starts at
`申请 退换货 地址 …`. The stored and displayed answer is complete; only the
embedded vector is affected, and the retained 128 tokens still contain the note
requirement, the refused carriers and the refund promise. Options if this becomes
a problem: accept it (current choice, keeps the encoding path identical to the
benchmark), shorten the answer editorially after review, or raise the answer budget
to 160 for both index and query — the last one is a configuration change that must
be validated, not a silent tweak.

### Precomputed embeddings

| Property | Value |
|---|---|
| Shape / dtype | `[38, 512]`, `torch.float32` |
| Norm min / max | 0.99999994 / 1.00000012 |
| Non-finite check | passed |
| Reload probe, max abs diff | 3.5e-07 |
| KB sha256 | `1e2de693a90a9bc753c0ab9fac9cabed9355d5c0f260a6bf1765397c3ddb5af5` |
| Weights sha256 | `7ec0de7db22d85d3f650fca515e48f207cc205173dbb361fcc9f4e54cd242eea` |
| Max length / pooling / truncation | 128 / normalized CLS / left |

The reload probe re-instantiates the encoder from disk and re-encodes three
answers; agreement is 3.5e-07 rather than bitwise because batch padding changes
GPU reduction order. The probe tolerance is 1e-5, and the parity check above
confirms the effect is numerical, not semantic.

`results/faq/faq_embeddings_finetuned.pt` stores `faq_ids`, `embeddings`,
`kb_sha256`, the model path, `max_length` and the pooling label, so an index can be
loaded without re-reading the KB and can be validated against `kb_sha256`.

## 4. Proposed supplementary FAQ evaluation

The official ECD test set measures response selection over ten-candidate groups and
has already been used to report the headline result. It is **not** reused here to
pick thresholds, categories or `retrieval_text` variants.

### Format

`faq/faq_eval_proposed.jsonl`, one object per line:

| Field | Type | Meaning |
|---|---|---|
| `eval_id` | string | `eval-001` … |
| `question` | string | Natural-language customer question, written independently of the KB wording |
| `kind` | string | `answerable` or `no_answer` |
| `expect_faq_id` | string or null | The single correct entry; null when the KB has no answer |
| `expect_category` | string or null | Convenience check for error analysis |
| `note` | string | Why this item and this target |

Example:

```json
{"eval_id": "eval-002", "question": "买多少钱才包邮", "kind": "answerable", "expect_faq_id": "faq-002", "expect_category": "shipping", "note": "Free-shipping threshold; only faq-002 gives order-value thresholds."}
```

The set has 29 items: 24 answerable covering all eight categories, and 5
`no_answer` items (recruitment, weather, poem writing, offline store, a 5G phone)
that the KB deliberately cannot answer.

### Protocol

1. Fix the KB (`faq_kb.jsonl`, sha256 above) and both encoders before running.
2. Encode questions with max length 256, as `evaluate.py` does for contexts; these
   single-turn questions never reach that limit. Encode answers at 128.
3. Score by cosine similarity, which is a dot product on these vectors, and rank
   all 38 entries.
4. Report, per encoder: Top-1 accuracy on the 24 answerable items, MRR over the
   full ranking, and the no-answer behaviour on the 5 fallback items.
5. Report the fallback decision separately: fallback precision and recall, and the
   number of answerable items wrongly rejected.

### Fallback rule and thresholds

> **Superseded.** The two values below were derived from the ECD validation split
> and are kept here as the original proposal. The retrieval experiment re-calibrated
> the thresholds on the FAQ development split only, giving **0.595358** for the
> frozen encoder and **0.432726** for the fine-tuned one; those are the values used
> in every result. See [faq_retrieval_report.md](faq_retrieval_report.md) §5.

An item returns "no answer" when the best similarity is below a fixed threshold
`θ`, chosen per encoder **before** the FAQ set is scored. Both values come from
labelled validation data already in the repository, not from test results and not
from the FAQ items:

| Encoder | Validation positive mean | Validation negative mean | Midpoint `θ` |
|---|---:|---:|---:|
| Frozen BGE | 0.5326 | 0.4564 | **0.495** |
| Fine-tuned BGE | 0.5005 | 0.0202 | **0.260** |

Sources: `results/finetune-full-cluster-242280/baseline_validation.json` for the
frozen encoder and `results/finetune-full-cluster-242280/best.json` for the
fine-tuned one. The unseen-context slice gives 0.5331/0.4590 and 0.4826/0.0150,
i.e. midpoints of 0.496 and 0.249; the chosen values sit between the two estimates
and are rounded once. They must stay fixed for every FAQ item and every comparison;
if a later stage wants different thresholds, it must say so and re-report both
sets of numbers.

The thresholds are only a starting point to demonstrate the mechanism. Because
FAQ questions are short single turns and ECD contexts are multi-turn
conversations, similarity magnitudes are not comparable across the two tasks, and
the size of the gap is a finding to report rather than a setting to tune.

### What the comparison is for

Frozen versus fine-tuned BGE on the same 38-entry KB, same questions, same
threshold rule. Absolute accuracy will not be comparable to the ECD Recall@1
figure, because candidate counts, query length and domain shift all differ. What
the experiment can show is whether the fine-tuned encoder keeps its advantage
when queries are natural questions against a curated answer bank, and whether its
much larger positive/negative separation makes the no-answer fallback usable at
all.

## 5. Loading the model and encoding the knowledge base

```python
import json
import sys

import torch

sys.path.insert(0, '.')                      # project root
from model import Encoder

encoder = Encoder('results/finetune-full-cluster-242280/best_model', 'cuda')
kb = [json.loads(line) for line in open('faq/faq_kb.jsonl', encoding='utf-8')]

answer_vectors = encoder.encode([row['retrieval_text'] for row in kb], 128)
question_vector = encoder.encode(['买多少钱才包邮'], 256)

scores = (answer_vectors @ question_vector.T).squeeze(1)
best = int(scores.argmax())
print(kb[best]['faq_id'], float(scores[best]), kb[best]['answer'])
```

To reuse the saved vectors instead of re-encoding:

```python
payload = torch.load('results/faq/faq_embeddings_finetuned.pt', weights_only=True)
vectors, faq_ids = payload['embeddings'], payload['faq_ids']
```

`Encoder` sets left truncation and normalized CLS pooling itself; do not tokenize
or pool manually. Keep `HF_HUB_OFFLINE=1` when the checkpoint directory is local.
With 38 entries a dot product is enough — no FAISS, no index file.

Regenerate everything (the KB and the vectors are rewritten; use `--tag` to keep
an older copy):

```powershell
$env:HF_HUB_OFFLINE = '1'
.\.venv\Scripts\python.exe faq/audit_responses.py
.\.venv\Scripts\python.exe faq/build_faq.py --device cuda --parity-groups 20
.\.venv\Scripts\python.exe evaluate.py --model results/finetune-full-cluster-242280/best_model `
  --data data/processed/full/benchmark_test.jsonl --output results/faq/checkpoint-test --device cuda
```

## 6. Limitations and next steps

- The KB is small and shipping-heavy because the bank is: 7 of 38 entries cover
  dispatch, carriers and transit. Returns rests on 6 entries drawn from a pool of
  739 unique candidates, so the phrasing cannot be varied.
- The 38 answers come from many different shops. Two adjacent entries can state
  different free-shipping thresholds; that is a property of the corpus, not a bug
  to smooth over.
- The proposed evaluation set has 29 items authored for this report. It is enough
  to reveal a large effect, not enough for confidence intervals worth quoting. It
  was later expanded into `faq/faq_eval.jsonl` (96 items: 38 answerable and 10
  unanswerable per split), which is the set actually scored.
- No negative or "cannot answer" training data exists in the bank, so the fallback
  is a threshold, not a learned abstention head.
- The demo UI is explicitly out of scope for this step. The protocol above has now
  been run: `faq/retrieval.py` and `faq/eval_faq.py` implement it and
  [faq_retrieval_report.md](faq_retrieval_report.md) reports frozen versus
  fine-tuned Top-1, MRR and Recall@5 on this KB. The remaining next step is the UI.
