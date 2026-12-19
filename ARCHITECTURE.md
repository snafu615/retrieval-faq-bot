# Architecture & Implementation

> **Purpose.** This is the single source of truth for *what the project is and how it is
> built*. It explains the system at three levels — **conceptual** (what problem each
> component solves and why), **mathematical** (the qualitative formulas behind every
> number the project reports), and **code** (the exact file and function that implements
> each idea). It also supplies a **diagram blueprint** (§7) and a report‑ready
> **methodology section** (§8).
>
> **Scope.** Describes the system as implemented at the time of writing. It does not
> restate experiment *results* (those live in `DATA_FINDINGS.md` and `faq/*.md`); it
> defines the *machinery* that produced them.
>
> **How to read.** §1 gives the module map. §2–§4 are the three levels. §5 maps artifacts,
> §6 lists the invariants the whole system obeys, §7 is the figure blueprint, §8 the
> methodology text, §9 a symbol glossary.

---

## 1. System overview

The project is a **retrieval‑based Chinese e‑commerce customer‑service QA system** built
on the official **ECD** corpus (Zhang et al., COLING 2018) and a fine‑tuned
**BAAI/bge-small-zh-v1.5** bi‑encoder. It is deliberately *not* a generative model: every
customer‑facing reply is either a stored knowledge‑base answer returned verbatim, a fixed
abstention message, or a canned greeting from a deterministic pre-filter.

The system decomposes into **seven stages**, each a separate module:

| # | Stage | Module(s) | Produces |
|---|---|---|---|
| 1 | Acquire corpus | `download_data.py` | `data/raw/**`, `download_manifest.json` |
| 2 | Normalize + audit | `prepare_data.py` | `data/processed/**` (`benchmark_*.jsonl`, `*.jsonl`, `train_triples.jsonl`, `responses.jsonl`, `audit.json`) |
| 3 | Shared encoder | `model.py` | `Encoder` (used by every downstream stage) |
| 4 | Frozen baseline + benchmark eval | `evaluate.py` | `results/baseline*/`, `metrics.json`, `predictions.jsonl` |
| 5 | Fine‑tune (margin ranking) | `train.py` | `results/finetune-*/` (`best_model/`, `history.json`, `curves.png`, `test/comparison.json`) |
| 6 | FAQ knowledge base + retrieval engine | `faq/audit_responses.py`, `faq/build_faq.py`, `faq/build_eval.py`, `faq/retrieval.py`, `faq/eval_faq.py` | `faq/faq_kb.jsonl`, `faq/faq_eval.jsonl`, `results/faq/**` |
| 7 | Chatbot front end | `app.py` | local Gradio UI on `127.0.0.1:7860` |

Two **evaluation tasks** are defined over the same encoder (§2.1): the official
**response‑selection benchmark** (stages 4–5) and the **FAQ retrieval + abstention**
task (stage 6). Stage 7 exposes stage 6 as an interactive demo.

```
download → prepare/audit → Encoder ─┬→ evaluate (frozen baseline)
                                    ├→ train (fine-tune) → evaluate (fine-tuned) → comparison
                                    └→ faq: build KB → retrieval engine → eval/calibrate → app (Gradio)
```

---

## 2. Level 1 — Conceptual

### 2.1 The two tasks

**Task A — Response selection (official ECD benchmark).**
Given a multi‑turn dialogue context `c` and a small candidate set `R` of agent responses
(2 candidates for train/valid, 10 for test), rank `R` so the labelled correct response
comes first. This is a *hard‑negative discrimination* task: the negatives are
near‑duplicate replies from the same shop.

**Task B — FAQ retrieval with abstention (the chatbot).**
Given a conversation context `c`, retrieve the best match from a **curated 38‑entry
knowledge base** `K` of substantive, mutually distinct answers. Additionally decide
*whether to answer at all*: if the best similarity is below a calibrated threshold `θ`,
the system **abstains** instead of guessing. This is a *small‑corpus retrieval +
reject‑option* task.

The two tasks share the encoder and the scoring function but differ in candidate
distribution, which is why the project evaluates them separately and why results do not
transfer between them (see `faq/faq_retrieval_report.md` §8).

### 2.2 Design philosophy

1. **Retrieval, not generation.** Answers are looked up and returned *verbatim*; nothing
   is authored at runtime. This makes the system auditable and prevents hallucinated
   shop policy.
2. **One encoder, one scoring path.** `model.Encoder` is the single implementation of
   tokenization, pooling and normalization; `evaluate.py`, `train.py`, `faq/build_faq.py`,
   `faq/retrieval.py` and `app.py` all import it, so the benchmark path and the chatbot
   path cannot drift apart.
3. **Honesty by construction.** Scores are raw cosines, never rendered as confidence
   percentages; abstention is a first‑class output; dataset overlap and tie policies are
   disclosed rather than hidden.
4. **Reproducibility as a feature.** Every artifact carries SHA‑256 digests of its inputs,
   the pinned checkpoint revision, and the software versions; caches are validated
   against the digest of the knowledge base they were built from.
5. **Answer per message, greet by rule.** Each customer message is retrieved independently
   (`CONTEXT_WINDOW = 1`); context is never accumulated and a retrieved answer is never echoed
   back, so an unanswerable follow-up abstains rather than inheriting the previous topic. Pure
   greetings are handled by a deterministic pre-filter, not by knowledge-base entries, keeping
   the retrieval space policy-only. A false answer is treated as worse than an abstention.

### 2.3 Component responsibilities (conceptual)

- **`prepare_data.py`** turns the raw TSV into two views: (a) *benchmark* groups that
  preserve the source's contiguous 2/2/10 candidate blocks and occurrence IDs, and
  (b) *grouped* views keyed by exact context for auditing and triple expansion. It also
  emits the response bank and the audit report.
- **`model.py`** is the representation layer: text → unit‑norm sentence vector.
- **`evaluate.py`** is the scoring layer for Task A: stream contexts, dot‑product against
  candidates, compute ranking metrics, optionally diff against a saved baseline.
- **`train.py`** is the adaptation layer: margin‑ranking fine‑tuning of the encoder with
  validation‑only checkpoint selection.
- **`faq/*`** is the application‑knowledge layer: audit the raw bank → curate a clean KB →
  cache answer vectors → retrieve + abstain → evaluate/calibrate.
- **`app.py`** is the presentation layer: a deterministic greeting pre-filter, per-message
  retrieval (no accumulated context), model switching, diagnostics, and the verbatim/abstain
  contract.

---

## 3. Level 2 — Mathematical

### 3.1 Encoder and similarity

Let `BERT(·)` be the transformer backbone. For an input text `x` (tokenized, truncated
from the **left** to a max length, see §6), the sentence embedding is the **CLS** token
output, **L2‑normalized**:

$$e(x) \;=\; \frac{h_{[\text{CLS}]}(x)}{\lVert h_{[\text{CLS}]}(x)\rVert_2} \;\in\; \mathbb{R}^{512}, \qquad \lVert e(x)\rVert_2 = 1$$

Because both sides are unit vectors, the scoring function is exactly the **cosine
similarity**, computed as a dot product:

$$s(x, y) \;=\; e(x)^{\top} e(y) \;\in\; [-1, 1]$$

Contexts use max length 256; responses/answers use 128. No query instruction is
prepended. (Code: `model.Encoder.embed`, `model.Encoder.encode`.)

### 3.2 Task A metrics (ranking)

For a group with candidate scores `scores` and binary `labels`, let `ranks` be the
1‑based positions of the relevant candidates after sorting by score with the
**pessimistic tie policy** (equal scores ordered negative‑first, §6). With `n = |ranks|`:

$$\text{Recall@}k \;=\; \frac{1}{n}\sum_{r \in \text{ranks}} \mathbf{1}[r \le k]$$

$$\text{MRR@10} \;=\; \begin{cases} 1/r_1 & r_1 \le 10 \\ 0 & \text{otherwise} \end{cases}$$

$$\text{MAP} \;=\; \frac{1}{n}\sum_{i=1}^{n} \frac{i}{r_i}$$

Each ECD group has exactly **one** positive, so `n = 1` and `MAP` collapses to `1/r_1`,
i.e. **MAP ≡ MRR** on this benchmark (visible in every `metrics.json` where the two are
equal). With one positive, Recall@1 is the hit rate. (Code: `evaluate.metrics`.)

### 3.3 Training objective and optimization (Task A adaptation)

A training example is a triple `(q, pos, neg)`: context, correct response, hard negative.
The loss is the **margin ranking loss**:

$$\mathcal{L} \;=\; \mathbb{E}_{(q,pos,neg)}\Big[\,\operatorname{relu}\big(m - s(q,pos) + s(q,neg)\big)\Big], \qquad m = 0.2$$

It pushes the positive's cosine above the negative's by at least the margin `m`. Only the
encoder weights change; pooling, formatting, ranking and the initialization are fixed.

Optimization details (all in `train.py`):

- **Effective batch** = `batch_size × accumulation` = 4 × 8 = 32. The accumulated gradient
  is scaled by `len(items)/window_size` so the final partial window is normalized by its
  actual example count.
- **Mixed precision:** forward under FP16 autocast with a `GradScaler`; validation in FP32.
- **Optimizer:** AdamW, `lr = 1e-5`, `weight_decay = 0.01`.
- **Schedule:** linear warmup over 10% of total steps, then linear decay; the scheduler
  steps only on *successful* optimizer updates (i.e. when the scaler did not skip).
- **Stability:** gradient clipping at global norm 1.0; a non‑finite loss aborts the run.
- **Frozen parameters:** the unused BERT `pooler.*` weights (CLS pooling never reads them);
  all embedding parameters train.

### 3.4 Model selection and the unseen‑context diagnostic

Checkpoint selection uses **validation only**: pick the epoch maximizing validation
Recall@1 over all official two‑candidate groups; exact ties keep the earlier epoch. The
test split never influences selection.

A secondary **unseen‑context** diagnostic reports the same metrics restricted to
validation occurrences whose context text appears **nowhere** in the full training corpus.
It measures generalization to new contexts but does *not* replace the official protocol
and does not select weights. (Code: `train.validate`, `evaluate.comparison`.)

### 3.5 Task B — retrieval and abstention calibration

Let `A ∈ ℝ^{|K|×512}` be the matrix of cached, unit‑norm answer vectors (one row per KB
entry) and `C ∈ ℝ^{N×512}` the encoded query contexts. Scoring is a single matrix product:

$$S \;=\; C\,A^{\top}, \qquad S_{ij} = s(c_i, a_j)$$

Ranking sorts each row of `S` descending with the pessimistic tie policy; top‑k returns
the first `k` entries. The **abstention rule** is a global cut‑off on the best score:

$$\text{answer} \iff \max_j S_{ij} \;\ge\; \theta$$

The threshold `θ` is **calibrated on the development split only**, by a rule fixed before
any held‑out query is scored:

$$\theta \;=\; \tfrac{1}{2}\Big(\,Q_{0.05}\big(\{\max_j S : \text{dev, answerable}\}\big) \;+\; Q_{0.95}\big(\{\max_j S : \text{dev, unanswerable}\}\big)\Big)$$

i.e. the midpoint of the 5th percentile of answerable top similarities and the 95th
percentile of unanswerable top similarities. Because the two distributions overlap, `θ`
is a documented compromise, not a separating boundary. `θ` is **per‑encoder** (the
fine‑tuned model's compressed cosine scale requires its own value) and is read at runtime
from the calibration artifact, never hard‑coded. (Code: `faq/eval_faq.calibrate`,
`faq/retrieval.FAQRetriever.answer`.)

### 3.6 Task B metrics

Retrieval quality over answerable queries (gold rank = position of the best accepted
entry, multi‑gold allowed):

- **Top‑1 accuracy** = mean `1[gold_rank = 1]`
- **MRR** = mean `1/gold_rank`
- **Recall@5** = mean `1[gold_rank ≤ 5]`
- **Coverage** = fraction of answerable queries not abstained

The **no‑answer decision** is scored as a binary classifier whose positive class is
*"the system abstains"*:

$$P = \frac{\#\text{correct abstentions}}{\#\text{correct abstentions} + \#\text{answerable refused}}, \quad
R = \frac{\#\text{correct abstentions}}{\#\text{unanswerable}}, \quad
F_1 = \frac{2PR}{P+R}$$

(Code: `faq/eval_faq.summarize`, `faq/eval_faq.by_category`.)

---

## 4. Level 3 — Code implementation

### 4.1 File → responsibility map

| File | Key symbols | Implements |
|---|---|---|
| `download_data.py` | CLI | sample + full Google‑Drive archive acquisition; manifest |
| `prepare_data.py` | `export_benchmark`, `prepare` | TSV→JSONL, benchmark blocks, SQLite grouping, audit |
| `model.py` | `Encoder.embed`, `Encoder.encode` | normalized CLS bi‑encoder, left truncation |
| `evaluate.py` | `metrics`, `comparison`, `main` | Task A scoring, metrics, frozen‑vs‑tuned diff |
| `train.py` | `sample_training`, `validate`, `plot_history`, `main` | sampling, margin‑ranking loop, selection, checkpoints |
| `faq/audit_responses.py` | CLI | response‑bank statistics (filler vs informative) |
| `faq/build_faq.py` | `load_candidates`, `verify_against_source`, `build_kb`, `main` | KB validation/build + answer‑vector cache + parity check |
| `faq/build_eval.py` | CLI | eval‑set provenance/leakage validation + review doc |
| `faq/retrieval.py` | `serialize_context`, `rank`, `FAQRetriever` | cached answer index, search, abstention, CLI |
| `faq/eval_faq.py` | `calibrate`, `score_rows`, `summarize`, `compare`, `main` | Task B eval, calibration, comparison |
| `app.py` | `ChatEngine`, `greeting_reply`, `build_ui`, `read_threshold`, `main` | Gradio chatbot, per-message retrieval, greeting pre-filter, diagnostics |
| `tests/*.py` | 22 tests | contract checks for pipeline, training, retrieval, app |

### 4.2 Data pipeline — `prepare_data.py`

- `export_benchmark(raw, output, compact)` reads each raw split as **contiguous blocks**
  of the protocol size (train/valid = 2, test = 10). It *rejects* any block whose labels
  are not `[1, 0, …]` or whose context differs across rows, guaranteeing the official
  candidate protocol. Each accepted block becomes one record with
  `context_id = f'{split}-{occurrence:07d}'`, `turns`, `context = '\n'.join(turns)`, and
  `candidates` in source order. Repeated context text therefore yields *distinct*
  occurrence IDs — the distinction the benchmark depends on.
- `prepare(raw, output, compact)` loads every row into a temporary **SQLite** table keyed
  by `cid = sha256(json(turns))` so full‑corpus grouping fits in memory. It validates
  labels ∈ {0,1} and non‑empty fields, then, per distinct context (in `cid` order), emits
  the grouped `<split>.jsonl` (candidates in original `rowid` order), the expanded
  `train_triples.jsonl` (all `pos × (neg − positives)` pairs), the deduplicated
  `responses.jsonl` (distinct train positives), and accumulates `audit.json`
  (row counts, sha256, context counts, candidate/positive histograms,
  `contradictory_responses`, `duplicate_rows`, and exact train/valid/test overlap).
- `--compact-word-spaces` is an optional preprocessing variant; it changes text, so it must
  stay fixed across baseline and fine‑tuned runs.

### 4.3 Encoder — `model.py`

`Encoder.__init__` loads tokenizer + `AutoModel`, calls `.eval()`, and sets
`tokenizer.truncation_side = 'left'` (retain the latest conversation turns).
`Encoder.embed(texts, max_length)` tokenizes with padding + truncation and returns
`normalize(last_hidden_state[:, 0])` — CLS pooling + L2 normalization (§3.1).
`Encoder.encode(...)` batches under `@torch.inference_mode()` and concatenates on CPU.

### 4.4 Benchmark evaluation — `evaluate.py`

`metrics(scores, labels)` sorts by `(-score, label, index)` — the **pessimistic tie
policy** — then derives Recall@k / MRR@10 / MAP (§3.2). `main` streams contexts one group
at a time (never caching the whole corpus in GPU memory), dot‑products context against
its candidates, writes `predictions.jsonl` (scores in candidate order) and `metrics.json`
(data sha256, model commit, versions, config, GPU, peak VRAM, tie/pooling/truncation
policy). With `--training-data` + `--baseline-predictions` it first asserts the baseline
used the *same* test data (matching sha256), then `comparison(...)` aggregates saved
predictions into frozen‑vs‑fine‑tuned metrics over `all` and `unseen` scopes plus absolute
improvements — no new inference, no selection.

### 4.5 Training — `train.py`

- `sample_training(path, size, seed)` scans all original two‑candidate groups, drops groups
  whose negative is labelled positive *anywhere* for the same context (global false
  negatives), deduplicates triples, then reservoir‑samples `size` examples without
  replacement (seed 42). `--full` keeps all eligible triples.
- `validate(encoder, path, contexts, margin)` re‑uses `evaluate.metrics` plus ranking‑loss /
  similarity‑gap / margin‑satisfied statistics, split into `all` and `unseen`
  (contexts absent from the training corpus), in FP32 eval mode.
- The loop (§3.3): FP16 autocast margin loss; first‑batch **gradient health** verification
  (finite, non‑zero branch grads; no missing embedding grads; an actual parameter update);
  accumulation with window normalization; `GradScaler` + clip 1.0; scheduler step on
  successful update (logged to `optimizer_steps.jsonl`); per‑epoch `validate`,
  `history.json`, `curves.png`; `epoch_*` and `best_model` saves (best by validation R@1);
  final **checkpoint reload** check (finite, 512‑dim); `--final-test` spawns `evaluate.py`
  in a subprocess to score the selected checkpoint once on the official test groups.

### 4.6 FAQ knowledge base — `faq/audit_responses.py`, `faq/build_faq.py`

- `audit_responses.py` measures the raw 109,038‑response bank (duplication, length, template
  families, filler vs information‑bearing classes, topic coverage, junk/privacy signals)
  to justify curation; output `response_bank_audit.{json,md}`.
- `build_faq.py` `load_candidates` checks unique group IDs, known categories and non‑empty
  text; `verify_against_source` re‑derives each candidate from `benchmark_train.jsonl`
  (exactly one positive, positive text and context match, question is the last turn);
  `build_kb` assigns `faq-001…` and stores `question`, verbatim `answer`,
  `retrieval_text` (= answer), `source`, `source_id`. It then encodes all answers with the
  shared `Encoder`, asserts finiteness and unit norm, reloads the checkpoint and re‑encodes
  three probes (agreement ≤ 1e‑5), and writes `results/faq/faq_embeddings_<tag>.pt` with the
  payload schema `{faq_ids, embeddings, kb_sha256, model, max_length, pooling}` plus a
  `.json` provenance record. `--parity-groups` cross‑checks `Encoder` scores against an
  `evaluate.py` run (≤ 1e‑5).

### 4.7 Retrieval engine — `faq/retrieval.py`

- `serialize_context(turns)` = `'\n'.join(stripped turns)`, **no speaker tokens** — the ECD
  convention the encoder was trained on.
- `rank(scores, gold)` sorts by `(-score, i in gold, i)` — pessimistic ties.
- `FAQRetriever.__init__` reads the KB, hashes it (`kb_sha256`), and obtains the answer
  matrix via `_answer_matrix()`: load the cached `.pt` and `_check` it (matching
  `kb_sha256`, `faq_ids` order, `model`, `max_length`, `pooling`, row count) or encode and
  cache once. `check_unit` enforces finite unit rows (drift ≤ 1e‑4). The encoder is a lazy
  property, so a valid cache makes the retriever model‑free.
- `similarity(C) = C @ matrix.T`; `search/_hits` rank and attach `faq_id`, verbatim
  `answer`, `category`, `source`, `source_id`, and the abstention flag;
  `answer(turns, top_k, threshold)` returns either the stored answer verbatim (plus
  provenance and alternatives) or `ABSTENTION_MESSAGE`. `threshold` is mandatory and must
  come from the dev calibration artifact.

### 4.8 FAQ evaluation & calibration — `faq/build_eval.py`, `faq/eval_faq.py`

- `build_eval.py` validates the authored query set: provenance tags, and rejection of any
  query that equals/contains/is‑contained‑in a KB question, KB answer, or any source ECD
  context (no leakage); emits `faq_eval.jsonl` + readable `faq_eval_review.md`.
- `eval_faq.py` encodes all queries, `calibrate(...)` fixes `θ` from the **dev split only**
  (asserting exactly 38 answerable + 10 unanswerable), `score_rows` records gold rank /
  top‑1 / abstention per query, `summarize` and `by_category` produce §3.6 metrics, and
  `compare(...)` writes the frozen‑vs‑fine‑tuned table only if both runs share the same KB
  and eval digests. Outputs: `results/faq/retrieval-eval/<tag>/{metrics,predictions,
  examples}.json*` and `comparison.json`.

### 4.9 Chatbot — `app.py`

- `read_threshold(tag)` loads `θ` from `results/faq/retrieval-eval/<tag>/metrics.json`
  (`abstention.threshold`, `split == 'dev'`) and raises a named, actionable error if absent
  — the app cannot drift from the reported experiment.
- `ChatEngine` builds one `FAQRetriever` per tag at startup (cached matrix; encoder lazy),
  warms both encoders once, and serializes inference with a `threading.Lock` (Gradio runs
  handlers in a thread pool). Missing checkpoint / stale cache / absent threshold raise
  `ModelError`; nothing is substituted.
- `greeting_reply(text)` is a deterministic pre-filter that runs **before** retrieval. A
  message whose characters decompose entirely into known greeting/acknowledgement tokens
  (`你好`, `在吗`, `谢谢`, `再见`, `好的`, plus punctuation) gets a canned reply and never
  reaches the encoder; any other character returns `None`, so the message is retrieved as
  usual. This keeps the policy-only knowledge base free of chitchat entries — which, when
  trialled, turned short generic replies into false-answer magnets for off-topic and junk
  inputs — while a real question such as `你好，请问可以退货吗` is never short-circuited.
- `respond(message, history, turns, tag, diagnostics)` retrieves **per message**: with
  `CONTEXT_WINDOW = 1` only the customer's current message is encoded, prior customer turns
  are never concatenated, and a retrieved answer is never echoed back into the context (a
  stored answer is itself a knowledge-base entry, so echoing it pinned every later retrieval
  to the previous answer). An unanswerable follow-up therefore abstains instead of inheriting
  the previous turn's topic. The visible Gradio history still shows the whole conversation and
  is separate from the retrieval context; `reset()` clears both together. The optional
  diagnostics panel shows top-3 ids/categories/previews and **raw cosine values** beside the
  active `θ`, labelled as retrieval scores — never percentages.
- `build_ui` wires the Gradio Blocks (chat, examples, model radio, diagnostics checkbox,
  status/panel markdown); `main` parses `--device/--host/--port/--top-k/--lazy` and launches
  on `127.0.0.1` with `share=False`.

### 4.10 Tests — `tests/`

22 unit tests pin the contract without a browser or GPU‑heavy work: benchmark occurrence
separation, grouping/audit/contradictions, metrics & pessimistic ties, sampling filters,
saved‑prediction unseen comparison, cached‑index reuse & stale‑cache rejection, ECD
serialization, verbatim answers & fixed abstention, threshold provenance, per‑model
isolation, context growth, reset, and the missing‑checkpoint error.

---

## 5. Artifact & dataflow map

| Artifact | Produced by | Consumed by |
|---|---|---|
| `data/raw/**` | `download_data.py` | `prepare_data.py` |
| `data/processed/full/benchmark_*.jsonl` | `prepare_data.export_benchmark` | `evaluate.py`, `train.py`, `faq/build_faq.verify_against_source` |
| `data/processed/full/{train,valid,test}.jsonl`, `train_triples.jsonl`, `responses.jsonl`, `audit.json` | `prepare_data.prepare` | audits, `faq/audit_responses.py` |
| `models/bge-small-zh-v1.5/` | manual `hf download` (pinned revision) | frozen baseline, `frozen` tag |
| `results/baseline-cuda/test/{metrics,predictions}.jsonl` | `evaluate.py` | `train.py --final-test` comparison |
| `results/finetune-full-cluster-*/best_model/` | `train.py` | `finetuned` tag, `faq/build_faq.py`, `app.py` |
| `results/finetune-full-cluster-*/test/comparison.json` | `evaluate.comparison` | report (Task A results) |
| `faq/faq_kb.jsonl` | `faq/build_faq.build_kb` | `faq/retrieval.py`, `faq/eval_faq.py`, `app.py` |
| `results/faq/faq_embeddings_<tag>.pt` | `faq/build_faq.py` / `FAQRetriever._answer_matrix` | `faq/retrieval.py`, `app.py` |
| `results/faq/retrieval-eval/<tag>/metrics.json` | `faq/eval_faq.py` | `app.read_threshold` (θ), report (Task B results) |
| `faq/faq_eval.jsonl` | `faq/build_eval.py` | `faq/eval_faq.py` |

---

## 6. Invariants (the contract the whole system obeys)

1. **Single encoder path.** Tokenizer, normalized CLS pooling, L2 norm, left truncation
   (256 context / 128 response), no query instruction — identical everywhere.
2. **Verbatim answers.** KB answers are returned unchanged; never rewritten, summarized or
   extended; never presented as live shop policy.
3. **Per-message retrieval, no speaker tokens.** Each customer message is encoded on its own
   (`CONTEXT_WINDOW = 1`) via `'\n'.join(stripped turns)`, never accumulated, and a retrieved
   answer is never echoed back into the context — so an unanswerable follow-up abstains instead
   of inheriting the previous topic. Left truncation still caps a long message at 256 tokens.
   Pure greetings/acknowledgements are answered by a deterministic pre-filter before retrieval,
   never by a knowledge-base entry.
4. **Pessimistic ties.** Equal scores rank non‑gold/negative first, in both tasks.
5. **Scores are cosines, not probabilities.** Never displayed as confidence percentages.
6. **Threshold provenance.** `θ` is read from the dev‑calibration artifact per encoder; a
   missing/stale artifact is an error, never a silent fallback.
7. **Cache integrity.** Answer matrices are validated against `kb_sha256`, id order, model,
   max length, pooling and unit norm on every load.
8. **Test never selects weights.** Validation selects the checkpoint; the test split is
   scored once, afterwards.
9. **Reproducibility metadata.** Data/KB/eval SHA‑256, checkpoint revision/weights hash,
   and software versions accompany every reported number.
10. **Read‑only checkpoints.** Nothing in `faq/` or `app.py` trains or mutates a checkpoint.

---

## 7. Diagram blueprint

Three figures cover the system. Boxes = components; arrows = data/score flow. Use these
specs to draw the report figures (Mermaid below; render or redraw as needed).

### Figure 1 — End‑to‑end pipeline

```mermaid
flowchart LR
  A[Raw ECD TSV<br/>download_data] --> B[prepare_data<br/>benchmark_*.jsonl + audit]
  B --> C[model.Encoder<br/>normalized CLS, left-trunc]
  C --> D[evaluate.py<br/>frozen baseline]
  C --> E[train.py<br/>margin ranking]
  E --> F[best_model]
  D --> G[comparison.json<br/>frozen vs tuned]
  F --> G
  F --> H[faq/build_faq<br/>38-entry KB + answer cache]
  H --> I[faq/retrieval.FAQRetriever<br/>cosine top-k + abstain]
  I --> J[faq/eval_faq<br/>calibrate theta + metrics]
  J --> K[app.py Gradio chatbot]
  I --> K
```

### Figure 2 — Bi‑encoder training (Task A)

```mermaid
flowchart LR
  Q[context c<br/>256 tok] --> E1[BERT] --> N1[L2 norm] --> VQ[e(c)]
  P[positive resp<br/>128 tok] --> E2[BERT shared] --> N2[L2 norm] --> VP[e(pos)]
  Ng[negative resp<br/>128 tok] --> E3[BERT shared] --> N3[L2 norm] --> VN[e(neg)]
  VQ & VP --> S1[dot s(q,pos)]
  VQ & VN --> S2[dot s(q,neg)]
  S1 & S2 --> L[margin loss relu(m - s+ + s-)]
  L --> OPT[AdamW + FP16 scaler + clip]
  OPT --> VAL[validate: val R@1 selects epoch]
```

### Figure 3 — Retrieval / chatbot inference (Task B)

```mermaid
flowchart LR
  M[customer message] --> G{pure greeting?<br/>greeting_reply}
  G -- yes --> GR[canned greeting<br/>no retrieval]
  G -- no --> CTX[current message only<br/>CONTEXT_WINDOW = 1]
  CTX --> ENC[Encoder e(c)<br/>256 tok, L2]
  KB[(38 cached answer vectors A<br/>unit norm, kb_sha256-validated)] --> DOT[S = C A^T cosine]
  ENC --> DOT
  DOT --> RANK[rank top-k, pessimistic ties]
  RANK --> THR{max S >= theta?}
  THR -- yes --> ANS[stored answer verbatim<br/>+ category/source/id]
  THR -- no --> ABS[fixed abstention message]
  ANS --> UI[Gradio chat + diagnostics]
  ABS --> UI
  GR --> UI
```

**What each box means** (for the figure caption): the encoder is shared and frozen at
inference; the answer matrix is encoded once and cached; `θ` is the dev‑calibrated cut‑off;
there is **no feedback edge** — each message is encoded on its own (`CONTEXT_WINDOW = 1`, no
accumulated context, no echoed answers), and a pure greeting is answered by the deterministic
pre-filter before it ever reaches the encoder.

---

## 8. Methodology section (report‑ready)

> Suggested structure for the assignment document's methodology; each bullet maps to the
> artifacts and formulas above.

**8.1 Dataset.** Source: official ECD (Zhang et al., COLING 2018), full archive from the
authors' release; splits train/valid/test = 1,000,000 / 10,000 / 10,000 rows = 500,000 /
5,000 / 1,000 candidate groups (2/2/10 candidates, one positive each). Preprocessing:
UTF‑8‑sig TSV parse, label/empty validation, segmentation spaces retained, turns joined by
newline without speaker labels; benchmark groups preserve source occurrence boundaries
(`prepare_data.export_benchmark`); SQLite grouping by exact context hash for audit
(`prepare_data.prepare`). Split strategy: official splits kept; exact cross‑split overlap
reported, not removed (`audit.json`, `DATA_FINDINGS.md`).

**8.2 Model.** Bi‑encoder `BAAI/bge-small-zh-v1.5` (pinned revision
`7999e1d3…`), 23.95 M parameters (23.69 M trainable; unused BERT pooler frozen).
Representation: normalized CLS pooling, L2 unit vectors in ℝ^512; left truncation 256/128;
no query instruction (§3.1, Figure 2).

**8.3 Experimental setup.** Hardware: local RTX 3060 Laptop (baseline/pilot/FAQ eval) and
cluster RTX 5090 (full training); software: torch 2.12.0+cu126 / 2.7.1+cu128, transformers
5.10.2 / 4.57.6, Python 3.13/3.12 (recorded per run). Hyperparameters: margin 0.2, AdamW
lr 1e‑5 wd 0.01, batch 4 × accum 8 (effective 32), 3 epochs, 10% linear warmup + linear
decay, FP16 autocast + GradScaler, grad clip 1.0, seed 42 (§3.3).

**8.4 Optimization process.** Margin‑ranking objective (§3.3); gradient‑health verification
on the first batch; per‑epoch validation with ranking loss / similarity gap / margin
satisfaction; validation‑R@1 checkpoint selection; LR schedule logged per optimizer step;
training curves in `curves.png` (`history.json`, `optimizer_steps.jsonl`).

**8.5 Evaluation protocol.** Task A: official candidate protocol, metrics Recall@1/5,
MRR@10, MAP with pessimistic ties; frozen‑vs‑fine‑tuned comparison plus unseen‑context
diagnostic (`evaluate.comparison`). Task B: 38‑entry KB, 96 authored queries (48 dev / 48
held‑out; 38 answerable + 10 unanswerable per split; multi‑gold accepted; leakage‑checked);
top‑1 / MRR / Recall@5 / coverage and no‑answer P/R/F1; `θ` calibrated on dev only and
applied unchanged to held‑out (§3.5–3.6).

**8.6 Application.** Retrieval chatbot: a deterministic pre-filter answers pure greetings; every other
message is encoded **on its own** (`CONTEXT_WINDOW = 1`, no accumulated context) → encoder → cosine against cached
answer matrix → verbatim answer or abstention; per‑encoder `θ` read from the calibration
artifact; diagnostics show raw cosines; all invariants of §6 enforced and unit‑tested.

---

## 9. Symbol glossary

| Symbol | Meaning |
|---|---|
| `c`, `q` | dialogue context (query side), serialized turns |
| `x`, `y` | generic texts |
| `e(·)` | unit‑norm CLS sentence embedding, ℝ^512 |
| `s(·,·)` | cosine similarity = dot product of unit vectors |
| `m` | margin (0.2) |
| `𝓛` | margin ranking loss |
| `A`, `C`, `S` | answer matrix, context matrix, similarity matrix |
| `θ` | dev‑calibrated abstention threshold (per encoder) |
| `K` | curated 38‑entry FAQ knowledge base |
| `ranks`, `r_1` | 1‑based positions of relevant candidates; best relevant rank |
| `Q_p` | p‑th empirical quantile |
