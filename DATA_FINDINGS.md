# ECD inspection (December 2, 2026)

Downloaded the full archive from the authors' linked Google Drive release and
validated every label, nonempty field and original candidate block.

| Split | Raw rows | Original candidate groups | Unique exact contexts |
|---|---:|---:|---:|
| Train | 1,000,000 | 500,000 (2 candidates) | 386,478 |
| Validation | 10,000 | 5,000 (2 candidates) | 4,723 |
| Test | 10,000 | 1,000 (10 candidates) | 969 |

Each original group has one positive. Repeated context text does not identify a
unique benchmark occurrence. Use `benchmark_*.jsonl` to preserve this distinction.

Exact context overlap: train/validation 1,506; train/test 322; validation/test 29.
Exact duplicate labeled rows: train 110,160; validation 174; test 20.
Grouping globally by context reveals 2,141 train and 28 validation
context-response texts with both labels; test has none. These are audit findings,
not automatic evidence that each original candidate group is malformed.

The official GitHub sample train and validation files are byte-identical. Never
use their comparison to estimate generalization. Full-corpus evaluation preserves
the official splits, with overlap disclosed; a separate disjoint evaluation could
be added later as an explicitly different experiment.

The original files have segmentation spaces and tab-separated turns without
speaker labels. Default preprocessing retains spaces and does not infer speakers.
The response bank contains training positives only, and still needs demo filtering.

The CPU five-context BGE smoke test completed successfully. Its scores are a
pipeline check, not a full-corpus result. Exact numerical results, model commit,
software versions and configuration are in `results/sample-smoke/metrics.json`.
The environment used PyTorch 2.12.0+cpu and Transformers 5.10.2.

The frozen baseline also completed on all 1,000 original test groups on CPU:
Recall@1 **0.118**, Recall@5 **0.376**, MRR@10 **0.276479**, MAP **0.276479**.
Results are in `results/baseline/test/metrics.json`, with candidate scores in
`predictions.jsonl`. This is the first fixed configuration, without tuning:
segmentation spaces retained, normalized CLS, no query instruction, left
truncation, context length 256 and response length 128. The checkpoint commit is
`7999e1d3359715c523056ef9478215996d62a620`. Do not select settings using test scores.

## Local CUDA baseline (December 4, 2026)

RTX 3060 Laptop GPU (6 GB), driver 576.83; project `.venv` uses PyTorch
2.12.0+cu126 with the existing Transformers 5.10.2. GPU matrix multiplication
passed. Both full splits completed with the original checkpoint and settings.

| Split | Groups | R@1 | R@5 | MRR@10 / MAP | Seconds |
|---|---:|---:|---:|---:|---:|
| Validation | 5,000 | 0.6986 | 1.0000 | 0.8493 | 41.05 |
| Test | 1,000 | 0.1180 | 0.3760 | 0.276479 | 8.42 |

Validation has two candidates per group; test has ten, so scores are not directly
comparable. GPU test metrics exactly match the CPU baseline. Peak PyTorch
allocated memory was 106 MB (validation) / 128 MB (test), excluding driver memory.
Results, predictions and environment snapshot are in `results/baseline-cuda/`.
Full-parameter pilot results follow below.

## Full-parameter pilot (December 4, 2026)

The specified margin-ranking adaptation is a good fit for the research question:
the encoder weights change while pooling, formatting, ranking and the checkpoint
initialization stay fixed. No alternative retrieval method or head was added.

Of 500,000 original training groups, 5,037 have negatives labeled positive for
the same context elsewhere in training; 3,355 further triples are duplicates.
The resulting pool contains 491,608 eligible triples. Seed-42 reservoir sampling
selected 5,000 without replacement; original IDs and texts are saved in
`results/finetune-pilot/sample.jsonl`. Raw and benchmark files were preserved.

The separate 256-example smoke run passed finite/nonzero branch gradients, no
missing embedding-parameter gradients, actual parameter updates, validation,
checkpoint save/reload, and the 512-dimensional embedding check. Its peak allocated
VRAM was 647.7 MB. The pilot initialized fresh from the pinned original model.

| Model / epoch | Training loss | Validation loss | Validation R@1 | MRR | Unseen R@1 |
|---|---:|---:|---:|---:|---:|
| Frozen baseline | — | 0.14021 | 0.6986 | 0.8493 | 0.70338 |
| Epoch 1 | 0.11848 | 0.09814 | 0.8056 | 0.9028 | 0.80701 |
| Epoch 2 | 0.09016 | 0.08907 | 0.8238 | 0.9119 | 0.82408 |
| Epoch 3 (selected) | 0.07955 | 0.08629 | 0.8282 | 0.9141 | 0.82842 |

Validation uses all 5,000 official two-candidate occurrences; the unseen-context
diagnostic uses 3,223 occurrences absent from the entire original training corpus.
Recall@1 improved by 12.96 percentage points overall and about 12.50 points on
unseen contexts. This is validation evidence from one seed, not a claim about
ten-candidate test performance or independent runs. No fine-tuned model was
evaluated on the test set. Exact context exclusion does not remove near duplicates.

At the selected epoch, mean positive/negative cosine similarities were
0.33695/0.13489, the mean gap was 0.20206, and 48.42% satisfied margin 0.2
(baseline gap 0.07621 and margin satisfaction 19.12%). Lower absolute cosine scores
are compatible with improved relative ranking. Train loss includes training-mode
dropout and evolving weights; validation loss uses eval mode and epoch-end weights.

There were 471 successful optimizer updates, 157 per epoch. Training throughput
was 93 triplets/s, around 54 seconds per epoch, excluding validation and setup.
Peak allocated VRAM was 647.6 MB, comfortably within the RTX 3060's 6 GB; CUDA
driver/context memory is additional. Batch 4, accumulation 8 and all proposed
hyperparameters were retained. The model has 23,953,920 total parameters and
23,691,264 trainable embedding parameters. The 262,656 unused BERT pooler
parameters were frozen because CLS pooling does not consume them. This is the
only parameter exclusion; there were no substantive protocol deviations.

Checkpoint: `results/finetune-pilot/best_model/`. Configuration, hashes, sample,
environment snapshot, baseline validation, full per-epoch statistics, gradient
checks, checkpoint reload check and `curves.png` are alongside it. Five pipeline
and sampling tests pass. No larger training or hyperparameter search was launched.

Raw hashes and full histograms are recorded in `data/processed/full/audit.json`;
archive provenance is in `data/raw/full/download_manifest.json`. These generated
files are ignored by Git, so retain them when transferring experiments.
