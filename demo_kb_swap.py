# Knowledge-base swap demo: same encoder + same questions, two different answer bases.
#
# Shows the project's core claim: knowledge lives in the KB, the fine-tuned encoder is
# only the matcher.  "Before" = a generic filler KB (greetings/acknowledgements) -> policy
# questions get no useful answer (abstain or useless filler).  "After" = dropping in a
# specific hard-coded store-policy KB -> the SAME questions return the correct verbatim
# policy.  No retraining; each KB is re-encoded in seconds via rebuild=True.
#
# The shipped abstention threshold (dev-calibrated on the 38-entry KB) is reused only to
# decide "would the bot answer?"; for a real deployment theta must be recalibrated per KB.
#
# Run:  .\.venv\Scripts\python.exe demo_kb_swap.py
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'faq'))

from retrieval import FAQRetriever, MODELS        # noqa: E402

THETA = 0.432726          # shipped fine-tuned threshold (results/faq/retrieval-eval/finetuned)
CACHE_DIR = ROOT / 'results/faq/demo_kb_swap'
CACHE_DIR.mkdir(parents=True, exist_ok=True)

QUESTIONS = [
    ('满多少钱包邮', 's-002'),
    ('今天下单什么时候能发货', 's-001'),
    ('收到货不满意几天内可以退', 's-003'),
    ('退货之后钱多久能到账', 's-004'),
    ('收到货破损了怎么办', 's-008'),
    ('可以开发票吗', 's-006'),
]

KBS = [
    ('GENERIC (filler, no real info)', ROOT / 'demo_kb_swap/kb_generic.jsonl', 'generic'),
    ('SPECIFIC (hard-coded store policy)', ROOT / 'demo_kb_swap/kb_store_policy.jsonl', 'store'),
]


def run(kb_path, tag):
    retriever = FAQRetriever(model=MODELS['finetuned'], device='cpu', kb_path=kb_path,
                             tag=tag, cache_path=CACHE_DIR / f'faq_embeddings_{tag}.pt',
                             rebuild=True)
    out = {}
    for q, _ in QUESTIONS:
        res = retriever.answer([q], top_k=3, threshold=THETA)
        top = res['similarity']
        out[q] = {'answered': res['answered'], 'faq_id': res['faq_id'], 'score': top,
                  'text': (res['message'] or '')[:40]}
    return out


results = {tag: run(kb, tag) for _, kb, tag in KBS}

print('=' * 100)
print('KB SWAP DEMO  (fine-tuned encoder, theta=%.6f reused; ranking is the drop-in property)' % THETA)
print('=' * 100)
for q, expect in QUESTIONS:
    g = results['generic'][q]
    s = results['store'][q]
    print(f'\nQ: {q}')
    print(f'  GENERIC : answered={g["answered"]!s:5} top={g["faq_id"]} score={g["score"]:.3f}  -> {g["text"]}')
    print(f'  STORE   : answered={s["answered"]!s:5} top={s["faq_id"]} score={s["score"]:.3f}  -> {s["text"]}')
    ok = (s['faq_id'] == expect) and s['answered']
    print(f'  verdict : store KB returns the correct hard-coded entry ({expect}) = {ok}; '
          f'generic KB useful = {g["answered"] and g["faq_id"] == expect}')

gen_useful = sum(1 for q, e in QUESTIONS if results['generic'][q]['answered'] and results['generic'][q]['faq_id'] == e)
store_correct = sum(1 for q, e in QUESTIONS if results['store'][q]['answered'] and results['store'][q]['faq_id'] == e)
print('\nSUMMARY: generic KB useful answers %d/%d ; specific KB correct answers %d/%d'
      % (gen_useful, len(QUESTIONS), store_correct, len(QUESTIONS)))
