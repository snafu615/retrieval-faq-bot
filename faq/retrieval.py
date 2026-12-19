"""FAQ retrieval engine over the curated 38-entry knowledge base.

The encoder is imported from the project's model.py, so the tokenizer, normalized
CLS pooling, L2 normalization, left truncation and the absence of a query
instruction are exactly the benchmark path in evaluate.py. Answer vectors are
encoded once, cached on disk in the payload schema written by faq/build_faq.py and
reused for every request; scoring is a NumPy matrix product over 38 unit vectors,
so no vector database or external service is involved.

Checkpoints are opened read-only and nothing is trained here.
"""
import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

KB_PATH = ROOT / 'faq/faq_kb.jsonl'
CACHE_DIR = ROOT / 'results/faq'
MODELS = {'frozen': ROOT / 'models/bge-small-zh-v1.5',
          'finetuned': ROOT / 'results/finetune-full-cluster-242280/best_model'}
CONTEXT_MAX_LENGTH = 256   # the trained configuration, identical to evaluate.py
RESPONSE_MAX_LENGTH = 128
POOLING = 'normalized CLS'
ABSTENTION_MESSAGE = ('抱歉，当前知识库中没有与这个问题可靠匹配的答案。'
                      '为了避免提供错误的信息，我不作推测；'
                      '可以补充商品名称或更具体的问题后再问一次。')


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path):
    with Path(path).open(encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def serialize_context(turns):
    """ECD turn serialization: stripped turns joined by newlines, no speaker tokens."""
    if isinstance(turns, str):
        turns = [turns]
    turns = [str(t).strip() for t in turns]
    if not turns or any(not t for t in turns):
        raise ValueError('turns must contain at least one nonempty message')
    return '\n'.join(turns)


def check_unit(matrix, label):
    """Cached and freshly encoded answers must both be finite unit vectors."""
    if not np.isfinite(matrix).all():
        raise ValueError(f'{label}: non-finite answer embeddings')
    drift = float(np.abs(np.linalg.norm(matrix, axis=1) - 1).max())
    if drift > 1e-4:
        raise ValueError(f'{label}: answer embeddings are not unit length (max drift {drift:.2e})')
    return drift


def rank(scores, gold=()):
    """Order candidate indices by score; ties put non-gold entries first.

    This is the pessimistic tie policy of evaluate.py, so an equal score is never
    counted as a hit just because the knowledge-base entry comes first.
    """
    gold = set(gold)
    return sorted(range(len(scores)), key=lambda i: (-scores[i], i in gold, i))


class FAQRetriever:
    """Answer-side index plus the query encoder shared by every request."""

    def __init__(self, model=MODELS['finetuned'], device='cpu', revision=None, kb_path=KB_PATH,
                 tag='finetuned', cache_path=None, context_max_length=CONTEXT_MAX_LENGTH,
                 response_max_length=RESPONSE_MAX_LENGTH, batch_size=32, rebuild=False):
        self.model = str(model)
        self.device = device
        self.revision = revision
        self.tag = tag
        self.kb_path = Path(kb_path)
        self.cache_path = Path(cache_path) if cache_path else CACHE_DIR / f'faq_embeddings_{tag}.pt'
        self.context_max_length = context_max_length
        self.response_max_length = response_max_length
        self.batch_size = batch_size
        self.rebuild = rebuild
        self._encoder = None
        self.entries = read_jsonl(self.kb_path)
        if not self.entries:
            raise ValueError(f'{self.kb_path} holds no FAQ entries')
        self.kb_sha256 = sha256(self.kb_path)
        self.matrix, self.norm_drift = self._answer_matrix()

    @property
    def encoder(self):
        """Loaded on first use: a valid cache makes the retriever model-free."""
        if self._encoder is None:
            from model import Encoder
            self._encoder = Encoder(self.model, self.device, self.revision)
        return self._encoder

    def _answer_matrix(self):
        """Load the cached answer matrix, or encode the answers and cache them once."""
        import torch
        ids = [e['faq_id'] for e in self.entries]
        if self.cache_path.exists() and not self.rebuild:
            payload = torch.load(self.cache_path, map_location='cpu', weights_only=True)
            self._check(payload, ids)
            matrix = payload['embeddings'].numpy().astype('float32')
            return matrix, check_unit(matrix, self.cache_path.name)
        started = time.perf_counter()
        vectors = self.encoder.encode([e['retrieval_text'] for e in self.entries],
                                      self.response_max_length, self.batch_size)
        matrix = vectors.numpy().astype('float32')
        drift = check_unit(matrix, 'encoded answers')
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({'faq_ids': ids, 'embeddings': vectors, 'kb_sha256': self.kb_sha256,
                    'model': self.model, 'max_length': self.response_max_length,
                    'pooling': POOLING}, self.cache_path)
        self._describe(matrix, drift, time.perf_counter() - started)
        return matrix, drift

    def _describe(self, matrix, drift, seconds):
        """Provenance beside a cache built here; build_faq.py's richer record is kept as is."""
        import torch
        path = self.cache_path.with_suffix('.json')
        if path.exists() and 'written_by' not in json.loads(path.read_text(encoding='utf-8')):
            return   # faq/build_faq.py already wrote a richer record for this cache
        weights = Path(self.model) / 'model.safetensors'
        path.write_text(json.dumps(
            {'tag': self.tag, 'kb': str(self.kb_path), 'kb_sha256': self.kb_sha256,
             'entries': len(self.entries), 'model': self.model,
             'model_weights_sha256': sha256(weights) if weights.exists() else None,
             'device': self.device,
             'gpu': torch.cuda.get_device_name(self.encoder.device)
             if self.encoder.device.type == 'cuda' else None,
             'max_length': self.response_max_length, 'pooling': POOLING,
             'truncation': self.encoder.tokenizer.truncation_side,
             'embedding_shape': list(matrix.shape), 'embedding_dtype': str(matrix.dtype),
             'norm_max_drift': round(drift, 9), 'seconds': round(seconds, 2),
             'torch': torch.__version__, 'python': platform.python_version(),
             'written_by': 'faq/retrieval.py'}, indent=2), encoding='utf-8')

    def _check(self, payload, ids):
        """Reject a cache that does not describe this knowledge base and encoder."""
        if payload.get('kb_sha256') != self.kb_sha256:
            raise ValueError(f'{self.cache_path.name} was built from a different knowledge base')
        if payload.get('faq_ids') != ids:
            raise ValueError(f'{self.cache_path.name} does not follow the knowledge-base order')
        if payload.get('model') != self.model:
            raise ValueError(f"{self.cache_path.name} was built from {payload.get('model')!r}, "
                             f'not {self.model!r}; pass --rebuild')
        if payload.get('max_length') != self.response_max_length or payload.get('pooling') != POOLING:
            raise ValueError(f'{self.cache_path.name} used different answer settings')
        if payload['embeddings'].shape[0] != len(ids):
            raise ValueError(f'{self.cache_path.name} holds an unusable embedding matrix')

    def encode_contexts(self, contexts):
        vectors = self.encoder.encode(list(contexts), self.context_max_length, self.batch_size)
        return vectors.numpy().astype('float32')

    def similarity(self, context_vectors):
        """Cosine similarity; both sides are already L2-normalized."""
        return context_vectors @ self.matrix.T

    def search_batch(self, turn_lists, top_k=5, threshold=None):
        contexts = [serialize_context(t) for t in turn_lists]
        scores = self.similarity(self.encode_contexts(contexts))
        return [self._hits(contexts[i], scores[i], top_k, threshold) for i in range(len(contexts))]

    def search(self, turns, top_k=5, threshold=None):
        """Rank the knowledge base for one conversation context."""
        return self.search_batch([turns], top_k, threshold)[0]

    def _hits(self, context, scores, top_k, threshold):
        order = rank(scores)
        results = []
        for position, index in enumerate(order[:top_k], 1):
            entry = self.entries[index]
            results.append({'rank': position, 'faq_id': entry['faq_id'],
                            'similarity': float(scores[index]), 'category': entry['category'],
                            'question': entry['question'], 'answer': entry['answer'],
                            'source': entry['source'], 'source_id': entry['source_id']})
        return {'context': context, 'top_similarity': float(scores[order[0]]),
                'threshold': threshold, 'results': results,
                'abstained': None if threshold is None else bool(float(scores[order[0]]) < threshold)}

    def answer(self, turns, top_k=5, threshold=None):
        """Customer-facing result: the stored answer verbatim, or an abstention.

        threshold must come from the development split calibration in
        results/faq/retrieval-eval/<tag>/metrics.json. The returned similarity is a
        raw cosine value, not a probability, and must never be shown as a
        confidence percentage.
        """
        if threshold is None:
            raise ValueError('answer() needs the calibrated abstention threshold')
        found = self.search(turns, top_k, threshold)
        if found['abstained']:
            return {'answered': False, 'message': ABSTENTION_MESSAGE, 'faq_id': None,
                    'question': None, 'category': None, 'source': None, 'source_id': None,
                    'alternatives': [], 'similarity': found['top_similarity'],
                    'threshold': threshold}
        best = found['results'][0]
        return {'answered': True, 'message': best['answer'], 'faq_id': best['faq_id'],
                'question': best['question'], 'category': best['category'],
                'source': best['source'], 'source_id': best['source_id'],
                'alternatives': [r['faq_id'] for r in found['results'][1:]],
                'similarity': best['similarity'], 'threshold': threshold}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--turn', action='append', required=True,
                   help='One customer message; repeat to keep earlier turns as context')
    p.add_argument('--tag', choices=sorted(MODELS), default='finetuned')
    p.add_argument('--model', help='Checkpoint directory overriding the one registered for --tag')
    p.add_argument('--device', default='cpu')
    p.add_argument('--kb', type=Path, default=KB_PATH)
    p.add_argument('--cache', type=Path, help='Embedding cache, default results/faq/faq_embeddings_<tag>.pt')
    p.add_argument('--top-k', type=int, default=5)
    p.add_argument('--threshold', type=float,
                   help='Abstain below this cosine value; omit to list the ranking only')
    p.add_argument('--rebuild', action='store_true', help='Re-encode the answers instead of using the cache')
    a = p.parse_args()
    if a.top_k < 1:
        p.error('--top-k must be positive')
    retriever = FAQRetriever(model=a.model or MODELS[a.tag], device=a.device, kb_path=a.kb,
                             tag=a.tag, cache_path=a.cache, rebuild=a.rebuild)
    result = (retriever.answer(a.turn, a.top_k, a.threshold) if a.threshold is not None
              else retriever.search(a.turn, a.top_k))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
