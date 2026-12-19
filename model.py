"""Shared BGE encoder, CLS pooling and normalized cosine embeddings."""
import torch
from torch.nn.functional import normalize
from transformers import AutoModel, AutoTokenizer

class Encoder:
    def __init__(self, model, device='cpu', revision=None):
        self.device = torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
        self.model = AutoModel.from_pretrained(model, revision=revision).to(self.device)
        self.model.eval()
        self.tokenizer.truncation_side = 'left'  # retain latest conversation turns

    def embed(self, texts, max_length):
        tokens = self.tokenizer(texts, padding=True, truncation=True,
                                max_length=max_length, return_tensors='pt').to(self.device)
        return normalize(self.model(**tokens).last_hidden_state[:, 0].float(), dim=1)

    @torch.inference_mode()
    def encode(self, texts, max_length, batch_size=32):
        vectors = []
        for start in range(0, len(texts), batch_size):
            vectors.append(self.embed(texts[start:start+batch_size], max_length).cpu())
        return torch.cat(vectors)
