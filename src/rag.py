import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from src.model import GPTConfig, MiniGPT
from src.tokenizer import BPETokenizer


STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "in", "on", "at", "of", "to", "for", "and", "or", "by", "from", "with",
    "as", "it", "this", "that", "what", "how", "why", "who", "when", "where",
    "does", "do", "did", "can", "could", "should", "would", "about", "into",
}


def tokenize_terms(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer with stopword removal for retrieval."""
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    filtered = [t for t in tokens if t not in STOPWORDS]
    return filtered or tokens


def chunk_text(text: str, max_chars: int = 300, overlap: int = 50) -> list[str]:
    """Split text by paragraphs first, then sliding-window split any long paragraph."""
    chunks: list[str] = []
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]

    for para in paragraphs:
        if len(para) <= max_chars:
            chunks.append(para)
        else:
            start = 0
            while start < len(para):
                chunks.append(para[start : start + max_chars].strip())
                start += max_chars - overlap
    return chunks


class ScratchVectorStore:
    """From-scratch TF-IDF + L2-normalized Cosine Similarity vector store in NumPy."""

    def __init__(self):
        self.chunks: list[str] = []
        self.vocab: dict[str, int] = {}
        self.idf: np.ndarray | None = None
        self.embeddings: np.ndarray | None = None  # Shape: (num_chunks, vocab_size)

    def add_documents(self, chunks: list[str]):
        self.chunks.extend(chunks)
        self._rebuild_index()

    def _rebuild_index(self):
        n_docs = len(self.chunks)
        if n_docs == 0:
            return

        tokenized_docs = [tokenize_terms(c) for c in self.chunks]

        # Build retrieval vocabulary and document frequencies
        df: Counter[str] = Counter()
        for terms in tokenized_docs:
            for term in set(terms):
                df[term] += 1

        self.vocab = {term: idx for idx, term in enumerate(sorted(df.keys()))}
        v_size = len(self.vocab)

        # Smooth IDF: log((1 + N) / (1 + df)) + 1
        self.idf = np.zeros(v_size, dtype=np.float32)
        for term, idx in self.vocab.items():
            self.idf[idx] = math.log((1.0 + n_docs) / (1.0 + df[term])) + 1.0

        # Compute L2-normalized TF-IDF matrix
        mat = np.zeros((n_docs, v_size), dtype=np.float32)
        for row, terms in enumerate(tokenized_docs):
            if not terms:
                continue
            counts = Counter(terms)
            for term, count in counts.items():
                col = self.vocab[term]
                tf = count / len(terms)
                mat[row, col] = tf * self.idf[col]

        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.embeddings = mat / norms

    def _embed_query(self, query: str) -> np.ndarray:
        vec = np.zeros(len(self.vocab), dtype=np.float32)
        terms = tokenize_terms(query)
        if not terms:
            return vec

        counts = Counter(terms)
        for term, count in counts.items():
            if term in self.vocab:
                col = self.vocab[term]
                vec[col] = (count / len(terms)) * self.idf[col]

        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec

    def search(self, query: str, top_k: int = 3) -> list[tuple[str, float]]:
        """Return the top-k (chunk, cosine_similarity) pairs."""
        if self.embeddings is None or len(self.chunks) == 0:
            return []

        q_vec = self._embed_query(query)
        scores = self.embeddings @ q_vec  # Dot product of L2-normalized vectors = cosine similarity
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [(self.chunks[i], float(scores[i])) for i in top_indices]


class RAGPipeline:
    """Connects ScratchVectorStore retrieval directly to your from-scratch MiniGPT."""

    def __init__(
        self,
        checkpoint_path: str = "checkpoints/minigpt_rag_sft.pt",
        tokenizer_path: str = "checkpoints/bpe_tokenizer.json",
        kb_path: str = "data/knowledge_base.txt",
        device: str | None = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = BPETokenizer.load(tokenizer_path)
        self.eos_id = self.tokenizer.special_tokens["<|endoftext|>"]

        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
        self.config = GPTConfig(**ckpt["config"])
        self.model = MiniGPT(self.config).to(self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()

        self.store = ScratchVectorStore()
        if Path(kb_path).exists():
            self.ingest_file(kb_path)

    def ingest_file(self, path: str) -> int:
        text = Path(path).read_text(encoding="utf-8")
        chunks = chunk_text(text)
        self.store.add_documents(chunks)
        return len(chunks)

    def ingest_text(self, text: str) -> int:
        chunks = chunk_text(text)
        self.store.add_documents(chunks)
        return len(chunks)

    def ask(
        self,
        question: str,
        top_k: int = 1,
        min_score: float = 0.15,
        max_new_tokens: int = 60,
        temperature: float = 0.2,
    ) -> dict:
        # 1. Retrieve candidate chunks (fetch top 3 for diagnostics)
        candidates = self.store.search(question, top_k=max(3, top_k))
        if not candidates or candidates[0][1] < min_score:
            return {
                "answer": "I don't have enough information in my knowledge base to answer that.",
                "retrieved": candidates,
                "refused": True,
            }

        # 2. Build RAG prompt and ensure it fits inside MiniGPT's context window
        context = " ".join(chunk for chunk, _ in candidates[:top_k])
        prompt = f"<|context|>{context}<|user|>{question}<|assistant|>"
        prompt_ids = self.tokenizer.encode(prompt)

        # Keep room for generated answer tokens if context is long
        max_prompt_len = self.config.block_size - 20
        if len(prompt_ids) > max_prompt_len:
            overflow = len(prompt_ids) - max_prompt_len
            ctx_ids = self.tokenizer.encode(context)[:-overflow]
            context = self.tokenizer.decode(ctx_ids)
            prompt = f"<|context|>{context}<|user|>{question}<|assistant|>"
            prompt_ids = self.tokenizer.encode(prompt)

        # 3. Generate answer with MiniGPT
        idx = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        out_ids = self.model.generate(
            idx,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=10,
            stop_token_id=self.eos_id,
        )[0].tolist()

        answer = (
            self.tokenizer.decode(out_ids[len(prompt_ids) :])
            .replace("<|endoftext|>", "")
            .strip()
        )
        return {
            "answer": answer,
            "retrieved": candidates,
            "refused": False,
        }
