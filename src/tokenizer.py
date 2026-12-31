import json
import re
from collections import Counter

import torch


class CharTokenizer:
    def __init__(self, text: str):
        self.chars = sorted(list(set(text)))
        self.vocab_size = len(self.chars)
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = {i: ch for i, ch in enumerate(self.chars)}

    def encode(self, text: str) -> list[int]:
        return [self.stoi[c] for c in text]

    def decode(self, tokens: list[int]) -> str:
        return "".join([self.itos[i] for i in tokens])


def prepare_data(file_path: str, train_ratio: float = 0.9):
    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()

    tokenizer = CharTokenizer(text)
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)

    split_idx = int(train_ratio * len(data))
    return tokenizer, data[:split_idx], data[split_idx:]


def get_batch(data: torch.Tensor, block_size: int, batch_size: int, device: str = "cpu"):
    """Sample random sequences of length `block_size` with 1-token shifted targets."""
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


def _merge_pair(ids: tuple[int, ...] | list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    out = []
    i = 0
    n = len(ids)
    while i < n:
        if i < n - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class BPETokenizer:
    """Byte-level Byte-Pair Encoding tokenizer built from scratch."""

    CHUNK_PATTERN = re.compile(r" ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+")

    def __init__(self):
        self.merges: dict[tuple[int, int], int] = {}
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        self.special_tokens: dict[str, int] = {}
        self.inverse_special: dict[int, str] = {}
        self._chunk_cache: dict[str, list[int]] = {}
        
    @property
    def vocab_size(self) -> int:
        return len(self.vocab) + len(self.special_tokens)

    def train(self, text: str, num_merges: int = 256, special_tokens: list[str] | None = None):
        chunks = self.CHUNK_PATTERN.findall(text)
        word_freqs = Counter(tuple(c.encode("utf-8")) for c in chunks)

        for i in range(num_merges):
            pair_counts: Counter[tuple[int, int]] = Counter()
            for word, freq in word_freqs.items():
                for a, b in zip(word, word[1:]):
                    pair_counts[(a, b)] += freq

            if not pair_counts:
                break

            best_pair = max(pair_counts, key=pair_counts.get)
            new_id = 256 + i
            self.merges[best_pair] = new_id
            self.vocab[new_id] = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]

            word_freqs = Counter({
                tuple(_merge_pair(word, best_pair, new_id)): freq
                for word, freq in word_freqs.items()
            })

        if special_tokens:
            self.add_special_tokens(special_tokens)

    def add_special_tokens(self, tokens: list[str]):
        next_id = len(self.vocab) + len(self.special_tokens)
        for tok in tokens:
            if tok not in self.special_tokens:
                self.special_tokens[tok] = next_id
                self.inverse_special[next_id] = tok
                next_id += 1

    def _encode_ordinary(self, text: str) -> list[int]:
        tokens: list[int] = []
        for chunk in self.CHUNK_PATTERN.findall(text):
            cached = self._chunk_cache.get(chunk)
            if cached is None:
                ids = list(chunk.encode("utf-8"))
                while len(ids) >= 2:
                    pairs = set(zip(ids, ids[1:]))
                    best_pair = min(pairs, key=lambda p: self.merges.get(p, float("inf")))
                    if best_pair not in self.merges:
                        break
                    ids = _merge_pair(ids, best_pair, self.merges[best_pair])
                self._chunk_cache[chunk] = ids
                cached = ids
            tokens.extend(cached)
        return tokens
 
    def encode(self, text: str) -> list[int]:
        if not self.special_tokens:
            return self._encode_ordinary(text)

        pattern = "(" + "|".join(re.escape(k) for k in self.special_tokens) + ")"
        parts = re.split(pattern, text)
        ids: list[int] = []
        for part in parts:
            if not part:
                continue
            if part in self.special_tokens:
                ids.append(self.special_tokens[part])
            else:
                ids.extend(self._encode_ordinary(part))
        return ids

    def decode(self, ids: list[int]) -> str:
        out: list[str] = []
        byte_buf = bytearray()
        for idx in ids:
            if idx in self.inverse_special:
                if byte_buf:
                    out.append(byte_buf.decode("utf-8", errors="replace"))
                    byte_buf.clear()
                out.append(self.inverse_special[idx])
            else:
                byte_buf.extend(self.vocab[idx])
        if byte_buf:
            out.append(byte_buf.decode("utf-8", errors="replace"))
        return "".join(out)

    def save(self, path: str):
        payload = {
            "merges": [[p0, p1, idx] for (p0, p1), idx in self.merges.items()],
            "special_tokens": self.special_tokens,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    @classmethod
    def load(cls, path: str) -> "BPETokenizer":
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        tok = cls()
        for p0, p1, idx in sorted(payload["merges"], key=lambda x: x[2]):
            tok.merges[(p0, p1)] = idx
            tok.vocab[idx] = tok.vocab[p0] + tok.vocab[p1]
        for s, idx in payload["special_tokens"].items():
            tok.special_tokens[s] = idx
            tok.inverse_special[idx] = s
        return tok
