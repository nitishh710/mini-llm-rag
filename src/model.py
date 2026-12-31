import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 772
    block_size: int = 128
    n_embd: int = 96
    n_head: int = 4
    n_kv_head: int | None = None  # None -> standard MHA; divisor of n_head -> GQA (e.g., 2)
    n_layer: int = 4
    dropout: float = 0.1
    rope_theta: float = 10000.0

    def __post_init__(self):
        if self.n_kv_head is None:
            self.n_kv_head = self.n_head
        assert self.n_embd % self.n_head == 0, "n_embd must be divisible by n_head"
        assert (self.n_embd // self.n_head) % 2 == 0, "head_dim must be even for RoPE"
        assert self.n_head % self.n_kv_head == 0, "n_head must be divisible by n_kv_head"


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (used in Llama, Qwen, Mistral)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * norm * self.weight


def precompute_rope(head_dim: int, max_seq_len: int, theta: float = 10000.0):
    """Precompute cosine and sine rotation tables of shape (max_seq_len, head_dim // 2)."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    positions = torch.arange(max_seq_len, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)
    return freqs.cos(), freqs.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply Rotary Positional Embeddings to x of shape (B, n_head, T, head_dim)."""
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    cos = cos.unsqueeze(0).unsqueeze(0)  # (1, 1, T, head_dim // 2)
    sin = sin.unsqueeze(0).unsqueeze(0)
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class GroupedQueryAttention(nn.Module):
    """Causal Grouped-Query Attention with RoPE and KV-Cache support."""

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head
        self.n_rep = self.n_head // self.n_kv_head
        self.head_dim = config.n_embd // config.n_head

        self.wq = nn.Linear(config.n_embd, self.n_head * self.head_dim, bias=False)
        self.wk = nn.Linear(config.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.wv = nn.Linear(config.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.wo = nn.Linear(config.n_embd, config.n_embd, bias=False)

        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        start_pos: int = 0,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ):
        B, T, C = x.shape

        q = self.wq(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)

        # Rotate Q and K at positions [start_pos, start_pos + T)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        # Append to KV-Cache (stored in compressed n_kv_head shape)
        if kv_cache is not None:
            past_k, past_v = kv_cache
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)

        new_cache = (k, v) if use_cache else None
        total_len = k.size(2)

        # Expand K/V heads to match Q heads when using GQA
        if self.n_rep > 1:
            k_attn = k.repeat_interleave(self.n_rep, dim=1)
            v_attn = v.repeat_interleave(self.n_rep, dim=1)
        else:
            k_attn, v_attn = k, v

        # Scaled dot-product attention
        # Use Flash/Memory-Efficient SDPA during training/prefill; explicit math for cached decode
        if kv_cache is None and T > 1:
            out = F.scaled_dot_product_attention(
                q,
                k_attn,
                v_attn,
                dropout_p=self.attn_dropout.p if self.training else 0.0,
                is_causal=True,
            )
        else:
            att = (q @ k_attn.transpose(-2, -1)) * (self.head_dim ** -0.5)
            if T > 1:
                q_pos = torch.arange(start_pos, start_pos + T, device=x.device).unsqueeze(1)
                k_pos = torch.arange(total_len, device=x.device).unsqueeze(0)
                att = att.masked_fill(k_pos > q_pos, float("-inf"))
            att = F.softmax(att, dim=-1)
            att = self.attn_dropout(att)
            out = att @ v_attn

        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.wo(out)), new_cache



class SwiGLU(nn.Module):
    """SwiGLU gated feed-forward block with 8/3*d hidden size rounded to a multiple of 32."""

    def __init__(self, config: GPTConfig):
        super().__init__()
        hidden_dim = int(2 * (4 * config.n_embd) / 3)
        hidden_dim = ((hidden_dim + 31) // 32) * 32

        self.w_gate = nn.Linear(config.n_embd, hidden_dim, bias=False)
        self.w_up = nn.Linear(config.n_embd, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, config.n_embd, bias=False)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)))


class TransformerBlock(nn.Module):
    """Modern Pre-RMSNorm block: GQA + RoPE + SwiGLU."""

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.norm1 = RMSNorm(config.n_embd)
        self.attn = GroupedQueryAttention(config)
        self.norm2 = RMSNorm(config.n_embd)
        self.ffn = SwiGLU(config)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        start_pos: int = 0,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ):
        attn_out, new_cache = self.attn(
            self.norm1(x), cos, sin, start_pos=start_pos, kv_cache=kv_cache, use_cache=use_cache
        )
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x, new_cache


class MiniGPT(nn.Module):
    """Modern decoder-only LLM (RMSNorm + RoPE + GQA + SwiGLU + KV-Cache)."""

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.n_embd)
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layer)])
        self.norm_f = RMSNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # Weight tying between input embeddings and output head
        self.token_embedding.weight = self.lm_head.weight

        # Precompute RoPE tables (non-persistent so checkpoints stay lean)
        cos, sin = precompute_rope(
            config.n_embd // config.n_head, config.block_size, config.rope_theta
        )
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)
        # Scale residual output projections by 1/sqrt(2 * n_layer) for deep stability
        resid_std = 0.02 / math.sqrt(2 * config.n_layer)
        for name, param in self.named_parameters():
            if name.endswith("wo.weight") or name.endswith("w_down.weight"):
                nn.init.normal_(param, mean=0.0, std=resid_std)

    def _init_weights(self, module: nn.Module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        kv_caches: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        use_cache: bool = False,
    ):
        B, T = idx.shape
        start_pos = 0 if kv_caches is None else kv_caches[0][0].size(2)
        assert start_pos + T <= self.config.block_size, (
            f"Sequence length {start_pos + T} exceeds block_size {self.config.block_size}"
        )

        cos = self.rope_cos[start_pos : start_pos + T]
        sin = self.rope_sin[start_pos : start_pos + T]

        x = self.drop(self.token_embedding(idx))
        new_caches = [] if use_cache else None

        for i, block in enumerate(self.blocks):
            past_kv = None if kv_caches is None else kv_caches[i]
            x, new_kv = block(
                x, cos, sin, start_pos=start_pos, kv_cache=past_kv, use_cache=use_cache
            )
            if use_cache:
                new_caches.append(new_kv)

        x = self.norm_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(B * T, -1), targets.view(B * T))

        if use_cache:
            return logits, loss, new_caches
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 0.8,
        top_k: int | None = 40,
        stop_token_id: int | None = None,
        use_cache: bool = True,
    ) -> torch.Tensor:
        was_training = self.training
        self.eval()
        kv_caches = None

        for _ in range(max_new_tokens):
            if not use_cache:
                idx_cond = idx[:, -self.config.block_size :]
                logits, _ = self(idx_cond)
            elif kv_caches is None or kv_caches[0][0].size(2) >= self.config.block_size:
                # Prefill (or re-prefill sliding window if context limit is reached)
                idx_cond = idx[:, -self.config.block_size :]
                logits, _, kv_caches = self(idx_cond, use_cache=True)
            else:
                # Fast single-token cached decode
                logits, _, kv_caches = self(idx[:, -1:], kv_caches=kv_caches, use_cache=True)

            logits = logits[:, -1, :] / max(temperature, 1e-5)

            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")

            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)

            if stop_token_id is not None and (idx_next == stop_token_id).all():
                break

        if was_training:
            self.train()
        return idx


if __name__ == "__main__":
    import time

    torch.manual_seed(42)
    cfg = GPTConfig(vocab_size=772, block_size=256, n_embd=192, n_head=6, n_kv_head=2, n_layer=4)
    model = MiniGPT(cfg)
    model.eval()

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Modern MiniGPT (RMSNorm + RoPE + GQA 6:2 + SwiGLU) | Params: {n_params:,}")

    # 1. Mathematical equivalence test: full forward vs prefill + cached decode
    seq = torch.randint(0, cfg.vocab_size, (2, 32))
    with torch.no_grad():
        full_logits, _ = model(seq)
        _, _, caches = model(seq[:, :-1], use_cache=True)
        cached_last_logits, _, _ = model(seq[:, -1:], kv_caches=caches, use_cache=True)

    max_diff = (full_logits[:, -1:, :] - cached_last_logits).abs().max().item()
    print(f"KV-Cache max logit diff: {max_diff:.2e} (PASS={max_diff < 1e-5})")
    assert max_diff < 1e-5, "KV-Cache mismatch!"

    # 2. Backward pass check
    model.train()
    x = torch.randint(0, cfg.vocab_size, (4, 64))
    y = torch.randint(0, cfg.vocab_size, (4, 64))
    _, loss = model(x, y)
    loss.backward()
    print(f"Training forward+backward OK | initial loss: {loss.item():.4f} (expected ~6.65)")

    # 3. Generation speed benchmark: KV-Cache vs No Cache (120 tokens)
    prompt = torch.randint(0, cfg.vocab_size, (1, 32))
    t0 = time.perf_counter()
    model.generate(prompt.clone(), max_new_tokens=120, use_cache=False)
    t_no_cache = time.perf_counter() - t0

    t0 = time.perf_counter()
    model.generate(prompt.clone(), max_new_tokens=120, use_cache=True)
    t_cache = time.perf_counter() - t0

    print(f"Generate 120 tokens | No Cache: {t_no_cache:.3f}s | KV-Cache: {t_cache:.3f}s | Speedup: {t_no_cache / t_cache:.2f}x")
