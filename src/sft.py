import argparse
import json
import math
import random
import time
from dataclasses import asdict
from pathlib import Path

import torch

from src.model import GPTConfig, MiniGPT
from src.tokenizer import BPETokenizer


def encode_sft_dataset(sft_path: Path, tokenizer: BPETokenizer, block_size: int):
    eos_id = tokenizer.special_tokens["<|endoftext|>"]
    xs, ys = [], []
    skipped = 0

    with sft_path.open("r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            prompt = f"<|context|>{rec['context']}<|user|>{rec['question']}<|assistant|>"
            answer = f"{rec['answer']}<|endoftext|>"

            prompt_ids = tokenizer.encode(prompt)
            answer_ids = tokenizer.encode(answer)
            full_ids = prompt_ids + answer_ids

            if len(full_ids) > block_size + 1:
                skipped += 1
                continue

            x = full_ids[:-1]
            y = full_ids[1:]

            # Compute loss strictly on assistant answer tokens + <|endoftext|>
            mask_len = len(prompt_ids) - 1
            y = [-100] * mask_len + y[mask_len:]

            pad_len = block_size - len(x)
            xs.append(x + [eos_id] * pad_len)
            ys.append(y + [-100] * pad_len)

    if skipped:
        print(f"Skipped {skipped} examples exceeding block_size={block_size}")

    return torch.tensor(xs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)


@torch.no_grad()
def eval_sft(model, X_val, Y_val, batch_size, device, amp_dtype, use_amp):
    model.eval()
    losses = []
    for i in range(0, min(len(X_val), batch_size * 20), batch_size):
        xb = X_val[i : i + batch_size].to(device)
        yb = Y_val[i : i + batch_size].to(device)
        with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
            _, loss = model(xb, yb)
        losses.append(loss.item())
    model.train()
    return sum(losses) / max(1, len(losses))


def main():
    parser = argparse.ArgumentParser(description="SFT Modern MiniGPT for grounded RAG Q&A.")
    parser.add_argument("--checkpoint", default="checkpoints/minigpt_13m_pretrained.pt")
    parser.add_argument("--tokenizer", default="checkpoints/bpe_tokenizer_2k.json")
    parser.add_argument("--sft-data", default="data/gpu/sft_squad.jsonl")
    parser.add_argument("--out", default="checkpoints/minigpt_13m_rag_sft.pt")
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-4)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    torch.manual_seed(42)
    random.seed(42)

    tokenizer = BPETokenizer.load(args.tokenizer)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model_cfg = GPTConfig(**ckpt["config"])
    model = MiniGPT(model_cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    X, Y = encode_sft_dataset(Path(args.sft_data), tokenizer, model_cfg.block_size)
    perm = torch.randperm(len(X))
    X, Y = X[perm], Y[perm]

    split = max(1, int(0.95 * len(X)))
    X_train, Y_train = X[:split], Y[:split]
    X_val, Y_val = X[split:], Y[split:]
    print(f"Device: {device} | SFT train: {len(X_train):,} | val: {len(X_val):,} | block_size: {model_cfg.block_size}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))
    best_val = float("inf")
    t0 = time.time()

    for step in range(args.steps + 1):
        # Cosine LR decay down to 10% of peak LR
        coeff = 0.5 * (1.0 + math.cos(math.pi * step / max(1, args.steps)))
        lr = args.lr * (0.1 + 0.9 * coeff)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        if step % 150 == 0 or step == args.steps:
            val_loss = eval_sft(model, X_val, Y_val, args.batch_size, device, amp_dtype, use_amp)
            print(f"SFT Step {step:4d}/{args.steps} ({time.time() - t0:5.1f}s) | lr: {lr:.5f} | val_loss: {val_loss:.4f}")
            if val_loss < best_val:
                best_val = val_loss
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "config": asdict(model_cfg),
                        "val_loss": best_val,
                    },
                    args.out,
                )

        optimizer.zero_grad(set_to_none=True)
        for _ in range(args.grad_accum):
            idx = torch.randint(0, len(X_train), (min(args.batch_size, len(X_train)),))
            xb, yb = X_train[idx].to(device), Y_train[idx].to(device)
            with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
                _, loss = model(xb, yb)
                loss = loss / args.grad_accum
            scaler.scale(loss).backward()

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

    print(f"\nSaved best SFT checkpoint to {args.out} (best val_loss: {best_val:.4f})")

    # Test on a brand-new UNSEEN paragraph not in TinyStories or SQuAD v2
    best_ckpt = torch.load(args.out, map_location=device, weights_only=True)
    model.load_state_dict(best_ckpt["model_state_dict"])
    eos_id = tokenizer.special_tokens["<|endoftext|>"]

    unseen_ctx = (
        "Project Chronos was launched in October 2026 in Kanpur to monitor urban air quality "
        "using 48 solar-powered sensors deployed across campus rooftops."
    )
    tests = [
        (unseen_ctx, "Where was Project Chronos launched?"),
        (unseen_ctx, "How many solar-powered sensors does Project Chronos use?"),
        (unseen_ctx, "Who is the CEO of Project Chronos?"),
    ]
    print("\n--- Unseen Document Generalization Test ---")
    for ctx, q in tests:
        prompt = f"<|context|>{ctx}<|user|>{q}<|assistant|>"
        ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)
        out = model.generate(ids, max_new_tokens=40, temperature=0.1, top_k=10, stop_token_id=eos_id)[0].tolist()
        reply = tokenizer.decode(out[len(ids[0]) :]).replace("<|endoftext|>", "").strip()
        print(f"Q: {q}\nA: {reply}\n")


if __name__ == "__main__":
    main()
