import argparse
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from src.model import GPTConfig, MiniGPT
from src.tokenizer import BPETokenizer


PRESETS = {
    "cpu": dict(
        block_size=128,
        n_embd=96,
        n_head=4,
        n_kv_head=2,
        n_layer=4,
        dropout=0.1,
        batch_size=16,
        grad_accum=1,
        max_steps=600,
        eval_interval=200,
        eval_iters=20,
        max_lr=3e-3,
        min_lr=3e-4,
    ),
    "gpu_t4": dict(
        block_size=512,
        n_embd=384,
        n_head=6,
        n_kv_head=2,
        n_layer=8,
        dropout=0.1,
        batch_size=16,      # Effective batch = 16 * 4 = 64 sequences (32,768 tokens/step)
        grad_accum=4,
        max_steps=2500,     # ~82M tokens seen (~18-22 min on free Colab T4)
        eval_interval=250,
        eval_iters=25,
        max_lr=1e-3,
        min_lr=1e-4,
    ),
}


def get_lr(step: int, warmup_steps: int, max_steps: int, max_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + coeff * (max_lr - min_lr)


def get_batch_array(arr: np.ndarray, block_size: int, batch_size: int, device: str):
    ix = torch.randint(len(arr) - block_size - 1, (batch_size,))
    x = torch.stack([torch.from_numpy(arr[i : i + block_size].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(arr[i + 1 : i + block_size + 1].astype(np.int64)) for i in ix])
    if device == "cuda":
        return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model, train_arr, val_arr, block_size, batch_size, eval_iters, device, amp_dtype, use_amp):
    model.eval()
    out = {}
    for split, arr in [("train", train_arr), ("val", val_arr)]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            x, y = get_batch_array(arr, block_size, batch_size, device)
            with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
                _, loss = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def main():
    parser = argparse.ArgumentParser(description="Pre-train Modern MiniGPT (CPU or GPU T4).")
    parser.add_argument("--preset", choices=["cpu", "gpu_t4"], default="cpu")
    parser.add_argument("--data-dir", default=None, help="Directory with train.bin and val.bin")
    parser.add_argument("--data", default="data/input.txt", help="Fallback raw .txt file for CPU runs")
    parser.add_argument("--tokenizer", default="checkpoints/bpe_tokenizer.json")
    parser.add_argument("--out", default="checkpoints/minigpt_pretrained.pt")
    parser.add_argument("--max-steps", type=int, default=None)
    args = parser.parse_args()

    cfg = dict(PRESETS[args.preset])
    if args.max_steps is not None:
        cfg["max_steps"] = args.max_steps

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    torch.manual_seed(1337)

    tokenizer = BPETokenizer.load(args.tokenizer)

    if args.data_dir:
        train_arr = np.memmap(Path(args.data_dir) / "train.bin", dtype=np.uint16, mode="r")
        val_arr = np.memmap(Path(args.data_dir) / "val.bin", dtype=np.uint16, mode="r")
    else:
        raw_text = Path(args.data).read_text(encoding="utf-8")
        toks = np.array(tokenizer.encode(raw_text), dtype=np.uint16)
        split = int(0.9 * len(toks))
        train_arr, val_arr = toks[:split], toks[split:]

    model_cfg = GPTConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=cfg["block_size"],
        n_embd=cfg["n_embd"],
        n_head=cfg["n_head"],
        n_kv_head=cfg["n_kv_head"],
        n_layer=cfg["n_layer"],
        dropout=cfg["dropout"],
    )
    model = MiniGPT(model_cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"Device: {device} ({amp_dtype if use_amp else 'fp32'}) | Preset: {args.preset} | "
        f"Params: {n_params:,} | Train tokens: {len(train_arr):,}"
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["max_lr"], betas=(0.9, 0.95), weight_decay=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))
    warmup_steps = max(20, cfg["max_steps"] // 10)
    best_val_loss = float("inf")
    t0 = time.time()

    for step in range(cfg["max_steps"] + 1):
        lr = get_lr(step, warmup_steps, cfg["max_steps"], cfg["max_lr"], cfg["min_lr"])
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        if step % cfg["eval_interval"] == 0 or step == cfg["max_steps"]:
            losses = estimate_loss(
                model, train_arr, val_arr,
                cfg["block_size"], cfg["batch_size"], cfg["eval_iters"], device, amp_dtype, use_amp,
            )
            print(
                f"Step {step:4d}/{cfg['max_steps']} ({time.time() - t0:6.1f}s) | "
                f"lr: {lr:.5f} | train: {losses['train']:.4f} | val: {losses['val']:.4f}"
            )
            if losses["val"] < best_val_loss:
                best_val_loss = losses["val"]
                Path(args.out).parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "config": asdict(model_cfg),
                        "val_loss": best_val_loss,
                        "step": step,
                    },
                    args.out,
                )

        optimizer.zero_grad(set_to_none=True)
        for _ in range(cfg["grad_accum"]):
            xb, yb = get_batch_array(train_arr, cfg["block_size"], cfg["batch_size"], device)
            with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
                _, loss = model(xb, yb)
                loss = loss / cfg["grad_accum"]
            scaler.scale(loss).backward()

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

    print(f"\nSaved best checkpoint to {args.out} (best val loss: {best_val_loss:.4f})")

    prompt = "Once upon a time" if args.data_dir else "ROMEO:\n"
    prompt_ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)
    out_ids = model.generate(prompt_ids, max_new_tokens=100, temperature=0.8, top_k=40)[0].tolist()
    print("\n--- Pre-trained Sample ---")
    print(tokenizer.decode(out_ids))


if __name__ == "__main__":
    main()
