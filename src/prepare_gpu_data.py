import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
from datasets import load_dataset

from src.tokenizer import BPETokenizer


REFUSAL_TEXT = "I don't have enough information in the provided context."


def main():
    parser = argparse.ArgumentParser(description="Prepare TinyStories + SQuAD v2 for GPU training.")
    parser.add_argument("--num-stories", type=int, default=40000, help="TinyStories docs for pre-training")
    parser.add_argument("--num-merges", type=int, default=1788, help="256 bytes + 1788 merges + 4 specials = 2048")
    parser.add_argument("--sft-answerable", type=int, default=12000)
    parser.add_argument("--sft-unanswerable", type=int, default=2500)
    parser.add_argument("--out-dir", default="data/gpu")
    parser.add_argument("--tokenizer-out", default="checkpoints/bpe_tokenizer_2k.json")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    Path(args.tokenizer_out).parent.mkdir(parents=True, exist_ok=True)
    random.seed(42)

    # 1. Load TinyStories (modern English pre-training) and SQuAD v2 (extractive RAG SFT)
    print("Downloading TinyStories and SQuAD v2...")
    stories_ds = load_dataset("roneneldan/TinyStories", split=f"train[:{args.num_stories}]")
    squad_ds = load_dataset("rajpurkar/squad_v2", split="train")

    # 2. Train 2,048-vocab BPE tokenizer on a balanced 2 MB sample of both corpora
    t0 = time.time()
    sample_stories = "\n".join(stories_ds["text"][:1500])
    sample_squad = "\n".join(squad_ds["context"][:1500])
    bpe_corpus = sample_stories[:1_000_000] + "\n" + sample_squad[:1_000_000]

    print(f"Training BPE ({args.num_merges} merges on {len(bpe_corpus):,} chars)...")
    tokenizer = BPETokenizer()
    tokenizer.train(
        bpe_corpus,
        num_merges=args.num_merges,
        special_tokens=["<|endoftext|>", "<|context|>", "<|user|>", "<|assistant|>"],
    )
    tokenizer.save(args.tokenizer_out)
    print(f"Saved {args.tokenizer_out} | vocab_size={tokenizer.vocab_size} ({time.time() - t0:.1f}s)")

    # 3. Tokenize TinyStories + SQuAD contexts into uint16 .bin files for zero-RAM-overhead training
    t0 = time.time()
    eos_id = tokenizer.special_tokens["<|endoftext|>"]
    all_ids: list[int] = []

    for story in stories_ds["text"]:
        all_ids.extend(tokenizer.encode(story.strip()))
        all_ids.append(eos_id)

    # Mix unique SQuAD Wikipedia paragraphs into pre-training so the base model knows factual prose too
    unique_contexts = list(dict.fromkeys(squad_ds["context"]))
    for ctx in unique_contexts[:6000]:
        all_ids.extend(tokenizer.encode(ctx.strip()))
        all_ids.append(eos_id)

    arr = np.array(all_ids, dtype=np.uint16)
    split = int(0.95 * len(arr))
    arr[:split].tofile(out_dir / "train.bin")
    arr[split:].tofile(out_dir / "val.bin")
    print(
        f"Tokenized pre-training corpus in {time.time() - t0:.1f}s | "
        f"train: {split:,} tokens | val: {len(arr) - split:,} tokens"
    )

    # 4. Build SQuAD v2 SFT dataset (grounded answers + unanswerable refusals)
    answerable, unanswerable = [], []
    for row in squad_ds:
        ctx = row["context"].strip()
        q = row["question"].strip()
        if len(ctx) > 900:  # Keep comfortably inside block_size=512
            continue
        answers = row["answers"]["text"]
        if answers:
            answerable.append({"context": ctx, "question": q, "answer": answers[0].strip()})
        else:
            unanswerable.append({"context": ctx, "question": q, "answer": REFUSAL_TEXT})

    random.shuffle(answerable)
    random.shuffle(unanswerable)
    sft_records = answerable[: args.sft_answerable] + unanswerable[: args.sft_unanswerable]
    random.shuffle(sft_records)

    sft_path = out_dir / "sft_squad.jsonl"
    with sft_path.open("w", encoding="utf-8") as f:
        for rec in sft_records:
            f.write(json.dumps(rec) + "\n")

    print(
        f"Saved {sft_path} | total: {len(sft_records):,} "
        f"({min(len(answerable), args.sft_answerable):,} grounded + "
        f"{min(len(unanswerable), args.sft_unanswerable):,} refusals)"
    )


if __name__ == "__main__":
    main()
