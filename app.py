from src.rag import RAGPipeline


def main():
    print("Loading your from-scratch MiniGPT + RAG pipeline...")
    rag = RAGPipeline()
    print(
        f"Ready! Loaded MiniGPT ({sum(p.numel() for p in rag.model.parameters()):,} params) "
        f"and {len(rag.store.chunks)} indexed chunks."
    )
    print("Commands: /chunks (view KB), /add <fact> (index new text), /quit\n")

    while True:
        try:
            user_input = input("You > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if not user_input:
            continue
        if user_input.lower() in {"/quit", "/exit", "quit", "exit"}:
            break
        if user_input.lower() == "/chunks":
            for i, chunk in enumerate(rag.store.chunks, 1):
                print(f"  [{i}] {chunk}")
            print()
            continue
        if user_input.lower().startswith("/add "):
            new_text = user_input[5:].strip()
            if new_text:
                added = rag.ingest_text(new_text)
                print(f"Indexed {added} new chunk(s). Total chunks: {len(rag.store.chunks)}\n")
            continue

        result = rag.ask(user_input)

        # Show retrieval diagnostics so you can inspect the RAG step live
        print("\n[Retrieved Context]")
        for rank, (chunk, score) in enumerate(result["retrieved"][:3], 1):
            marker = "✓" if rank == 1 and not result["refused"] else " "
            print(f"  {marker} #{rank} (cos={score:.3f}) {chunk[:90]}{'...' if len(chunk) > 90 else ''}")

        print(f"\nMiniGPT > {result['answer']}\n")


if __name__ == "__main__":
    main()
