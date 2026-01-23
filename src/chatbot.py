from rag_pipeline import init_rag, answer_without_rag, answer_with_rag
def main():
    print("========================================")
    print("  Mental Health QA Chatbot (Terminal)   ")
    print("========================================")
    print("Commands:")
    print("  /mode baseline   -> use baseline model only")
    print("  /mode rag        -> use RAG (retrieval + model)")
    print("  /exit            -> quit")
    print("----------------------------------------")

    # Initialize RAG retriever (loads PDFs, builds index, encodes embeddings)
    print("Initializing RAG retriever (this may take a bit)...")
    retriever = init_rag()
    mode = "rag"   # default mode

    while True:
        user_input = input(f"\n[{mode.upper()}] You: ").strip()

        # Empty input -> ignore
        if not user_input:
            continue

        # Exit command
        if user_input.lower() in ("exit", "/exit", "quit"):
            print("Bot: Take care. Goodbye! 👋")
            break

        # Mode switch
        if user_input.lower().startswith("/mode"):
            parts = user_input.split()
            if len(parts) >= 2 and parts[1].lower() in ("baseline", "rag"):
                mode = parts[1].lower()
                print(f"Bot: Switched mode to {mode.upper()}.")
            else:
                print("Bot: Usage -> /mode baseline  or  /mode rag")
            continue

        # Generate answer based on mode
        if mode == "baseline":
            answer = answer_without_rag(user_input)
        else:
            answer = answer_with_rag(user_input, retriever)

        print(f"\nBot: {answer}")


if __name__ == "__main__":
    main()
    