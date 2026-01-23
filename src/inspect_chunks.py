import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.join(BASE_DIR, "..")
DOCS_DIR = os.path.join(ROOT_DIR, "docs")
OUT_DIR = os.path.join(ROOT_DIR, "outputs")

from rag_pipeline import build_corpus_from_pdfs

def main():
    corpus_df = build_corpus_from_pdfs(DOCS_DIR)
    print("Total chunks:", len(corpus_df))

    lengths = corpus_df["text"].apply(len)
    print("Min length:", lengths.min())
    print("Max length:", lengths.max())
    print("Avg length:", lengths.mean())

    print("\nSample chunks:")
    for i in range(3):
        print(f"\n--- Chunk {i} (len={len(corpus_df.iloc[i]['text'])}) ---")
        print(corpus_df.iloc[i]["text"][:400], "...\n")

if __name__ == "__main__":
    main()
