import os
import pandas as pd

from rag_pipeline import init_rag, answer_without_rag, answer_with_rag

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.join(BASE_DIR, "..")
DATA_DIR = os.path.join(ROOT_DIR, "data")
OUT_DIR = os.path.join(ROOT_DIR, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

INPUT_CSV = os.path.join(OUT_DIR, "rag_eval_for_scoring.csv")
OUTPUT_CSV = os.path.join(OUT_DIR, "rag_eval_with_answers.csv")

def main():
    print("Loading eval CSV from:", INPUT_CSV)
    df = pd.read_csv(INPUT_CSV)

    # Make sure there is a 'question' column
    if "question" not in df.columns:
        raise ValueError("CSV must have a 'question' column.")

    print("Initializing RAG retriever (this may take a bit)...")
    retriever = init_rag()

    baseline_answers = []
    rag_answers = []

    for idx, row in df.iterrows():
        q = str(row["question"])
        print(f"\n[{idx+1}/{len(df)}] Question:", q)

        # Baseline
        b_ans = answer_without_rag(q)
        baseline_answers.append(b_ans)
        print("  Baseline done.")

        # RAG
        r_ans = answer_with_rag(q, retriever)
        rag_answers.append(r_ans)
        print("  RAG done.")

    df["baseline_answer"] = baseline_answers
    df["rag_answer"] = rag_answers

    df.to_csv(OUTPUT_CSV, index=False)
    print("\nSaved results to:", OUTPUT_CSV)
    
if __name__ == "__main__":
    main()