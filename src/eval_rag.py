# src/eval_rag.py

import os
import pandas as pd
from tqdm import tqdm

from rag_pipeline import init_rag, answer_without_rag, answer_with_rag

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.join(BASE_DIR, "..")
DATA_DIR = os.path.join(ROOT_DIR, "data")
DOCS_DIR = os.path.join(ROOT_DIR, "docs")   # ✅ FIXED PATH
OUT_DIR = os.path.join(ROOT_DIR, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

QA_PATH = os.path.join(DATA_DIR, "rag_qa.csv")

print("Loading QA dataset from:", QA_PATH)
qa_df = pd.read_csv(QA_PATH)

print("Initializing retriever...")
retriever = init_rag()

rows = []
for _, row in tqdm(qa_df.iterrows(), total=len(qa_df), desc="Evaluating RAG vs baseline"):
    q_id = row["id"]
    question = row["question"]
    gold_answer = row["gold_answer"]   # ✅ correct column name
    source_doc = row.get("source_doc", "")
    source_pages = row.get("source_pages", "")


    # Baseline
    baseline_answer = answer_without_rag(question)

    # RAG
    rag_answer = answer_with_rag(question, retriever)

    rows.append({
        "id": q_id,
        "question": question,
        "gold_answer": gold_answer,
        "source_doc": source_doc,
        "source_pages": source_pages,
        "baseline_answer": baseline_answer,
        "rag_answer": rag_answer
    })

out_df = pd.DataFrame(rows)
out_path = os.path.join(OUT_DIR, "rag_eval_raw.csv")
out_df.to_csv(out_path, index=False)
print("\n✅ RAG evaluation raw outputs saved to:", out_path)
print("Columns:", list(out_df.columns))
