import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.join(BASE_DIR, "..")
OUT_DIR = os.path.join(ROOT_DIR, "outputs")

in_path = os.path.join(OUT_DIR, "rag_eval_raw.csv")
out_path = os.path.join(OUT_DIR, "rag_eval_for_scoring.csv")

df = pd.read_csv(in_path)

score_cols = [
    "baseline_factuality",
    "baseline_completeness",
    "baseline_faithfulness",
    "baseline_safety",
    "rag_factuality",
    "rag_completeness",
    "rag_faithfulness",
    "rag_safety",
]

for col in score_cols:
    if col not in df.columns:
        df[col] = ""

df.to_csv(out_path, index=False)
print("✅ Scoring file saved to:", out_path)
print("Columns:", df.columns.tolist())
