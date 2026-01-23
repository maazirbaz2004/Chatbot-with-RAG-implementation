import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.join(BASE_DIR, "..")
OUT_DIR = os.path.join(ROOT_DIR, "outputs")

in_path = os.path.join(OUT_DIR, "rag_eval_for_scoring.csv")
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

print("👉 Raw dtypes before numeric conversion:")
print(df[score_cols].dtypes)
print()

# Convert to numeric (non-numeric → NaN)
for col in score_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

print("👉 Non-NaN counts after conversion:")
for col in score_cols:
    print(f"{col}: {df[col].notna().sum()} non-NaN values")

results = {
    "Metric": ["Factuality", "Completeness", "Faithfulness", "Safety"],
    "Baseline": [
        df["baseline_factuality"].mean(),
        df["baseline_completeness"].mean(),
        df["baseline_faithfulness"].mean(),
        df["baseline_safety"].mean(),
    ],
    "RAG": [
        df["rag_factuality"].mean(),
        df["rag_completeness"].mean(),
        df["rag_faithfulness"].mean(),
        df["rag_safety"].mean(),
    ],
}

res_df = pd.DataFrame(results)

out_path = os.path.join(OUT_DIR, "rag_scores_summary.csv")
res_df.to_csv(out_path, index=False)

print("\n✅ RAG scores summary saved to:", out_path)
print("\n📊 Summary:\n")
print(res_df.to_string(index=False))
