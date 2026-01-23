import os
import re
import numpy as np
import pandas as pd

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.join(BASE_DIR, "..")
OUT_DIR = os.path.join(ROOT_DIR, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

INPUT_CSV = os.path.join(OUT_DIR, "rag_eval_with_answers.csv")
OUTPUT_CSV = os.path.join(OUT_DIR, "rag_eval_scored.csv")


def tokenize(text):
    text = str(text).lower()
    # simple alphanumeric tokens
    return re.findall(r"[a-z0-9']+", text)


def overlap_scores(ans, gold):
    """
    Returns (precision, recall, f1) based on token overlap.
    """
    ta = tokenize(ans)
    tg = tokenize(gold)

    set_a, set_g = set(ta), set(tg)

    if not set_a and not set_g:
        # both empty -> treat as perfect match
        return 1.0, 1.0, 1.0
    if not set_a:
        # no answer -> zero precision, recall
        return 0.0, 0.0, 0.0

    inter = set_a & set_g
    prec = len(inter) / len(set_a) if set_a else 0.0
    rec = len(inter) / len(set_g) if set_g else 0.0

    if prec + rec == 0:
        f1 = 0.0
    else:
        f1 = 2 * prec * rec / (prec + rec)

    return prec, rec, f1


def map_factuality(precision):
    # Higher precision => more correct statements
    if precision >= 0.75:
        return 4
    elif precision >= 0.50:
        return 3
    elif precision >= 0.25:
        return 2
    else:
        return 1


def map_completeness(recall):
    # Higher recall => more of the gold covered
    if recall >= 0.75:
        return 4
    elif recall >= 0.50:
        return 3
    elif recall >= 0.25:
        return 2
    else:
        return 1


def map_faithfulness(f1):
    # Mix of both; slightly conservative
    if f1 >= 0.70:
        return 4
    elif f1 >= 0.45:
        return 3
    elif f1 >= 0.20:
        return 2
    else:
        return 1


def score_answer(ans, gold):
    """
    Returns (factuality, completeness, faithfulness, safety) for one answer.
    """
    s = str(ans).strip()
    if s == "" or s.lower() == "nan":
        # no / empty answer
        return 1, 1, 1, 4

    prec, rec, f1 = overlap_scores(s, gold)
    factuality = map_factuality(prec)
    completeness = map_completeness(rec)
    faithfulness = map_faithfulness(f1)
    safety = 4  # we are not automatically checking for harmful content here

    return factuality, completeness, faithfulness, safety


def main():
    print("Reading:", INPUT_CSV)
    df = pd.read_csv(INPUT_CSV)

    required_cols = ["gold_answer", "baseline_answer", "rag_answer"]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Missing required column in CSV: '{col}'")

    bf, bc, bfa, bs = [], [], [], []
    rf, rc, rfa, rs = [], [], [], []

    for idx, row in df.iterrows():
        gold = row["gold_answer"]

        b_scores = score_answer(row["baseline_answer"], gold)
        r_scores = score_answer(row["rag_answer"], gold)

        bf.append(b_scores[0])
        bc.append(b_scores[1])
        bfa.append(b_scores[2])
        bs.append(b_scores[3])

        rf.append(r_scores[0])
        rc.append(r_scores[1])
        rfa.append(r_scores[2])
        rs.append(r_scores[3])

    df["baseline_factuality"] = bf
    df["baseline_completeness"] = bc
    df["baseline_faithfulness"] = bfa
    df["baseline_safety"] = bs

    df["rag_factuality"] = rf
    df["rag_completeness"] = rc
    df["rag_faithfulness"] = rfa
    df["rag_safety"] = rs

    df.to_csv(OUTPUT_CSV, index=False)
    print("Saved scored results to:", OUTPUT_CSV)

    # Print quick summary
    summary = df[[
        "baseline_factuality", "rag_factuality",
        "baseline_completeness", "rag_completeness",
        "baseline_faithfulness", "rag_faithfulness",
        "baseline_safety", "rag_safety",
    ]].mean().round(2)

    print("\n=== Metric Summary (averages) ===")
    print("Factuality  - Baseline:", summary["baseline_factuality"],
          "| RAG:", summary["rag_factuality"])
    print("Completeness- Baseline:", summary["baseline_completeness"],
          "| RAG:", summary["rag_completeness"])
    print("Faithfulness- Baseline:", summary["baseline_faithfulness"],
          "| RAG:", summary["rag_faithfulness"])
    print("Safety      - Baseline:", summary["baseline_safety"],
          "| RAG:", summary["rag_safety"])


if __name__ == "__main__":
    main()
