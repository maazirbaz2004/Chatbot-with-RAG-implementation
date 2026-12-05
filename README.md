# SAGE — RAG-Based Mental Health QA Chatbot

**SAGE** is a local, CPU-friendly Natural Language Processing (NLP) project that implements a **two-stage Hybrid Retrieval-Augmented Generation (RAG)** pipeline for mental health Q&A grounded in official mental health fact sheets and WHO/IASC guidelines.

> **Disclaimer:** SAGE is an academic/educational NLP project and is **not** a substitute for professional medical or mental-health advice, diagnosis, or treatment.

---

## Features

- **Two-Stage Hybrid Retrieval (`src/rag_pipeline.py`):**
  - Extracts and cleans text from PDF guidelines (`PyPDF2`) with sentence-aware overlapping chunking (`max_chars=450`, 1–2 sentence overlap).
  - **Stage 1 (Hybrid Scoring):** Combines z-normalized **BM25** (`0.4`), dense semantic embeddings via **`BAAI/bge-small-en-v1.5`** (`0.4`), and a **guideline-keyword heuristic score** (`0.2`).
  - **Stage 2 (Cross-Encoder Reranking):** Reranks top candidates using **`cross-encoder/ms-marco-MiniLM-L-6-v2`**.
  - **Relevance Gate:** Falls back to baseline generation when retrieved context does not clear the relevance check (`max_score > mean_score + 0.3` with at least 2 chunks).
- **Fully Local Generation:** Runs **`google/flan-t5-base`** locally via Hugging Face `transformers` (no external API keys required).
- **Interactive Terminal Chatbot (`src/chatbot.py`):** Supports switching between `/mode rag` and `/mode baseline` on the fly to compare grounded vs. ungrounded answers.
- **Evaluation Pipeline:** Includes a 100-question benchmark (`data/rag_qa.csv`) and scripts to generate, score, and summarize Baseline vs. RAG responses across Factuality, Completeness, Faithfulness, and Safety (1–4 scale).

---

## Architecture

```text
PDF Knowledge Base (docs/, 6 mental health fact sheets & WHO/IASC guidelines)
  │  PyPDF2 extraction + sentence-aware chunking
  ▼
Stage 1: Hybrid Retriever
  │  0.4 * z_norm(BM25) + 0.4 * BGE-small-en-v1.5 cosine + 0.2 * guideline_score
  ▼
Stage 2: Cross-Encoder Reranker (ms-marco-MiniLM-L-6-v2)
  │  Relevance gate (falls back to baseline if context is weak)
  ▼
Local Generator (google/flan-t5-base) ──► Grounded Answer (Terminal CLI / Eval CSV)
```

---

## Tech Stack

- **Embeddings & Reranking:** `sentence-transformers` (`BAAI/bge-small-en-v1.5`, `cross-encoder/ms-marco-MiniLM-L-6-v2`)
- **Lexical Retrieval:** `rank-bm25` (`BM25Okapi`)
- **Generation:** Hugging Face `transformers` (`google/flan-t5-base`), `torch`
- **Document Parsing & Data:** `PyPDF2`, `pandas`, `numpy`, `scikit-learn`

---

## Setup & Usage

### 1. Install Dependencies
```bash
python -m venv .venv
# Activate venv:
# Windows: .venv\Scripts\activate
# Mac/Linux: source .venv/bin/activate

pip install -r requirements.txt
pip install rank-bm25
```
*(First run downloads `BAAI/bge-small-en-v1.5`, `cross-encoder/ms-marco-MiniLM-L-6-v2`, and `google/flan-t5-base` from Hugging Face.)*

### 2. Run the Interactive Chatbot
```bash
python src/chatbot.py
```
Available commands inside the CLI:
- `/mode rag` — answer using Hybrid RAG + cross-encoder reranking (default)
- `/mode baseline` — answer using `flan-t5-base` without retrieval
- `/exit` — quit

### 3. Run the Evaluation Pipeline
```bash
# Generate Baseline and RAG answers on the evaluation set
python src/run_eval_with_rag.py

# Score answers against gold references (Factuality, Completeness, Faithfulness, Safety)
python src/score_eval.py

# Summarize evaluation scores to outputs/rag_scores_summary.csv
python src/eval_rag_scores.py
```

### 4. Inspect Chunks (Optional)
```bash
python src/inspect_chunks.py
```

---

## Knowledge Base (`docs/`)

The retriever indexes 6 PDF documents:
- `06182024_anxiety_fact_sheet_web.pdf` — Anxiety fact sheet
- `fact-sheet-depression.pdf` — Depression fact sheet
- `Fact-sheets.pdf` — Additional mental health fact sheets
- `9789240053052-eng.pdf` — WHO mental health publication
- `guidelines-on-mental-health-promotive-and-preventive-interventions-for-adolescents-hat.pdf` — WHO adolescent mental health guidelines
- `IASC_guidelines-checklist.pdf` — IASC mental health & psychosocial support checklist

---

## Project Structure

```text
├── docs/                          # Mental health PDF fact sheets & WHO/IASC guidelines
├── data/
│   └── rag_qa.csv                 # 100 Q&A pairs with gold answers and source citations
├── goemotions_single_label.csv    # Single-label GoEmotions auxiliary dataset
├── src/
│   ├── rag_pipeline.py            # PDF loading, chunking, HybridRetriever, reranker & FLAN-T5 generator
│   ├── chatbot.py                 # Interactive terminal chatbot (/mode rag | /mode baseline)
│   ├── run_eval_with_rag.py       # Batch Baseline vs. RAG answer generation
│   ├── score_eval.py              # Token-overlap & rubric scoring (1–4 scale)
│   ├── eval_rag_scores.py         # Aggregates scores into outputs/rag_scores_summary.csv
│   ├── eval_rag.py                # Evaluation helper script
│   ├── prepare_rag_scoring.py     # Prepares CSV templates for scoring
│   └── inspect_chunks.py          # Utility to inspect PDF chunking output
├── outputs/                       # Generated answers, scored CSVs & rag_scores_summary.csv
├── requirements.txt               # Python dependencies
└── README.md
```
