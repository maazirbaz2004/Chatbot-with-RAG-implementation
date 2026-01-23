# src/rag_pipeline.py

import os
import math
import re
import numpy as np
import pandas as pd

from sentence_transformers import SentenceTransformer, CrossEncoder, util
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from rank_bm25 import BM25Okapi
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# ---------------------- #
# Chunking configuration
# ---------------------- #
CHUNK_MAX_CHARS = 450
CHUNK_MIN_CHARS = 200
CHUNK_OVERLAP_CHARS = 100

GUIDELINE_KEYWORDS = [
    "should", "must", "ensure", "provide", "support", "school", "teacher",
    "student", "counselling", "counseling", "intervention", "recommend",
    "prevention", "respond", "response", "identify", "assessment", "follow-up"
]

def guideline_score(text: str) -> float:
    """
    Heuristic score: how 'guideline-like' this chunk is.
    Higher if it contains more action / recommendation keywords.
    """
    if not text:
        return 0.0
    t = text.lower()
    score = 0
    for kw in GUIDELINE_KEYWORDS:
        if kw in t:
            score += 1
    # normalize a bit
    return score / max(1, len(GUIDELINE_KEYWORDS))


def clean_text(raw: str) -> str:
    """
    Basic cleanup: remove newlines, collapse spaces, strip page labels.
    """
    if not raw:
        return ""
    text = raw.replace("\n", " ")
    text = re.sub(r"\s+", " ", text)          # collapse whitespace
    text = re.sub(r"Page \d+", " ", text, flags=re.IGNORECASE)
    return text.strip()


# ---------------------- #
# 1. Paths and setup
# ---------------------- #
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.join(BASE_DIR, "..")
DATA_DIR = os.path.join(ROOT_DIR, "data")
DOCS_DIR = os.path.join(ROOT_DIR, "docs")      # put your PDFs here
OUT_DIR = os.path.join(ROOT_DIR, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

print("DATA_DIR:", os.path.abspath(DATA_DIR))
print("DOCS_DIR:", os.path.abspath(DOCS_DIR))
print("OUT_DIR :", os.path.abspath(OUT_DIR))

# Embedding model (BGE small, QA-tuned)
embedder = SentenceTransformer("BAAI/bge-small-en-v1.5")

# ---------------------- #
# 2. Load and chunk documents
# ---------------------- #

from PyPDF2 import PdfReader


def load_pdf_text(pdf_path):
    reader = PdfReader(pdf_path)
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        pages.append({"page_num": i + 1, "text": text})
    return pages


def chunk_text(
    text,
    max_chars=CHUNK_MAX_CHARS,
    min_chars=CHUNK_MIN_CHARS,
    overlap_chars=CHUNK_OVERLAP_CHARS
):
    """
    Sentence-aware chunking with overlap.
    - max_chars: target max size per chunk
    - min_chars: minimum chunk length before splitting
    - overlap_chars: number of characters to overlap between chunks not really used as to ensure sentences are not cut mid way
    """
    if not text:
        return []

    # Naive sentence split
    sentences = re.split(r'(?<=[.!?])\s+', text)

    chunks = []
    current = ""

    for i, sent in enumerate(sentences):
        sent = sent.strip()
        if not sent:
            continue

        # If adding this sentence would exceed max_chars
        if len(current) + len(sent) + 1 > max_chars:

            # Finalize the current chunk if it has content
            if current.strip():
                chunks.append(current.strip())

            # Sentence-based overlap (last 1–2 sentences)
            overlap_sents = sentences[max(0, i - 2):i]
            overlap = " ".join(overlap_sents).strip()

            # Start a new chunk with overlap
            current = overlap

            # Add sentence only if it fits
            if len(current) + len(sent) + 1 <= max_chars:
                current = (current + " " + sent).strip()
            else:
                # Edge case: single sentence longer than max_chars
                current = sent[:max_chars]

        else:
            current = (current + " " + sent).strip()

    # Add final chunk
    if current.strip():
        chunks.append(current.strip())

    # Drop tiny junk chunks
    chunks = [c for c in chunks if len(c) >= 80]

    return chunks

def build_corpus_from_pdfs(docs_dir=DOCS_DIR):
    all_chunks = []
    if not os.path.isdir(docs_dir):
        print("⚠ DOCS_DIR does not exist yet:", docs_dir)
        return pd.DataFrame(columns=["doc_id", "page_num", "chunk_id", "text", "guideline_score"])

    for fname in os.listdir(docs_dir):
        if not fname.lower().endswith(".pdf"):
            continue
        pdf_path = os.path.join(docs_dir, fname)
        print("Loading PDF:", pdf_path)
        pages = load_pdf_text(pdf_path)

        for p in pages:
            cleaned = clean_text(p["text"])
            chunks = chunk_text(cleaned)  # using the config-based chunk_text

            for c_idx, chunk in enumerate(chunks):
                all_chunks.append({
                    "doc_id": fname,
                    "page_num": p["page_num"],
                    "chunk_id": c_idx,
                    "text": chunk,
                    "guideline_score": guideline_score(chunk)
                })

    corpus_df = pd.DataFrame(all_chunks)
    print("Total chunks:", len(corpus_df))
    return corpus_df


def is_context_clearly_relevant(question, retrieved, min_best_score=0.0):
    """
    Context is considered usable if:
    - we retrieved at least 2 chunks
    - the best reranker score is meaningfully above the average
    """
    if not retrieved or len(retrieved) < 2:
        return False

    scores = np.array([r["score"] for r in retrieved], dtype=float)

    return scores.max() > scores.mean() + 0.3

###################################changed gateway logic



# ---------------------- #
# 3. Retrievers
# ---------------------- #

class HybridRetriever:
    """
    Hybrid BM25 + semantic + guideline-aware retriever with cross-encoder reranker.
    Stage 1 hybrid score:
        hybrid = 0.4 * z_norm(bm25) + 0.4 * emb_score + 0.2 * guideline_score
    """

    def __init__(self, corpus_df):
        self.corpus_df = corpus_df

        if corpus_df is None or len(corpus_df) == 0:
            print(" No documents in corpus_df. HybridRetriever will return no results.")
            self.texts = []
            self.tokenized = []
            self.bm25 = None
            self.embeddings = None
            self.reranker = None
            return

        # === Prepare texts ===
        self.texts = corpus_df["text"].tolist()
        self.tokenized = [t.lower().split() for t in self.texts]

        # === BM25 ===
        self.bm25 = BM25Okapi(self.tokenized)

        # === Embeddings (BGE) ===
        print("Encoding corpus embeddings...")
        self.embeddings = embedder.encode(
        ["passage: " + t for t in self.texts],
        batch_size=32,
        convert_to_tensor=True,
        show_progress_bar=True,
        normalize_embeddings=True
        )

        #############################################changed embedding structure


        # === Cross-encoder reranker ===
        RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
        print(f"Loading cross-encoder reranker: {RERANKER_MODEL}")
        self.reranker = CrossEncoder(RERANKER_MODEL)

    def _z_norm(self, scores: np.ndarray) -> np.ndarray:
        """Z-normalize scores: (x - mean) / std."""
        scores = np.asarray(scores, dtype=float)
        mean = scores.mean()
        std = scores.std()
        if std < 1e-8:
            return np.zeros_like(scores)
        return (scores - mean) / std

    def retrieve(self, question, top_k=8):
        """
        Two-stage retrieval:
        1) Hybrid BM25 + embedding + guideline_score to get top_n candidates.
        2) Cross-encoder reranks those candidates and returns top_k.
        """
        if (
            not getattr(self, "texts", None)
            or self.bm25 is None
            or self.embeddings is None
            or self.reranker is None
        ):
            return []

        question_tokens = question.lower().split()

        # --- Stage 1: Hybrid (BM25 + embeddings + guideline bias) ---
        bm25_scores = np.array(self.bm25.get_scores(question_tokens), dtype=float)

        q_emb = embedder.encode(
            "query: " + question,
            convert_to_tensor=True,
            normalize_embeddings=True
        )
        emb_scores = util.cos_sim(q_emb, self.embeddings)[0].cpu().numpy()

        z_bm25 = self._z_norm(bm25_scores)

        hybrid_scores = []
        for idx in range(len(self.texts)):
        # Simple, clean hybrid: BM25 + embeddings
            g_score = self.corpus_df.iloc[idx]["guideline_score"]
            score = (
                0.4 * z_bm25[idx]
                + 0.4 * emb_scores[idx]
                + 0.2 * g_score
            )

            #####################################################################changed score



            hybrid_scores.append((score, idx))

        # Take a wider pool for reranking (e.g. 5x top_k, at least 20)
        stage1_k = max(top_k * 4, 16)
        stage1_k = min(stage1_k, len(self.texts))

        stage1_candidates = sorted(
            hybrid_scores,
            key=lambda x: x[0],
            reverse=True
        )[:stage1_k]

        # --- Stage 2: Cross-encoder reranking ---
        pairs = [(question, self.texts[idx]) for _, idx in stage1_candidates]
        rerank_scores = self.reranker.predict(pairs)

        reranked = []
        for i, (_, idx) in enumerate(stage1_candidates):
            reranked.append((float(rerank_scores[i]), idx))

        # Final top_k after reranking
        final_idx = sorted(reranked, key=lambda x: x[0], reverse=True)[:top_k]

        results = []
        for score, idx in final_idx:
            row = self.corpus_df.iloc[idx]
            results.append({
                "doc_id": row["doc_id"],
                "page_num": int(row["page_num"]),
                "chunk_id": int(row["chunk_id"]),
                "text": row["text"],
                "score": float(score)  # this is the reranker score now
            })

        return results

######################################################################################################removed ragtriever class

# ---------------------- #
# 4. Load generator model (local FLAN-T5)
# ---------------------- #

# A smaller seq2seq model that should run on CPU:
GEN_MODEL_NAME = "google/flan-t5-base"
print("Loading local generator model:", GEN_MODEL_NAME)

gen_tokenizer = AutoTokenizer.from_pretrained(GEN_MODEL_NAME)
gen_model = AutoModelForSeq2SeqLM.from_pretrained(GEN_MODEL_NAME)


def generate_text(prompt: str, max_new_tokens: int = 128) -> str:
    """
    Local text generation using a small FLAN-T5 model.
    This runs fully on your machine, no HTTP or HF Inference API needed.
    """
    inputs = gen_tokenizer(prompt, return_tensors="pt", truncation=True)
    outputs = gen_model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,   # greedy decoding
        num_beams=1,
    )
    text = gen_tokenizer.decode(outputs[0], skip_special_tokens=True)
    return text.strip()


# ---------------------- #
# 5. Baseline and RAG answer functions
# ---------------------- #

def answer_without_rag(question):
    """
    Baseline: model sees only the question.
    """
    prompt = (
        "You are a helpful mental-health assistant. "
        "Answer the following question in a medically accurate, safe, and non-judgmental way. "
        "If you are not sure, say that you are not sure.\n\n"
        f"Question: {question}\n\n"
        "Answer in 3–5 short sentences.\n\n"
        "Answer:"
    )
    return generate_text(prompt, max_new_tokens=128)


def answer_with_rag(question, retriever: HybridRetriever, top_k=3):
    """
    Hybrid RAG:
    - Retrieve up to top_k=3 chunks (after reranking).
    - If context doesn't look clearly relevant (best_score < 0.05),
      fall back to baseline-style answer.
    """
    retrieved = retriever.retrieve(question, top_k=top_k)

    print("\n===============")
    print("QUESTION:", question)
    print("Retrieved chunks:")
    for i, r in enumerate(retrieved, start=1):
        print(
            f"\n[{i}] "
            f"Score={r['score']:.3f} | "
            f"Source={r['doc_id']} | "
            f"Page={r['page_num']}\n"
            f"{r['text'][:300]}..."
        )
    print("===============")


    # If context isn't clearly helpful, just answer like baseline
    if not is_context_clearly_relevant(question, retrieved):
        print("Context not clearly relevant -> using BASELINE style for this question.\n")
        return answer_without_rag(question)

    # Otherwise, use the context (plus model knowledge) to answer
    context_blocks = []
    for r in retrieved:
        meta = f"[{r['doc_id']} p.{r['page_num']}]"
        context_blocks.append(meta + " " + r["text"])

    context_text = "\n\n".join(context_blocks)

    prompt = (
    "You are a helpful mental-health assistant. Carefully read ALL of the CONTEXT below "
    "before answering. Consider information from every paragraph, not just the first one. "
    "If several parts of the context are relevant, combine them into your answer.\n\n"
    "If the context does not contain the answer, say that the information is not clearly stated "
    "in the documents instead of guessing.\n\n"
    "write your answer in your own words."
    "Do NOT copy sentences directly from the context."
    "Summarize the information concisely.\n\n"
    "Start with one sentence that defines or introduces the topic, then give 2–3 sentences "
    "describing the most important points, using ALL relevant information from the CONTEXT.\n\n"

    f"CONTEXT:\n{context_text}\n\n"
    f"Question: {question}\n\n"
    "Answer in 3–5 short sentences, directly addressing the question.\n\n"
    "Answer:"
    )


    return generate_text(prompt, max_new_tokens=128)


# ---------------------- #
# 6. Helper to quickly initialize RAG
# ---------------------- #

def init_rag():
    corpus_df = build_corpus_from_pdfs(DOCS_DIR)
    retriever = HybridRetriever(corpus_df)
    return retriever


if __name__ == "__main__":
    # Simple test
    retriever = init_rag()
    q = "What are common symptoms of depression?"
    print("\n[BASELINE]\n", answer_without_rag(q))
    print("\n[RAG]\n", answer_with_rag(q, retriever))