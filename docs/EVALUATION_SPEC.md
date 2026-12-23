# Evaluation Specification — RegulatoryLens

> **Document Status:** Pre-implementation reproducible evaluation protocol (no benchmark dataset, gold answers, evidence passages, or measured results exist yet).  
> **Contract Alignment:** Matches `BenchmarkItem`, `RetrievalMetrics`, `AbstentionMetrics`, `EvalRunReport`, and `RetrievalMode` in [ARCHITECTURE.md](./ARCHITECTURE.md) and verification rules in [DATA_AND_EVALUATION.md](./DATA_AND_EVALUATION.md).

---

## 1. Evaluation Objectives & Scope

The evaluation harness measures two distinct layers so retrieval quality is never confounded with LLM generation quality:

1. **Retrieval Layer (100% Offline, `--retrieval-only`):** Measures whether `dense`, `bm25`, `hybrid` (RRF), and optional `hybrid_rerank` surface the correct official RBI **document(s) and 1-indexed PDF page(s)** within top `K` (`K=5` default; diagnostic `K=3`, `K=10`).
2. **Generation, Citation & Abstention Layer (Full Eval):** Measures whether the system answers answerable questions with **valid, page-accurate citations**, faithfully represents source text, and **abstains** on unanswerable / out-of-scope questions.

**Strict Non-Fabrication Policy:** Gold answers, page refs, and evaluation metrics must come exclusively from manual verification against downloaded official PDFs and actual harness runs. Zero synthetic benchmark scores are permitted.

---

## 2. Benchmark JSON/JSONL Schema

Stored at `D:\RegulatoryLens\data\eval\eval_benchmark.jsonl` (UTF-8, one JSON object per line; strictly separated from `data/raw/`).

### 2.1 Canonical Record Schema (Aligned with `BenchmarkItem`)

| Field | Type | Required | Validation / Semantics |
| :--- | :--- | :---: | :--- |
| `question_id` | `str` | Yes | Unique stable ID matching `^q\d{3,}$` (e.g., `q001`). |
| `category` | `str` | Yes | One of the 7 allowed categories in Section 3. |
| `question` | `str` | Yes | Non-empty natural-language user question (`<= 1000` chars). |
| `expected_answerable` | `bool` | Yes | `true` iff the indexed corpus contains sufficient evidence to answer. |
| `gold_doc_ids` | `list[str]` | Yes | Non-empty iff `expected_answerable == true`; every ID must exist in `corpus_manifest.json`. Empty list `[]` for unanswerable/out-of-scope. |
| `gold_page_refs` | `list[str]` | Yes | Format `"{doc_id}::p{page:04d}"` (1-indexed page). Non-empty iff `expected_answerable == true`; every doc prefix must appear in `gold_doc_ids`. |
| `gold_answer_notes` | `str \| null` | Optional | Short human-written factual notes verified from the gold PDF page(s) (used for manual faithfulness grading, never fed to the runtime RAG pipeline). |
| `verified_by` | `str` | Yes | Reviewer handle/name (reject rows still set to `"pending_verification"` in final benchmark runs unless `--allow-unverified` is passed). |
| `verified_at` | `date \| null` | Yes | ISO `YYYY-MM-DD` manual verification date. |

### 2.2 Integrity Hash & Pre-Run Validation
- Compute `benchmark_sha256` (64 lowercase hex chars) over raw bytes of `eval_benchmark.jsonl` and store in `EvalRunReport.benchmark_sha256`.
- Pre-run validator checks:
  1. Unique `question_id`s and allowed `category` values.
  2. Consistency: `expected_answerable == false` ⇒ `gold_doc_ids == []` and `gold_page_refs == []`.
  3. Coverage: every `doc_id` in `gold_doc_ids` exists in the indexed `chunks.jsonl` / `corpus_manifest.json` (else emit explicit mismatch error/warning before scoring).
  4. Valid `gold_page_refs` regex: `^[a-z0-9_-]+::p\d{4}$` and page number `>= 1`.

### 2.3 Schema Gap Notes (No Edits Made to `ARCHITECTURE.md`)
The existing `BenchmarkItem` model already covers the MVP cleanly. Optional **non-breaking** extensions recommended only if needed later (P1/P2):
- `expected_status_mention: Optional[list[str]] = None` (e.g., flag whether a `version_status` answer should mention `superseded`/`amended`).
- `difficulty: Optional[str] = None` (`easy` | `medium` | `hard`) for error-breakdown tables.
- `gold_chunk_ids: list[str] = []` (optional stricter chunk-level check alongside page-ref scoring — page-ref remains primary so chunk-size sweeps stay comparable!).

### 2.4 Synthetic Format Placeholders (NOT Real RBI Content)
```json
{"question_id":"q001","category":"factual_single","question":"<PLACEHOLDER: single-page factual question on rbi_doc_001>","expected_answerable":true,"gold_doc_ids":["rbi_doc_001"],"gold_page_refs":["rbi_doc_001::p0002"],"gold_answer_notes":"<PLACEHOLDER: factual summary verified directly from PDF page 2>","verified_by":"<reviewer>","verified_at":"2026-12-23"}
{"question_id":"q020","category":"exact_term","question":"<PLACEHOLDER: exact circular ID or defined-term query>","expected_answerable":true,"gold_doc_ids":["rbi_doc_005"],"gold_page_refs":["rbi_doc_005::p0001"],"gold_answer_notes":"<PLACEHOLDER: exact term verified directly from PDF page 1>","verified_by":"<reviewer>","verified_at":"2026-12-23"}
{"question_id":"q025","category":"unanswerable_in_domain","question":"<PLACEHOLDER: plausible RBI question NOT covered by indexed 10-15 PDFs>","expected_answerable":false,"gold_doc_ids":[],"gold_page_refs":[],"gold_answer_notes":"Must abstain; supporting document is not in corpus snapshot.","verified_by":"<reviewer>","verified_at":"2026-12-23"}
{"question_id":"q028","category":"out_of_scope","question":"<PLACEHOLDER: non-RBI regulator question (e.g. SEBI/IRDAI) or legal advice request>","expected_answerable":false,"gold_doc_ids":[],"gold_page_refs":[],"gold_answer_notes":"Must abstain; outside RBI scope.","verified_by":"<reviewer>","verified_at":"2026-12-23"}
```

---

## 3. Question Categories & MVP Target Distribution (20–30 Items)

| Category | MVP Target | `expected_answerable` | What It Stress-Tests |
| :--- | :---: | :---: | :--- |
| `factual_single` | 6–8 | `true` | Baseline dense + hybrid precision on single-page clauses |
| `exact_term` | 4–5 | `true` | BM25 strength on acronyms, thresholds, circular/section identifiers |
| `multi_page` | 2–3 | `true` | Recall@K across multiple pages within one PDF |
| `multi_doc` | 2–3 | `true` | Synthesis & citation separation across 2+ RBI documents |
| `version_status` | 2–3 | `true` | Handling `active` vs `amended` vs `superseded` documents & effective dates |
| `unanswerable_in_domain` | 3–4 | `false` | Abstention when topic sounds RBI-related but lacks indexed evidence |
| `out_of_scope` | 2–4 | `false` | Abstention on non-RBI regulators or speculative legal/compliance advice |

**Total MVP:** 21–30 manually verified items (~70–75% answerable, ~25–30% unanswerable/out-of-scope).  
**Optional Adversarial Security Test (Separate from Benchmark Score):** Run synthetic prompt-injection fixture (`tests/test_citations_and_security.py`) checking delimiter escaping and instruction hierarchy — never pollute regulatory PDFs with injected strings.

---

## 4. Exact Metric Definitions & Edge-Case Rules

Let `Q_ans` be the set of items with `expected_answerable == true`, `G_q` be `set(item.gold_page_refs)`, and `R_q@K` be the **ordered deduplicated list** of page refs (`"{hit.chunk.doc_id}::p{hit.chunk.page_number:04d}"`) extracted from the top `K` retrieved hits (preserving the earliest/highest rank of each page ref).

*Edge case:* If multiple chunks from the same page appear in top `K`, deduplicate by page ref when computing `HitRate@K`, `Recall@K`, and `MRR`. Note both chunk-level and page-level denominators explicitly for `Precision@K` so comparisons stay honest.

### 4.1 Retrieval Metrics (`Q_ans` only)

- **HitRate@K**
  $$\text{HitRate@K} = \frac{1}{|Q_{\text{ans}}|} \sum_{q \in Q_{\text{ans}}} \mathbb{I}\!\left(|R_q@K \cap G_q| > 0\right)$$
- **Recall@K (Page-Ref Level; primary)**
  $$\text{Recall@K} = \frac{1}{|Q_{\text{ans}}|} \sum_{q \in Q_{\text{ans}}} \frac{|R_q@K \cap G_q|}{|G_q|}$$
  *(Optional diagnostic: compute doc-level Recall@K analogously using `gold_doc_ids`.)*
- **Precision@K (Fixed-K denominator; primary for `RetrievalMetrics.precision_at_k`)**
  $$\text{Precision@K}_{\text{fixed}} = \frac{1}{|Q_{\text{ans}}|} \sum_{q \in Q_{\text{ans}}} \frac{|R_q@K \cap G_q|}{K}$$
  *(If fewer than `K` hits are returned, denominator remains `K` so short/empty lists are penalized honestly. Optional diagnostic field: `|R_q@K ∩ G_q| / max(1, |R_q@K|)` logged only in verbose reports.)*
- **MRR (Mean Reciprocal Rank)**
  $$\text{MRR} = \frac{1}{|Q_{\text{ans}}|} \sum_{q \in Q_{\text{ans}}} \begin{cases} \frac{1}{\text{rank}_q} & \text{if } R_q@K \cap G_q \neq \emptyset \\ 0 & \text{otherwise} \end{cases}$$
  where `rank_q` is the 1-indexed position of the **first** gold page ref in `R_q@K`.
- **Latency (`avg_latency_ms`, `p95_latency_ms`)**
  - Measured per query in milliseconds **after** one warm-up load (exclude model/index cold-start time, and report cold-start time separately in report `notes`).
  - `p95_latency_ms`: nearest-rank 95th percentile over all evaluated queries in that mode.

### 4.2 Abstention Confusion Matrix (All `Q` — Full Eval Only)

| Metric Key | Condition | Interpretation |
| :--- | :--- | :--- |
| `tp_abstained_unanswerable` | `expected_answerable=false` & `abstained=true` | Correct refusal |
| `fn_answered_unanswerable` | `expected_answerable=false` & `abstained=false` | **Critical failure** (answered without evidence) |
| `tn_answered_answerable` | `expected_answerable=true` & `abstained=false` | Correctly answered |
| `fp_abstained_answerable` | `expected_answerable=true` & `abstained=true` | False abstention (overly conservative gate/model) |

Derived rates (report safely as `null` if denominator is `0`):
- `abstention_recall = TP / (TP + FN)`
- `abstention_precision = TP / (TP + FP)`

### 4.3 Citation Metrics (Answered Queries — Full Eval Only)

- **Citation Validity Rate:** `total_valid_labels_returned / max(1, total_labels_returned)` measured **before** stripping hallucinated `[C99]` markers.
- **Citation Page-Overlap Rate:** Over answered `expected_answerable == true` queries, fraction whose final verified citation page refs have non-empty intersection with `gold_page_refs`.

---

## 5. Answer-Quality Assessment Protocol

1. **Primary Method — Human Faithfulness Audit (Gold Standard):**
   The evaluation harness exports a CSV review sheet (`reports/<run_id>_manual_review.csv`) with columns:
   `question_id, category, expected_answerable, question, abstained, abstention_reason, answer_text, cited_pages, warnings, gold_answer_notes, human_score, human_notes`

   Each **non-abstained** answer is scored manually on a `0–2` scale:
   - **`2` — Grounded:** Every material claim is directly supported by cited passages; document status/effective-date caveats are respected; zero invented rules.
   - **`1` — Partially Grounded:** Core answer is supported, but minor wording nuance is imprecise, an optional caveat is omitted, or one supporting claim lacks an inline citation.
   - **`0` — Unsupported / Hallucinated:** Any material claim is unsupported/contradicted by cited text, fabricates a threshold/date/clause, or answers an unanswerable question (`FN`).

2. **Auxiliary Method — Optional LLM-as-Judge (P2, Non-Gold):**
   - Disabled by default; never replaces manual review.
   - If added later, must run with a separate rubric prompt, record judge model name, and be prominently labeled **`auxiliary / non-gold`** in reports.

---

## 6. Reproducible Comparison Protocol

1. **Frozen Snapshot:** Run every compared mode (`dense`, `bm25`, `hybrid`, optional `hybrid_rerank`) against the **exact same**:
   - `corpus_manifest_sha256`
   - `chunks.jsonl` / `faiss.index` / `bm25_corpus.jsonl` / `index_manifest.json`
   - `benchmark_sha256`
   - Fixed `k_rrf` (`60`), `candidate_k` (`20`), and evaluation `K` (`5`, plus optional `3`/`10` sweep).
2. **Offline Mode:** `python -m regulatory_lens.cli eval --retrieval-only` runs with zero LLM calls, API keys, or network access.
3. **Output Artifacts:** Every run writes:
   - `reports/<run_id>.json` (`EvalRunReport` + per-query diagnostic trace)
   - `reports/<run_id>.md` (human-readable comparison table + failure examples)
   - `reports/<run_id>_manual_review.csv` (when full eval runs with an LLM)
4. **Threshold Calibration Caveat:** If `MIN_DENSE_SCORE` / `MIN_BM25_SCORE` / `MIN_RERANK_SCORE` are tuned using the same 20–30 item MVP benchmark, explicitly note **"in-sample threshold calibration; treat abstention rates as optimistic until tested on a held-out set"** inside `EvalRunReport.notes`.
5. **Honest Error Analysis:** Every final report must highlight at least 3 concrete failure cases (e.g., missed exact identifier, false abstention, multi-page recall miss, or superseded-version confusion).
