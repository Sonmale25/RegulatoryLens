# Data & Evaluation Plan — RegulatoryLens

> **Document Status:** Pre-implementation specification. **No RBI PDFs have been downloaded, no URLs or circular identifiers are asserted, and no benchmark results exist yet.**

---

## 1. Official RBI Source Verification Protocol

Because RegulatoryLens is an evidence-first system, every PDF placed in `data/raw/` must pass this manual verification checklist before being registered in `data/corpus_manifest.json`. Automated scraping is out of scope for MVP.

| Step | Verification Check | Recorded Field / Action |
| :---: | :--- | :--- |
| **1. Official Origin** | Download directly from the official Reserve Bank of India website (`rbi.org.in` domain over verified HTTPS). Reject third-party blogs, aggregators, mirrors, or re-hosted PDFs. | `source_url` (exact official download/landing URL), `regulator: "RBI"` |
| **2. Integrity Hash** | Compute SHA-256 of the downloaded local PDF (`Get-FileHash -Algorithm SHA256 <file>`). | `sha256` (64 hex chars; re-checked at every ingest) |
| **3. Timestamp** | Record UTC date/time when the file was downloaded/verified. | `retrieved_at` (ISO-8601 UTC) |
| **4. Identity Metadata** | Copy exact title, document type (e.g., Master Direction, Master Circular, Notification, FAQ — *as printed on the document*), and reference/circular number directly from page 1 / header. Leave `null` if absent; never guess. | `title`, `document_type`, `circular_number` |
| **5. Text Selectability** | Open PDF locally and confirm body text is selectable (not a scanned image). Check total page count. | `page_count`; exclude or flag image-only PDFs for MVP |
| **6. Version & Effective Date** | Follow Section 2 below to record issue date, effective date, and superseded/amended status. | `issue_date`, `effective_date`, `effective_date_status`, `status`, `supersedes_doc_id` |
| **7. Local Storage** | Save under `data/raw/` (gitignored) using stable slug naming matching `doc_id` (e.g., `rbi_doc_001.pdf`). | `file_path` |

---

## 2. Document Versioning, Amendments & Effective Dates

Financial regulations change frequently; displaying an outdated rule as current is a critical failure mode.

### 2.1 Allowed Status Values
- `active` — Verified on official RBI listing as currently applicable as of `retrieved_at` (no superseding document noted on the listing/document checked).
- `amended` — Original document remains in force as modified by one or more later circulars/directions; list known amending IDs in `amended_by_doc_ids` if indexed.
- `superseded` — Replaced by a newer document; include `supersedes_doc_id` on the newer document and note in `notes` on the older one.
- `draft` — Consultation paper or draft guideline (not final binding rule).
- `pending_verification` — Default until manually confirmed against the official source.

### 2.2 Effective Date Rules
Never infer or fabricate an effective date from a filename or assumption. Use `effective_date_status`:
- `verified` — Exact effective date explicitly stated in the document text (recorded in `effective_date`, ISO `YYYY-MM-DD`).
- `immediate_on_issue` — Document explicitly states "with immediate effect" (record `issue_date` in `effective_date` and note quote in `notes`).
- `not_specified` — Document does not state a separate effective date (`effective_date: null`).
- `pending_verification` — Not yet manually checked (`effective_date: null`).

### 2.3 Handling Conflicting Versions in the Corpus
- If both an older and newer version of the same rule are indexed (useful for historical comparison or testing version awareness), **keep both** with explicit `status` and `supersedes_doc_id` links.
- UI citation cards MUST visibly show `status`, `issue_date`, and `effective_date` (or `"Not specified / pending verification"`).
- System prompt instructs the LLM to state document status/date whenever citing a `superseded`, `amended`, or `draft` document and **never** assert regulatory currency beyond the corpus snapshot timestamp (`retrieved_at`).

---

## 3. Corpus Selection Criteria & Manifest Template

- **Target MVP Size:** **10–15 verified official RBI PDFs** (small enough for single-day ingestion, manual inspection, and benchmark authoring; diverse enough to test hybrid retrieval).
- **Recommended Mix (choose manually once ready):** A balanced set of text-selectable documents across distinct topics/types (e.g., Master Directions, Notifications, Circulars, FAQs) so both semantic questions and exact-identifier queries occur naturally.
- **No fabricated entries:** Below is a strictly **placeholder template** for `data/corpus_manifest.example.json`:

```json
[
  {
    "doc_id": "rbi_doc_001",
    "regulator": "RBI",
    "title": "<Exact title copied from page 1 of verified PDF>",
    "document_type": "pending_verification",
    "circular_number": null,
    "version_label": null,
    "issue_date": null,
    "effective_date": null,
    "effective_date_status": "pending_verification",
    "status": "pending_verification",
    "source_url": "https://<verified-official-rbi-url>",
    "retrieved_at": null,
    "file_path": "data/raw/rbi_doc_001.pdf",
    "sha256": "<64-hex-char-sha256-of-local-pdf>",
    "page_count": null,
    "supersedes_doc_id": null,
    "amended_by_doc_ids": [],
    "notes": "Placeholder template only — replace with verified metadata before ingest."
  }
]
```

*(Optionally also record a `data/corpus_snapshot.md` note listing verification date and any known skipped scanned pages.)*

---

## 4. Reproducible Retrieval & Abstention Benchmark

### 4.1 Dataset Target & Categories
Target: **20–30 manually verified Q&A items** stored in `data/eval/eval_benchmark.jsonl` (strictly separated from `data/raw/`). Every answerable item must be manually checked against the exact PDF page(s) before locking the file.

| Category | Target Count (of 20–30) | Purpose | `expected_answerable` |
| :--- | :---: | :--- | :---: |
| `factual_single` | 6–8 | Direct factual/rule lookup answered on a single PDF page | `true` |
| `exact_term` | 4–5 | Acronyms, thresholds, or exact identifier queries (highlights BM25 value) | `true` |
| `multi_page` / `multi_doc` | 4–6 | Synthesis spanning multiple pages or documents | `true` |
| `version_status` | 2–3 | Questions testing effective date / amended / superseded awareness | `true` |
| `unanswerable_in_domain` | 3–4 | Plausible RBI questions **not** covered by the indexed 10–15 PDFs | `false` |
| `out_of_scope` | 2–4 | Non-RBI regulator or speculative legal-advice questions | `false` |

### 4.2 Benchmark JSONL Format (Synthetic Placeholder Example)

*(Strictly synthetic schema illustration — NOT real RBI content or questions.)*

```json
{"question_id":"q001","category":"factual_single","question":"<Manually written question answered by rbi_doc_001 page 3>","expected_answerable":true,"gold_doc_ids":["rbi_doc_001"],"gold_page_refs":["rbi_doc_001::p0003"],"gold_answer_notes":"<Short factual note verified directly from PDF page 3>","verified_by":"<reviewer-name>","verified_at":"2026-12-23"}
{"question_id":"q025","category":"out_of_scope","question":"<Question about a non-RBI regulator or unindexed circular>","expected_answerable":false,"gold_doc_ids":[],"gold_page_refs":[],"gold_answer_notes":"Must abstain; not in indexed RBI corpus.","verified_by":"<reviewer-name>","verified_at":"2026-12-23"}
```

*(Note: Fix placeholder note text to plain English when writing real rows — no non-ASCII stray chars.)*

### 4.3 Retrieval Metrics (Pure Functions in `evaluation/metrics.py`)

Evaluated over **answerable** items (`expected_answerable == true`) at page reference granularity (`"{doc_id}::p{page:04d}"`), deduplicating repeated chunks from the same page when scoring page-level hits:

- **HitRate@K:** Fraction of queries where at least 1 gold page ref appears in the top `K` retrieved hits.
- **Recall@K:** Mean over queries of `|retrieved_pages@K ∩ gold_pages| / |gold_pages|`.
- **Precision@K:** Mean over queries of `|retrieved_pages@K ∩ gold_pages| / |unique_retrieved_pages@K|` (or `/ K` documented explicitly — use `/ K` for standard fixed-K comparability and log both if helpful).
- **MRR (Mean Reciprocal Rank):** Mean over queries of `1 / rank_of_first_gold_page` (0 if absent from top `K`).
- **Latency:** `avg_latency_ms` and `p95_latency_ms` per query (measured after warm index load, excluding one-time model startup).

### 4.4 Abstention & Citation Metrics (Full End-to-End Eval)

Evaluated when an LLM provider is configured (skipped cleanly under `--retrieval-only`):
- **Abstention Confusion Matrix:**
  - `TP`: `expected_answerable == false` AND `abstained == true` (correctly refused)
  - `FN`: `expected_answerable == false` AND `abstained == false` (answered when it should have abstained — **critical failure**)
  - `TN`: `expected_answerable == true` AND `abstained == false` (correctly answered)
  - `FP`: `expected_answerable == true` AND `abstained == true` (overly cautious false abstention)
- **Citation Validity Rate:** Fraction of inline citation labels returned by the LLM that matched valid supplied `EvidenceBundle` labels (measured *before* stripping).
- **Citation Page-Overlap Rate:** For answered `expected_answerable == true` items, fraction whose cited page refs overlap `gold_page_refs`.

### 4.5 Manual Faithfulness Review Rubric (Human Audit)

Eval harness exports an optional CSV review sheet (`question_id`, `question`, `answer_text`, `abstained`, `cited_pages`, `gold_answer_notes`, `human_score`, `human_notes`). Score each non-abstained answer manually:
- **`2` (Grounded):** Every material claim is directly supported by cited excerpts with accurate status/dates and no invented claims.
- **`1` (Partially Grounded):** Core answer supported, but contains minor omission, imprecise wording, or missing citation on a supporting sentence.
- **`0` (Unsupported / Hallucinated):** Material claim unsupported or contradicted by cited text, fabricated rule, or failed abstention.

*(Any optional LLM-as-judge score added post-MVP must be labeled clearly as **auxiliary / non-gold** and never substituted for human scoring.)*

---

## 5. Reproducible Comparison Protocol

Every benchmark run MUST satisfy:
1. **Frozen snapshot:** Compare `dense`, `bm25`, `hybrid` (RRF), and optional `hybrid_rerank` against the **exact same** `corpus_manifest_sha256`, `chunks.jsonl`, and `benchmark_sha256`.
2. **Recorded environment:** Log `embedding_model`, `reranker_model`, `llm_provider`, `llm_model`, `k_rrf`, `candidate_k`, `top_k`, and timestamp inside `EvalRunReport`.
3. **Offline capability:** `python -m regulatory_lens.cli eval --retrieval-only` runs with zero LLM calls or API keys.
4. **Honest reporting:** Publish both wins and failure cases (e.g., queries where `bm25` beat `dense`, queries causing false abstentions). **Zero fabricated numbers, projections, or cherry-picked baselines.**
5. **No test leakage into tuning:** Keep abstention threshold adjustments documented as parameter sweeps rather than silent overfitting; ideally note if thresholds were tuned on the same 20–30 item set (caveat explicitly in report notes).
