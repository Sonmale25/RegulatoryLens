"""JSON, Markdown, and manual-review CSV report writers for evaluation runs."""

from __future__ import annotations

import csv
import io
import os
import re
import tempfile
from pathlib import Path

from regulatory_lens.evaluation.runner import EvaluationResult

_SAFE_RUN_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")

MANUAL_REVIEW_COLUMNS: tuple[str, ...] = (
    "question_id",
    "category",
    "expected_answerable",
    "question",
    "abstained",
    "abstention_reason",
    "answer_text",
    "cited_pages",
    "warnings",
    "gold_answer_notes",
    "human_score",
    "human_notes",
)


def _validate_run_id(run_id: str) -> str:
    if not _SAFE_RUN_ID_RE.match(run_id) or ".." in run_id:
        raise ValueError(f"Unsafe run_id for report filenames: {run_id!r}")
    return run_id


def _write_text_atomic(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
            newline="\n",
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(content)
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def _render_markdown(result: EvaluationResult) -> str:
    report = result.report
    kind_label = (
        "Retrieval-Only Evaluation"
        if result.evaluation_kind == "retrieval_only"
        else "Full End-to-End Evaluation"
    )
    lines = [
        f"# RegulatoryLens Evaluation Report — `{report.run_id}`",
        "",
        f"- **Type:** {kind_label}",
        f"- **Created (UTC):** `{report.created_at.isoformat()}`",
        f"- **Embedding Model:** `{report.embedding_model}`",
        f"- **LLM Provider / Model:** `{report.llm_provider or 'None (retrieval-only)'}`"
        f" / `{report.llm_model or 'None'}`",
        f"- **Corpus Docs / Chunks:** `{report.corpus_doc_count}` / `{report.corpus_chunk_count}`",
        f"- **Corpus Manifest SHA-256:** `{report.corpus_manifest_sha256}`",
        f"- **Benchmark SHA-256:** `{report.benchmark_sha256}`",
        "",
        "## Retrieval Metrics",
        "",
        "| Mode | K | Queries | HitRate@K | Recall@K | Precision@K | MRR | Avg ms | P95 ms |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for m in report.retrieval_metrics:
        lines.append(
            f"| `{m.mode.value}` | {m.k} | {m.num_queries} | "
            f"{m.hit_rate_at_k:.4f} | {m.recall_at_k:.4f} | {m.precision_at_k:.4f} | "
            f"{m.mrr:.4f} | {m.avg_latency_ms:.2f} | {m.p95_latency_ms:.2f} |"
        )

    if report.abstention_metrics is not None:
        a = report.abstention_metrics
        validity_str = (
            f"{report.citation_validity_rate:.4f}"
            if report.citation_validity_rate is not None
            else "N/A"
        )
        overlap_str = (
            f"{report.citation_page_overlap_rate:.4f}"
            if report.citation_page_overlap_rate is not None
            else "N/A"
        )
        lines.extend(
            [
                "",
                "## Abstention Confusion Matrix",
                "",
                f"- **TP (unanswerable, abstained):** {a.tp_abstained_unanswerable}",
                f"- **FN (unanswerable, answered):** {a.fn_answered_unanswerable}",
                f"- **TN (answerable, answered):** {a.tn_answered_answerable}",
                f"- **FP (answerable, abstained):** {a.fp_abstained_answerable}",
                "",
                f"- **Citation Validity Rate:** {validity_str}",
                f"- **Citation Page-Overlap Rate:** {overlap_str}",
            ]
        )

    if report.notes:
        lines.extend(["", "## Notes", ""])
        for note in report.notes:
            lines.append(f"- {note}")

    lines.append("")
    return "\n".join(lines)


def _render_manual_review_csv(rows: list[dict[str, str]]) -> str:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(MANUAL_REVIEW_COLUMNS))
    writer.writeheader()
    for row in rows:
        writer.writerow({col: row.get(col, "") for col in MANUAL_REVIEW_COLUMNS})
    return buffer.getvalue()


def write_eval_reports(
    result: EvaluationResult,
    reports_dir: Path,
) -> dict[str, Path]:
    """Write JSON, Markdown, and (for full eval) manual-review CSV reports safely.

    Refuses to overwrite existing files sharing the same ``run_id``.
    """
    run_id = _validate_run_id(result.report.run_id)
    target_dir = Path(reports_dir).resolve()

    json_path = (target_dir / f"{run_id}.json").resolve()
    md_path = (target_dir / f"{run_id}.md").resolve()
    outputs: dict[str, Path] = {"json": json_path, "markdown": md_path}

    include_csv = result.evaluation_kind == "full" and bool(result.manual_review_rows)
    csv_path: Path | None = None
    if include_csv:
        csv_path = (target_dir / f"{run_id}_manual_review.csv").resolve()
        outputs["manual_review_csv"] = csv_path

    for out_path in outputs.values():
        if not out_path.is_relative_to(target_dir):
            raise ValueError(f"Unsafe report output path outside reports_dir: {out_path}")
        if out_path.exists():
            raise FileExistsError(f"Refusing to overwrite existing evaluation report: {out_path}")

    _write_text_atomic(json_path, result.report.model_dump_json(indent=2) + "\n")
    _write_text_atomic(md_path, _render_markdown(result))
    if csv_path is not None:
        _write_text_atomic(csv_path, _render_manual_review_csv(result.manual_review_rows))

    return outputs
