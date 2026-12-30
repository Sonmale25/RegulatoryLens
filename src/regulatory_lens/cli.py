"""Thin command-line interface for RegulatoryLens (ingest, query, eval)."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from pydantic import ValidationError

from regulatory_lens.config import Settings, get_settings
from regulatory_lens.evaluation.reporter import write_eval_reports
from regulatory_lens.evaluation.runner import (
    EvaluationResult,
    load_benchmark,
    run_full_evaluation,
    run_retrieval_evaluation,
)
from regulatory_lens.exceptions import (
    ProviderUnavailableError,
    RegulatoryLensError,
)
from regulatory_lens.generation.generator import GroundedGenerator
from regulatory_lens.generation.providers import LLMProvider, MockLLMProvider
from regulatory_lens.indexing.builder import build_index
from regulatory_lens.ingestion.checksum import compute_sha256
from regulatory_lens.logging_config import configure_logging
from regulatory_lens.models import AnswerResponse, RetrievalMode
from regulatory_lens.pipeline import QueryPipeline
from regulatory_lens.retrieval.retriever import HybridRetriever

_MODE_CHOICES = tuple(mode.value for mode in RetrievalMode)
_DISCLAIMER = "Note: RegulatoryLens is an MVP research tool, not legal or compliance advice."


def _parse_mode(value: str) -> RetrievalMode:
    mode = RetrievalMode(value)
    if mode is RetrievalMode.HYBRID_RERANK:
        raise ValueError(
            "Retrieval mode 'hybrid_rerank' is not yet implemented (optional M5 reranker)."
        )
    return mode


def _build_llm_provider(provider_name: str) -> LLMProvider:
    normalized = provider_name.strip().lower()
    if normalized == "mock":
        return MockLLMProvider()
    raise ProviderUnavailableError(
        f"LLM provider {normalized!r} is not yet implemented. Only 'mock' is currently supported."
    )


def build_parser() -> argparse.ArgumentParser:
    """Construct the stdlib ``argparse`` parser for ``ingest``, ``query``, and ``eval``."""
    parser = argparse.ArgumentParser(
        prog="regulatory-lens",
        description="Evidence-first RAG research CLI for official RBI documents.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_parser = subparsers.add_parser(
        "ingest",
        help="Verify PDFs, extract 1-indexed pages, chunk, and build local index artifacts.",
    )
    ingest_parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Path to corpus_manifest.json (defaults to <data_dir>/corpus_manifest.json).",
    )
    ingest_parser.add_argument(
        "--raw-dir",
        type=Path,
        default=None,
        help="Directory containing official RBI PDFs (defaults to settings.raw_data_dir).",
    )
    ingest_parser.add_argument(
        "--index-dir",
        type=Path,
        default=None,
        help="Output directory for index artifacts (defaults to settings.index_dir).",
    )
    ingest_parser.add_argument(
        "--strict",
        action="store_true",
        help="Abort ingestion on the first document verification or extraction failure.",
    )

    query_parser = subparsers.add_parser(
        "query",
        help="Run a single natural-language question through the RAG pipeline.",
    )
    query_parser.add_argument("question", help="Regulatory question to answer.")
    query_parser.add_argument(
        "--mode",
        choices=_MODE_CHOICES,
        default=RetrievalMode.HYBRID.value,
        help="Retrieval mode (default: hybrid).",
    )
    query_parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Maximum retrieved chunks passed to generation (defaults to settings.top_k).",
    )
    query_parser.add_argument(
        "--candidate-k",
        type=int,
        default=None,
        help="Candidates per retriever before fusion (defaults to settings.candidate_k).",
    )
    query_parser.add_argument(
        "--rrf-k",
        type=int,
        default=None,
        help="Reciprocal Rank Fusion constant (defaults to settings.rrf_k).",
    )
    query_parser.add_argument(
        "--index-dir",
        type=Path,
        default=None,
        help="Directory containing built index artifacts (defaults to settings.index_dir).",
    )
    query_parser.add_argument(
        "--provider",
        type=str,
        default=None,
        help="LLM provider override (defaults to settings.llm_provider).",
    )
    query_parser.add_argument(
        "--json",
        action="store_true",
        help="Emit the AnswerResponse as formatted JSON instead of plain text.",
    )

    eval_parser = subparsers.add_parser(
        "eval",
        help="Run benchmark evaluation and write JSON/Markdown (and optional CSV) reports.",
    )
    eval_parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Evaluate retrieval offline across dense, bm25, and hybrid without invoking an LLM.",
    )
    eval_parser.add_argument(
        "--benchmark",
        type=Path,
        default=None,
        help="Path to eval_benchmark.jsonl (defaults to <eval_dir>/eval_benchmark.jsonl).",
    )
    eval_parser.add_argument(
        "--index-dir",
        type=Path,
        default=None,
        help="Directory containing built index artifacts (defaults to settings.index_dir).",
    )
    eval_parser.add_argument(
        "--reports-dir",
        type=Path,
        default=None,
        help="Output directory for evaluation reports (defaults to settings.reports_dir).",
    )
    eval_parser.add_argument(
        "--mode",
        choices=_MODE_CHOICES,
        default=RetrievalMode.HYBRID.value,
        help="Retrieval mode for full evaluation (default: hybrid).",
    )
    eval_parser.add_argument(
        "--k",
        type=int,
        default=None,
        help="Cutoff K for retrieval metrics (defaults to settings.top_k).",
    )
    eval_parser.add_argument(
        "--candidate-k",
        type=int,
        default=None,
        help="Candidates per retriever before fusion (defaults to settings.candidate_k).",
    )
    eval_parser.add_argument(
        "--rrf-k",
        type=int,
        default=None,
        help="Reciprocal Rank Fusion constant (defaults to settings.rrf_k).",
    )
    eval_parser.add_argument(
        "--run-id",
        type=str,
        default=None,
        help="Optional safe identifier used in report filenames.",
    )
    eval_parser.add_argument(
        "--provider",
        type=str,
        default=None,
        help="LLM provider override for full evaluation (defaults to settings.llm_provider).",
    )

    return parser


def _print_query_response(response: AnswerResponse) -> None:
    if response.provider_name == "mock":
        print("[MOCK OUTPUT] Deterministic mock provider response — not generated by a live LLM.")

    if response.abstained:
        print("Status: ABSTAINED")
        reason = response.abstention_reason or response.answer_text
        print(f"Reason: {reason}")
    else:
        print("Answer:")
        print(response.answer_text)

    if response.citations:
        print("Citations:")
        for citation in response.citations:
            circular = citation.circular_number or "Not specified / pending verification"
            print(
                f"  [{citation.label}] {citation.title} "
                f"({citation.doc_id}, p.{citation.page_number}, "
                f"status={citation.status.value}, circular={circular})"
            )

    if response.warnings:
        print("Warnings:")
        for warning in response.warnings:
            print(f"  - {warning}")

    if response.timings_ms:
        timing_parts = [f"{name}={value:.2f}ms" for name, value in response.timings_ms.items()]
        print(f"Timings: {', '.join(timing_parts)}")

    print(_DISCLAIMER)


def _print_eval_summary(result: EvaluationResult, written_paths: dict[str, Path]) -> None:
    report = result.report
    print(f"Evaluation complete: {report.run_id} ({result.evaluation_kind})")
    print(
        f"Corpus: {report.corpus_doc_count} docs, {report.corpus_chunk_count} chunks "
        f"(embedding={report.embedding_model})"
    )

    for metrics in report.retrieval_metrics:
        print(
            f"  [{metrics.mode.value}] K={metrics.k} queries={metrics.num_queries} "
            f"HitRate@K={metrics.hit_rate_at_k:.4f} Recall@K={metrics.recall_at_k:.4f} "
            f"Precision@K={metrics.precision_at_k:.4f} MRR={metrics.mrr:.4f} "
            f"avg={metrics.avg_latency_ms:.2f}ms p95={metrics.p95_latency_ms:.2f}ms"
        )

    if report.abstention_metrics is not None:
        ab = report.abstention_metrics
        validity = (
            f"{report.citation_validity_rate:.4f}"
            if report.citation_validity_rate is not None
            else "N/A"
        )
        overlap = (
            f"{report.citation_page_overlap_rate:.4f}"
            if report.citation_page_overlap_rate is not None
            else "N/A"
        )
        print(
            "Abstention: "
            f"TP={ab.tp_abstained_unanswerable} FN={ab.fn_answered_unanswerable} "
            f"TN={ab.tn_answered_answerable} FP={ab.fp_abstained_answerable}"
        )
        print(f"Citation Validity Rate: {validity}")
        print(f"Citation Page-Overlap Rate: {overlap}")

    print("Reports written:")
    for label, path in written_paths.items():
        print(f"  - {label}: {path}")


def _cmd_ingest(args: argparse.Namespace, settings: Settings) -> int:
    manifest_path = (
        args.manifest if args.manifest is not None else settings.data_dir / "corpus_manifest.json"
    )
    raw_dir = args.raw_dir if args.raw_dir is not None else settings.raw_data_dir
    index_dir = args.index_dir if args.index_dir is not None else settings.index_dir

    result = build_index(
        manifest_path,
        raw_dir,
        index_dir,
        settings=settings,
        strict=args.strict,
    )

    if result.ingestion.failures:
        print("Index build completed with partial failures.")
    else:
        print("Index build completed.")

    print(
        f"Documents: {result.manifest.doc_count} succeeded, "
        f"{result.ingestion.documents_failed} failed"
    )
    print(f"Chunks: {result.manifest.chunk_count}")
    print(f"Skipped low-text pages: {result.manifest.skipped_low_text_pages}")
    print(f"Index directory: {result.index_dir}")

    if result.artifacts:
        print("Artifacts:")
        for name, path in result.artifacts.items():
            print(f"  - {name}: {path}")

    if result.ingestion.failures:
        print("Failures:")
        for failure in result.ingestion.failures:
            print(
                f"  - [{failure.stage}] {failure.doc_id} ({failure.error_type}): {failure.message}"
            )

    return 0


def _cmd_query(args: argparse.Namespace, settings: Settings) -> int:
    mode = _parse_mode(args.mode)
    provider_name = args.provider if args.provider is not None else settings.llm_provider
    provider = _build_llm_provider(provider_name)

    index_dir = args.index_dir if args.index_dir is not None else settings.index_dir
    top_k = args.top_k if args.top_k is not None else settings.top_k
    candidate_k = args.candidate_k if args.candidate_k is not None else settings.candidate_k
    rrf_k = args.rrf_k if args.rrf_k is not None else settings.rrf_k

    retriever = HybridRetriever.from_index_dir(index_dir, settings=settings)
    generator = GroundedGenerator(provider)
    pipeline = QueryPipeline(retriever, generator)
    response = pipeline.run_query(
        args.question,
        mode=mode,
        top_k=top_k,
        candidate_k=candidate_k,
        rrf_k=rrf_k,
    )

    if args.json:
        print(response.model_dump_json(indent=2))
    else:
        _print_query_response(response)
    return 0


def _cmd_eval(args: argparse.Namespace, settings: Settings) -> int:
    benchmark_path = (
        args.benchmark if args.benchmark is not None else settings.eval_dir / "eval_benchmark.jsonl"
    )
    index_dir = args.index_dir if args.index_dir is not None else settings.index_dir
    reports_dir = args.reports_dir if args.reports_dir is not None else settings.reports_dir
    k = args.k if args.k is not None else settings.top_k
    candidate_k = args.candidate_k if args.candidate_k is not None else settings.candidate_k
    rrf_k = args.rrf_k if args.rrf_k is not None else settings.rrf_k

    benchmark_items = load_benchmark(benchmark_path)
    benchmark_sha256 = compute_sha256(benchmark_path)

    if args.retrieval_only:
        retriever = HybridRetriever.from_index_dir(index_dir, settings=settings)
        result = run_retrieval_evaluation(
            benchmark_items,
            retriever,
            benchmark_sha256=benchmark_sha256,
            index_manifest=retriever.manifest,
            k=k,
            candidate_k=candidate_k,
            rrf_k=rrf_k,
            run_id=args.run_id,
        )
    else:
        mode = _parse_mode(args.mode)
        provider_name = args.provider if args.provider is not None else settings.llm_provider
        provider = _build_llm_provider(provider_name)
        retriever = HybridRetriever.from_index_dir(index_dir, settings=settings)
        generator = GroundedGenerator(provider)
        pipeline = QueryPipeline(retriever, generator)
        result = run_full_evaluation(
            benchmark_items,
            pipeline,
            benchmark_sha256=benchmark_sha256,
            index_manifest=retriever.manifest,
            llm_provider=provider.provider_name,
            llm_model=provider.model_name,
            mode=mode,
            k=k,
            candidate_k=candidate_k,
            rrf_k=rrf_k,
            run_id=args.run_id,
        )

    written_paths = write_eval_reports(result, reports_dir)
    _print_eval_summary(result, written_paths)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Parse arguments and dispatch to the selected CLI command."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        settings = get_settings()
        configure_logging(settings.log_level)

        if args.command == "ingest":
            return _cmd_ingest(args, settings)
        if args.command == "query":
            return _cmd_query(args, settings)
        if args.command == "eval":
            return _cmd_eval(args, settings)

        raise ValueError(f"Unsupported command: {args.command!r}")
    except ValidationError:
        print(
            "Error: Invalid configuration detected. "
            "Verify environment variables and .env settings.",
            file=sys.stderr,
        )
        return 1
    except (RegulatoryLensError, FileNotFoundError, FileExistsError, OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
