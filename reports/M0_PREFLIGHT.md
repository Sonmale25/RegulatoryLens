# M0 Preflight Report — Repository & Environment Audit

> **Audit Date:** 2026-12-23  
> **Project Root:** `D:\RegulatoryLens`  
> **Milestone:** M0 — Engineering Foundation

---

## 1. Repository State

- **Git Status:** `git version 2.50.1.windows.1` installed; `D:\RegulatoryLens` is not yet initialized as a Git repository (`fatal: not a git repository`). No `.gitignore`, `.env`, `.env.example`, `pyproject.toml`, `README.md`, `src/`, or `tests/` exist yet.
- **Existing Documentation:**
  - `AGENTS.md`
  - `docs/PROJECT_BRIEF.md`
  - `docs/ARCHITECTURE.md`
  - `docs/DECISIONS.md`
  - `docs/DATA_AND_EVALUATION.md`
  - `docs/IMPLEMENTATION_PLAN.md`
  - `docs/CORPUS_CANDIDATES.md`
  - `docs/EVALUATION_SPEC.md`
  *(Note: The older numbered `01_`–`07_` filenames were previously consolidated into the unnumbered canonical filenames above.)*
- **Existing Directories:** `.cache/tmp`, `.cache/uv`, `data/raw`, `data/index`, `data/eval`, `docs`, `reports`.

---

## 2. Environment & Hardware Audit

| Check | Result |
| :--- | :--- |
| **Python 3.11** | **Available:** `Python 3.11.9` at `C:\Program Files\Python311\python.exe` (Python 3.9 and 3.13 are also installed; `.venv` will pin Python 3.11 explicitly). |
| **Storage (`C:`)** | `72.909 GB` (`74,658.5 MB`) free. |
| **Storage (`D:`)** | `28.600 GB` (`29,286.4 MB`) free. All project artifacts, `.venv`, and caches will remain under `D:\RegulatoryLens`. |
| **GPU (`nvidia-smi`)** | `NVIDIA GeForce RTX 4050 Laptop GPU`, `6141 MiB` VRAM, driver `591.66`. |
| **Ollama** | `ollama version is 0.40.18`, `OLLAMA_MODELS=D:\OllamaModels`. Installed models: `qwen-fast:latest` (`6.6 GB`), `qwen3.5:9b` (`6.6 GB`), `glm-5.3:cloud`. |
| **Secrets** | No API keys or credentials inspected or printed. |

---

## 3. M0 Acceptance Criteria (Defined Before Implementation)

1. `pyproject.toml` defines a clean `src/`-layout Python 3.11 package (`regulatory_lens`) with minimal M0 dependencies (`pydantic`, `pydantic-settings`) and dev tools (`pytest`, `ruff`).
2. `D:\RegulatoryLens\.venv` uses Python 3.11.9 with `regulatory_lens` installed in editable mode (`-e .[dev]`) and caches kept on `D:`.
3. Importing `regulatory_lens` or instantiating `Settings()` creates **zero** directories as a side effect.
4. `Settings` loads defaults rooted in `D:\RegulatoryLens`, supports env-var overrides, validates `log_level` and numeric constraints, and masks optional API keys via `SecretStr`.
5. `ensure_directories(settings)` explicitly creates `data/{raw,processed,index,eval}`, `reports/`, and `.cache/{tmp,pip,huggingface,torch}`.
6. `configure_logging()` configures `"regulatory_lens"` with configurable level, consistent formatting, idempotent handler setup, and secret redaction.
7. `.gitignore` and `.env.example` protect secrets, `.venv`, caches, and generated artifacts without ignoring `docs/`, `tests/`, or `data/eval/`.
8. `pytest`, `ruff check .`, and `ruff format --check .` pass cleanly from `D:\RegulatoryLens`.
