# M0 Independent Code & QA Review — RegulatoryLens

> **Review Mode:** Read-only independent subagent review (`research` agent)  
> **Review Date:** 2026-12-23  
> **Reviewed Artifacts:** `pyproject.toml`, `.gitignore`, `.env.example`, `src/regulatory_lens/{__init__.py,config.py,logging_config.py,exceptions.py}`, `tests/{test_config.py,test_logging.py}`, `reports/M0_PREFLIGHT.md`

---

## Summary
Overall, the M0 foundation is clean, minimal, and adheres to `AGENTS.md` and `docs/ARCHITECTURE.md` (strict import boundaries, zero side-effect directory creation on import, `SecretStr` masking, Python 3.11 pinning, and no premature RAG dependencies).

## Findings & Resolution Status

| Severity | # | Finding | File(s) | Status |
| :---: | :---: | :--- | :--- | :--- |
| **High** | 1 | `test_settings_defaults_and_no_import_side_effects` fails when host `HF_HOME` / `TORCH_HOME` env vars are set; `test_settings_env_var_overrides` didn't isolate CWD from `.env`. | `tests/test_config.py` | **Fixed** (added `autouse` env-clearing fixture + `monkeypatch.chdir(tmp_path)`) |
| **High** | 2 | `ruff check .` and `ruff format --check .` scanned `.cache/` and `docs/` because `extend-exclude` was missing. | `pyproject.toml` | **Fixed** (added `extend-exclude = [".cache", ".venv", "data", "reports", "docs"]`) |
| **Medium** | 3 | Relative path overrides (`DATA_DIR`, `CACHE_DIR`, `REPORTS_DIR`, `HF_HOME`, `TORCH_HOME`) were not resolved against `project_root`. | `src/regulatory_lens/config.py` | **Fixed** (resolved `project_root` and relative path overrides against `project_root`) |
| **Medium** | 4 | `llm_provider` accepted arbitrary strings without validation. | `src/regulatory_lens/config.py` | **Fixed** (validated against `{"mock", "ollama", "openai_compatible", "gemini"}`) |
| **Medium** | 5 | Missing tests for `AIza...`, `api_key=...`, and `configure_logging` invalid level `ConfigurationError`; `SecretRedactingFilter` also attached at logger level + `exc_text` redaction. | `src/regulatory_lens/logging_config.py`, `tests/test_logging.py` | **Fixed** |
| **Low** | 6 | `.env.example` omitted commented `DATA_DIR` and `REPORTS_DIR` overrides. | `.env.example` | **Fixed** |
| **Info** | 7 | `docs/IMPLEMENTATION_PLAN.md` lists `models.py` & `corpus_manifest.example.json` in M0, while this M0 prompt scopes M0 strictly to engineering foundation (`config`, `logging`, `exceptions`, packaging, venv). | `docs/IMPLEMENTATION_PLAN.md`, `reports/M0_PREFLIGHT.md` | **Acknowledged** (deferred to start of M1 as scoped) |
