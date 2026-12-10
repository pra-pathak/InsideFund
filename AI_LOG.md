# AI Log

## Phase 0 & Phase 1 — Setup, PRD Update, and NAV Ingestion
- **What was asked:**
  - Read `PRD.md`, `AGENTS.md`, and `PROMPTS.md` in project root, update `PRD.md` with 8 clarified decisions (blended benchmark XIRR, 365/365.25 day counts, CAGR-based risk metric disclosures, inner-join alignment before daily returns, domestic + foreign equity in overlap/effective stocks, 36-instalment SIP anchoring & separate valuation/holdings dates, benchmark IDs & TRI verification, scheme-level holdings vs Direct-Growth NAV), and show the diff.
  - Execute Phase 1 only: scaffold project structure, `requirements.txt`, `.gitignore`, `config/funds.yaml`, resolve AMFI codes via `mfapi.in`, build `src/nav.py` with caching/retries/history-gap report, and add/run `pytest` tests.
- **What was built:**
  - Updated `PRD.md` with all 8 decisions and verified the diff.
  - Created `requirements.txt`, `.gitignore`, `config/funds.yaml`, `src/__init__.py`, `src/nav.py`, `tests/__init__.py`, `tests/test_nav.py`, and directory placeholders under `data/raw/` and `data/clean/nav/`.
  - Implemented `src/nav.py` (pure Python, no Streamlit imports) with `mfapi.in` scheme search, Direct-Growth selection, exponential-backoff HTTP retries, CSV disk caching in `data/clean/nav/`, and a per-fund history/gap report (`analyze_nav_gaps`, `build_nav_report`).
  - Cached live NAVs for all 10 funds from `api.mfapi.in` and ran 8 unit tests in `tests/test_nav.py` (all passed).
  - Updated `parse_nav_dataframe` to log exact dropped-row counts, dates, and reasons (`invalid_date`, `invalid_nav`, `non_positive_nav`, `duplicate_date`) with a dedicated `caplog` unit test (9 tests passing).
- **What went wrong & how it was caught:**
  1. `PRD.md`, `AGENTS.md`, and `PROMPTS.md` were still inside `files/` rather than the project root; caught by `read_file` returning `file does not exist` and `Get-ChildItem` listing `files/`, then resolved by moving all three files to the project root.
  2. Searching `api.mfapi.in/mf/search?q=Nippon+India+Growth` returned 15 results without the Direct Plan - Growth option (API result cap); caught by inspecting the live search output (`dg=0`), then resolved by querying `"Nippon India Growth Mid Cap"` which returned `118668`.
  3. Comparing `sbi_elss` vs `icici_lc` dates revealed 10 extra weekend month-end NAVs in `sbi_elss` (e.g., `2024-06-30`, `2026-10-31`) with slight weekend expense-accrual differences vs Friday NAVs; zero duplicate dates, zero non-positive NAVs, and zero `|1D| > 15%` moves across all 10 funds. Updated `PRD.md` to keep weekend rows in the NAV cache while computing all return and risk metrics (including CAGR, max drawdown, and rolling returns) strictly on dates common to the fund and its benchmark TRI.

