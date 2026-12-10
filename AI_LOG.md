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

## Phase 2 — Raw File Inspection, Holdings Ingestion, and Validation
- **What was asked:**
  - Step 1: Inspect all 16 raw files in `data/raw/` (10 AMC holdings `.xlsx`, `amfi_marketcap.xlsx`, 5 Nifty TRI `.csv` files), check common month-end dates, verify TRI vs price index, and flag any gaps/overlaps.
  - Step 2: Build `src/ingest.py` and `src/validate.py` with per-AMC layouts in config (`config/ingestion.yaml`), scheme matching by name (not sheet index), percent-vs-decimal detection from totals/cell format, logged excluded rows without forcing weights to 100%, `asset_type` classification, ISIN-only AMFI market-cap join, and `pytest` tests covering real-file cases.
  - Step 3: Report per-fund as-of date, row count, total weight, asset-type breakdown, excluded rows, unclassified ISINs/weights, and top 10 holdings.
- **What was built:**
  - Downloaded all official raw disclosures via Chrome (Nippon consolidated `.xls` verified as OOXML `.xlsx`, HDFC individual `.xlsx`, SBI consolidated `.xlsx`, ICICI `.zip`, PPFAS `.xlsx`, AMFI 30-Jun-2026 `.xlsx`, and 35 annual TRI CSV chunks from `niftyindices.com` combined into the 5 `data/raw/tri/{benchmark_id}.csv` files spanning `2020-01-01` to `2026-12-10`).
  - Created `config/ingestion.yaml`, `src/ingest.py`, `src/validate.py`, and `tests/test_ingest_validate.py`.
  - Generated clean `data/clean/holdings.csv`, `data/clean/holdings.parquet`, `data/clean/excluded_rows.csv`, and `data/clean/tri/*.csv` (all 10 funds sharing `2026-11-30`, 1,020 total holding rows, 796 excluded rows logged with reasons, 5 verified TRI files).
- **What went wrong & how it was caught:**
  1. `chrome_devtools` initially timed out until Chrome remote debugging was approved by the user; resolved once debugging was allowed.
  2. `openpyxl.load_workbook` rejected Nippon's `NIMF-MONTHLY-PORTFOLIO-30-Nov-26.xls` strictly on its `.xls` extension even though its magic bytes (`PK\x03\x04`) were OOXML `.xlsx`; caught when running the inspection script, and copied cleanly as `data/raw/holdings/nippon_*.xlsx`.
  3. `niftyindices.com` enforces a 1-year max range per query (`Please select date range not more than 1 Year.`), requiring 7 annual CSV downloads per index (35 files total) assembled without duplicates into `data/raw/tri/`.
  4. SBI's `Index` sheet names SBI Small Cap Fund as `"SBI Smallcap Fund"` (one word); caught during `Index` inspection and added as an alias in `config/ingestion.yaml`.
  5. ICICI Prudential places inline subtotal values on blank-ISIN section header rows (`Equity & Equity Related Instruments`, `Money Market Instruments`, `Treasury Bills`, `Others`); caught immediately by `validate_isin_rules` raising `ValidationError`, and fixed by classifying known section-header labels as `section_header_with_subtotal`.
  6. HDFC places section headers (`EQUITY & EQUITY RELATED`, `Equity`, etc.) inside the `ISIN` column (`col[1]`) while leaving the `Name Of the Instrument` column blank; caught when reviewing the Step 3 validation report (`asset_types` showing `other` and 7 `unparseable_weight` exclusions), and fixed by checking `not ISIN_PATTERN.match(isin_raw)` before section-header detection.


