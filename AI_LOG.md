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

## Phase 3 — Calculation Engine & Verification Trace
- **What was asked:**
  - Build pure calculation modules `src/cashflows.py`, `src/exposure.py`, `src/overlap.py`, and `src/performance.py` implementing the exact formulas in PRD section 5 (no Streamlit imports).
  - Implement all PRD section 9 acceptance tests plus edge cases (short history, missing dates, zero variance, sells) in `pytest`.
  - Print a hand-checkable trace for two stocks' look-through exposure, one overlap pair, and one fund's XIRR with an Excel-ready cash flow CSV, then stop.
- **What was built:**
  - `src/cashflows.py`: 36-instalment SIP builder anchored to the latest common monthly NAV instalment (`2024-01`..`2026-12`), valuation at latest common NAV date (`2026-12-09`), transaction CSV parser with unit-balance checks on sells, 365-day XIRR solver (`scipy.optimize.brentq` with bracket scan), and blended category-matched benchmark XIRR.
  - `src/exposure.py`: look-through exposure ($e_s = \sum w_f h_{fs}$), rupee values, contributing funds, sector/market-cap/asset-type breakdowns, top-10 concentration, and effective number of stocks ($1/\sum p_s^2$ over `domestic_equity` + `foreign_equity`).
  - `src/overlap.py`: pairwise equity overlap ($\sum \min(h_{As}, h_{Bs})$), 10×10 symmetric overlap matrix, common-stock drilldown, and similarity ranking.
  - `src/performance.py`: common-date inner-join alignment (excluding weekend-only NAV rows before metric calculations), 1/3/5Y CAGR (365.25 day count), rolling 1Y returns, volatility, Sharpe, Sortino, beta, alpha, tracking error, and max drawdown with `"Not enough data"` (`None`) handling for insufficient history.
  - `tests/test_calc.py`: 7 tests covering all PRD section 9 acceptance tests, edge cases, and live 10-fund integration; total suite at 24 passing tests.
  - Generated hand-checkable trace on live data (HDFC Bank & ICICI Bank look-through exposures, top overlap pair, and `icici_lc` 36-month SIP XIRR with Excel-ready cash flow CSV).
- **What went wrong & how it was caught:**
  - `test_edge_case_short_history_zero_variance_and_weekend_alignment` initially asserted `sortino_fund is None` for a constant-NAV (zero-variance) fund at `rf = 0.06`; `pytest` failed with `-15.87450786638754 is None` because under the PRD formula $\min(0 - r_f/252, 0) = -r_f/252 \neq 0$, yielding $(0 - r_f)/(r_f/\sqrt{252}) = -\sqrt{252}$. Updated the test to verify $-\sqrt{252}$ when $r_f > 0$ and `None` when downside deviation is zero ($r_f = 0$ or all returns $\ge r_f/252$).
  - Replaced `pd.Timedelta(days=...)` with `datetime.timedelta(days=...)` in `src/performance.py` to eliminate NumPy 2.5 timedelta `DeprecationWarning`s.

## Phase 4 — Streamlit App & Browser Verification
- **What was asked:**
  - Build `app.py` with 5 pages (`Portfolio`, `Exposure`, `Overlap`, `Risk and Returns`, `Data and Method`) covering features F1–F5, F7, F8, key numbers first then charts then tables, Indian rupee formatting (lakh/crore), holdings as-of date on every page, cached data loading, friendly empty/bad upload handling, browser verification across every page, and screenshots.
- **What was built:**
  - `ui_helpers.py`: Indian comma/lakh/crore formatting (`format_inr`, `format_inr_exact`, `format_pct`), cached dataset loader (`load_workspace_data`), friendly CSV upload validation (`parse_uploaded_transactions_bytes`), deterministic 5-point findings generator (`generate_rule_based_findings`), and CSV export helper (`prepare_exposure_export_csv`).
  - `app.py`: 5-page Streamlit application using `@st.cache_data`, sidebar F1 inputs (editable 36M SIPs or CSV upload with sample template), editable 91-day T-bill yield (leaving `null` in `config/funds.yaml` until entered by the user), top banner showing Holdings As-Of Date (`2026-11-30`) and NAV Valuation Date (`2026-12-09`) separately on every page, interactive Plotly charts (`on_select` overlap heatmap + dropdowns, rolling 1Y chart, CAGR & exposure bars), CSV export, and full validation disclosures.
  - `tests/test_app_helpers.py`: 3 tests covering Indian formatting, empty/malformed/invalid CSV uploads, and CSV export + rule-based findings (27 total passing tests).
  - Verified all 5 pages live in Chrome at `http://localhost:8501` with zero console errors or Streamlit tracebacks, and captured screenshots for all 5 pages.
- **What went wrong & how it was caught:**
  - Checked `streamlit 1.62.0` function signatures via `inspect.signature` before writing `app.py` and noticed `width="stretch"` is the default (replacing deprecated `use_container_width=True`); avoided deprecation warnings cleanly.
  - No functional errors or tracebacks occurred during Phase 4 browser testing across all 5 pages (only `chrome_devtools/evaluate_script` was blocked by user policy during automated scrolling, so scrolling on the final page used element hover instead).

## Phase 4 (UI Polish) & Phase 5 — Streamlit Polish and Fact-Grounded AI Insights
- **What was asked:**
  - Polish the Streamlit UI (`.streamlit/config.toml`, cleaner KPI cards, navigation, and Plotly charts), then implement Phase 5 (`src/insights.py` with compact facts JSON, 5 findings via `google-genai`, numeric verification against facts JSON, template fallback on missing key / API error / invented number, and tests).
- **What was built:**
  - `.streamlit/config.toml` and CSS styling in `app.py` (light fintech theme, uniform-height metric cards, top pill navigation via `st.segmented_control` replacing sidebar radio, pill date/mode/disclaimer badges, numbered finding cards, clean horizontal Plotly bar charts with short labels and non-overlapping titles/legends).
  - `src/insights.py`: Pure Python module (`build_facts_json`, `extract_allowed_numbers`, `verify_insights_response`, `generate_ai_insights`) using `google-genai` (`gemini-2.5-flash`), verifying every number in the LLM response against the facts JSON (plus no buy/sell advice check) with automatic rule-based template fallback.
  - Integrated F6 AI Insights into `app.py` (with source status caption and expandable computed facts JSON).
  - `tests/test_insights.py`: 4 unit tests covering missing API key, API failure, invented number (`99.99%`), buy/sell advice rejection, and verified grounded Gemini JSON response (31 total passing tests).
- **What went wrong & how it was caught:**
  1. Initial UI polish browser check caught 3 visual issues: top horizontal Plotly legends overlapped chart titles, uneven KPI card heights/label truncation, and raw `asset_type` enum keys + `-0.0%` on Exposure; fixed via `margin.t=76`/`title.y=0.97`, uniform card CSS `min-height: 112px`, `ASSET_TYPE_LABELS`, `dtick=1`, and compact `YYYY-MM → YYYY-MM` risk window display.
  2. `test_insights_rejects_buy_sell_advice_and_accepts_grounded_response` initially failed (`ungrounded number '-12'`) because `_strip_known_dates` stripped standalone `"2026"` from `"2026-12-09"` before stripping full date `"2026-12-09"`, leaving `"-12"`; also scheme/index names like `"HDFC Nifty 50"` contained numbers. Fixed by stripping full date strings longest-first before standalone years (with `\b` word boundaries) and stripping exact scheme/benchmark/stock names from `facts` before numeric extraction.
  3. Branded and redesigned the UI as **ArthaLens** (`Plus Jakarta Sans` typography, navy-indigo hero banner with glass pills, uniform-height KPI grid with top accent bars, pill-tagged findings card, `st.container(border=True)` panels, Market Cap donut chart, and rounded-corner Plotly bars). Browser verification caught minor right-edge clipping on the `20.7%` sector bar label; fixed via `xaxis_range` padding and a vertical Market Cap legend.
  4. Renamed the app to **InsideFund** per user selection and moved `Portfolio Controls` into a collapsed-by-default vertical left open/close sidebar drawer (`st.sidebar` with a styled `Portfolio Controls` toggle pill when collapsed) so the main dashboard stays full-width while controls slide open vertically on demand.

## Phase 6 — Sceptical Analyst Review
- **What was asked:**
  - Act as a sceptical fund analyst trying to break the app across formulas, date alignment, ISIN joins, rounding, labels/disclosures, and Cloud readiness; report issues by severity with evidence and fix safe non-formula defects.
- **What was checked & found:**
  1. **[High] Cloud deployment blocker & version mismatch:** `.gitignore` excluded all files under `data/clean/` (`1.44 MB` across 20 files), which would cause `FileNotFoundError` on Streamlit Community Cloud; and `requirements.txt` pinned `streamlit>=1.35.0` despite `app.py` requiring `st.segmented_control` / `width="stretch"` (`>=1.50.0`).
  2. **[Medium] Decimal carry rounding defect:** `ui_helpers.format_inr_exact(99.996, decimals=2)` split `whole = int(val)` before rounding fractional digits, returning `₹99.00` instead of `₹100.00`.
  3. **[Medium] Benchmark name stripping gap in AI verifier:** `src/insights.py` `_strip_known_dates_and_names` expected `"benchmark_name"` in `performance_vs_benchmarks.funds`, but `build_facts_json` omitted it, causing benchmark numbers (e.g., `150`, `250`, `500`) in AI prose to trigger false rejections.
  4. **[Low] Minor label/hard-coding polish:** `generate_rule_based_findings` omitted `Foreign/Unclassified` and residual non-equity in finding #4 (`97.1%` sum instead of `100.0%`), Overlap heatmap lacked an explicit caption stating diagonals equal each fund's total equity weight, and `app.py` hard-coded `"2026-06-30"` for the AMFI list date instead of reading `config/ingestion.yaml`.
  - Verified all PRD §5 formulas on live data (`Portfolio XIRR 8.1467%` vs `Blended Bench XIRR 7.0673%`; `78.3` effective stocks across `488` equity stocks; `66.82%` top overlap; `HDFC Nifty 50` tracking error `0.03%`, `beta 1.00`), confirmed `27` domestic equity `Unclassified` rows (`0.67%` portfolio weight) and `ppfas_fc`'s single missing alignment date (`2023-12-20`, `735` vs `736` obs), and kept all PRD formulas untouched.
- **What was built / fixed:**
  - Unignored `data/clean/` in `.gitignore` while keeping `data/raw/` and `.streamlit/secrets.toml` ignored; updated `requirements.txt` to `streamlit>=1.50.0`.
  - Fixed integer sub-unit rounding in `ui_helpers.format_inr_exact`, updated template finding #4 to reconcile all market-cap and non-equity buckets cleanly, and loaded `amfi.as_of_date` from `config/ingestion.yaml`.
  - Added optional `fund_benchmarks` parameter to `build_facts_json` (`src/insights.py`) and passed it from `app.py`.
  - Added an Overlap heatmap diagonal explanation caption in `app.py` and regression assertions in `tests/test_app_helpers.py` and `tests/test_insights.py`.
- **What went wrong & how it was caught:**
  - `test_prepare_exposure_export_csv_and_findings` failed immediately after updating finding #4 because the synthetic test fixture omitted a `"Non-Equity"` row from `market_cap_exposure`; fixed `ui_helpers.py` to derive `non_eq_w` directly from `asset_type_exposure` (`~asset_type.isin({'domestic_equity', 'foreign_equity'})`) so both real and minimal synthetic inputs behave consistently.

## Phase 7 — Ship Deliverables, Secret Scan, and One-Page Memo
- **What was asked:**
  - Write `README.md`, complete `AI_LOG.md`, prepare for Streamlit Community Cloud (including a full secret scan and deployment steps), and draft the one-page memo (`MEMO.md`) per `PRD.md` section 10 using only real observed outputs.
- **What was built:**
  - `README.md`: Architecture, 10-fund universe table, local setup & run steps, offline data refresh workflow, PRD §5 formulas summary, limitations/disclosures, and Streamlit Community Cloud deployment guide.
  - `MEMO.md`: One-page executive memo grounded in live `2026-11-30` holdings and `2026-12-09` NAV outputs.
  - Ran a repository-wide secret scan (confirming zero `.streamlit/secrets.toml`, zero `.env`, and zero API keys committed) and full `pytest -v` verification.
- **What went wrong & how it was caught:**
  - No defects occurred in Phase 7 documentation generation or secret scanning; every metric quoted in `MEMO.md` was verified against fresh Python calculation runs prior to writing.

## Feature Extension — What-If Exclusion, Stress Test, and Stock Search
- **What was asked:**
  - Add three pure-Python features without changing existing formulas: (1) What-if fund exclusion recomputing weights, overlap, top-10 concentration, effective stocks, and sector mix before vs after (with forecast/advice disclaimer); (2) Stock or sector stress test showing estimated rupee impact assuming nothing else moves; and (3) Stock search showing rupee exposure, % of portfolio, and holding funds. Keep logic in pure functions with hand-checkable tests, run all tests, and stop.
- **What was built:**
  - `src/scenarios.py` (no Streamlit imports): `compute_what_if_exclusion`, `compute_stress_test`, and `search_stock_exposure`, reusing `compute_exposure_breakdown`, `compute_overlap_matrix`, and `rank_similar_pairs` without altering any PRD formula.
  - `tests/test_scenarios.py`: 3 hand-checkable unit tests covering fund exclusion re-normalization (`50/50 -> 100/0` and `40/40/20 -> 66.7/33.3`), stock and sector rupee shock impact + validation bounds, and multi-fund stock lookup (`Alpha Tech` and multi-match `Bank`).
  - `app.py`: Added `"What-If & Stress"` page (`1. What-If: Exclude Funds`, `2. Stress Test (Stock / Sector)`, `3. Stock Search`) and embedded the shared stock lookup panel directly on the `Exposure` page.
- **What went wrong & how it was caught:**
  - No failures occurred during implementation or test execution; all 34 tests compiled and passed on the first full run.

## Feature Extension — Interactive Fact-Grounded Portfolio Q&A Chat Panel
- **What was asked:**
  - Add an interactive Q&A chat panel where users can ask questions about their portfolio while staying strictly grounded in computed data with zero invented numbers.
- **What was built:**
  - `src/chat.py` (no Streamlit imports): Deterministic `resolve_question_context` (matching funds, stocks/ISINs, equity sectors, pairwise overlaps, what-if fund exclusions, and stress shocks directly against computed portfolio outputs), rule-based answer builder (`_build_deterministic_answer`), strict numeric & buy/sell-advice verifier (`verify_chat_response`), and `answer_portfolio_question` integrating `google-genai` (`gemini-2.5-flash`) with deterministic fallback.
  - `tests/test_chat.py`: 3 unit tests covering offline deterministic answers (stock exposure, sector stress test, fund exclusion, pairwise overlap), invented-number (`99.99%`) + buy/sell-advice rejection with fallback, and verified Gemini responses.
  - `app.py`: Added the `Portfolio Q&A` page with sample-question buttons, chat history, verified source badge, expandable computed context JSON, and `st.chat_input`.
- **What went wrong & how it was caught:**
  - Initial `tests/test_chat.py` run surfaced two bugs in `src/chat.py`: (1) substring matching on short `fund_id` `"A"` falsely matched `"what"` in `"What if I exclude Fund Beta?"` (fixed with `\b...\b` word boundaries); and (2) `verify_chat_response` allowed `99.99` when `100.0` existed because tolerance was `0.011` (`|99.99 - 100.0| = 0.01 <= 0.011`) (tightened tolerance to `1e-4` since `extract_allowed_numbers` pre-populates 0/1/2 decimal roundings). Also verified `TypeError: build_facts_json() got an unexpected keyword argument 'fund_benchmarks'` in the user's screenshot was caused by a long-running Streamlit process holding pre-Phase-6 `src.insights` in `sys.modules` while hot-reloading `app.py`.

## Performance Optimization & Live Gemini Key Configuration
- **What was asked:**
  - Investigate slow Streamlit reloads/page switches, explain how to configure `GEMINI_API_KEY`, and add the user-provided key locally.
- **What was built / fixed:**
  - Profiled page execution (`10.300s` total uncached) and identified `evaluate_portfolio_cashflows` (`6.897s` from 720 repeated DataFrame sorts inside `simulate_fund_cashflows`), uncached `compute_exposure_breakdown` (`1.690s`), and uncached `build_sip_transactions` (`0.415s`) running on every page switch.
  - Optimized `simulate_fund_cashflows` in `src/cashflows.py` with once-per-fund `DatetimeIndex.searchsorted` lookups (`6.897s` -> `0.378s` with identical outputs), added `@st.cache_data` wrappers in `app.py` (`get_cached_sip_portfolio`, `get_cached_csv_portfolio`, `get_cached_exposure_breakdown`), underscored unhashed DataFrames/dicts on cache keys, and deferred `overlap_matrix`/`perf_by_fund` to pages that use them.
  - Saved `GEMINI_API_KEY` locally into gitignored `.streamlit/secrets.toml` (never committed).
- **What went wrong & how it was caught:**
  - Testing the live API key against `gemini-2.5-flash` returned `404 NOT_FOUND` stating new users must use `gemini-3.5-flash-lite`; updated `config/funds.yaml`, `app.py`, `src/insights.py`, `src/chat.py`, `README.md`, and `MEMO.md` to `gemini-3.5-flash-lite` and verified live grounded Q&A (`source: gemini | reason: verified`) plus transient `503` template fallback on insights.
  - Added transient retry and fallback model rotation (`call_gemini_with_model_fallback`: `gemini-3.5-flash-lite` -> `gemini-3.5-flash` -> `gemini-3.7-flash`) shared by Insights and Q&A, prevented poisoning `_ai_insights_cache` on temporary `503` errors, added an automatic stale-module `importlib.reload` guard in `app.py`, and implemented `compute_portfolio_value_on_date` (`src/scenarios.py`, `src/chat.py`) so historical date valuation questions (e.g. `2025-11-12`) compute from exact ledgers and pass date-token verification (catching and fixing standalone-year stripping order via `test_chat_answers_historical_date_valuation`, 39 total tests passing).









