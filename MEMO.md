# InsideFund — One-Page Analytical Memo

**Valuation Date:** `2026-12-09` (Latest Common NAV Date) | **Holdings As-Of Date:** `2026-11-30` | **AMFI List:** `2026-06-30`  
*Educational portfolio analytics only; not investment advice.*

---

## 1. Problem
Indian retail investors often hold 8–12 equity mutual funds across Large, Flexi, Mid, Small Cap, and ELSS categories believing they are well-diversified. Because AMC monthly portfolios are scattered across inconsistent Excel workbooks (`1,816` raw rows across 10 funds before cleaning) and scheme performance is typically viewed in isolation against inconsistent price-only charts, hidden mega-cap concentration, scheme overlap, and risk-adjusted dispersion against Total Returns benchmarks go unseen.

## 2. Three Key Findings (Default 36-Month ₹10,000/Month Equal SIP Portfolio)
Across `2024-01-01` to `2026-12-01` (`360` instalments totaling **₹36.00 L** net invested), the 10-fund portfolio reached **₹40.51 L** (`₹40,51,461.18`), generating **8.15% XIRR** vs **7.07%** on a cash-flow-matched **blended category TRI benchmark** (`+1.08 pp` spread):

1. **Holding 488 stocks masks heavy mega-cap & banking concentration (`78.3` effective stocks):** Look-through collapses 488 equity holdings into an effective count of `78.3` ($1/\sum p_s^2$), with the **Top 10 stocks consuming 25.84%** of total portfolio value (`27.18%` of equity). **Banks alone represent 20.73%** of portfolio value (`21.80%` of equity, `₹8.40 L`), led by HDFC Bank (`5.65%`, held across 8 funds), ICICI Bank (`5.27%`, 7 funds), and Kotak Mahindra Bank (`2.55%`, 7 funds). Overall portfolio exposure is `95.08%` equity (`52.47%` Large Cap, `20.76%` Mid Cap, `20.25%` Small Cap, `0.94%` Foreign, `0.67%` Unclassified) and `4.92%` non-equity (`3.47%` cash/TREPS).
2. **Large-Cap and Flexi-Cap funds heavily duplicate the Nifty 50 Index Fund:** Across 45 unique fund pairs, pairwise equity overlap averages **20.26%**, peaking at **66.82%** (`39` common stocks) between `ICICI Prudential Large Cap` and `HDFC Nifty 50 Index`, **61.81%** (`26` common stocks) between `Nippon India Large Cap` and `HDFC Nifty 50 Index`, and **56.36%** (`34` common stocks) between the two active large-cap funds. Even `HDFC Flexi Cap` overlaps **49.74%** with `HDFC Nifty 50 Index`, whereas `SBI Small Cap` vs `HDFC Nifty 50 Index` has **0.00%** overlap.
3. **Alpha and risk dispersion vary sharply across managers (3Y common window `2023-12-08` to `2026-12-09`):** `HDFC Flexi Cap` led both 36M SIP XIRR (**12.62%** vs `6.84%` Nifty 500 TRI) and 3Y CAGR (**15.90%** vs `10.14%`), achieving lower volatility (`12.30%`) and shallower max drawdown (`-13.32%` vs `-18.59%`). Conversely, `SBI Small Cap` trailed its Nifty Smallcap 250 TRI benchmark (`10.20%` vs `11.30%` 3Y CAGR; `38.3%` rolling 1Y beat rate), `SBI ELSS` posted the lowest SIP XIRR (`4.93%` vs `6.84%`), and `HDFC Nifty 50 Index` tracked Nifty 50 TRI tightly (`8.30%` vs `8.60%` 3Y CAGR, `0.03%` tracking error, `1.00` beta).

## 3. What Was Built
- **Validated Ingestion Pipeline (`src/nav.py`, `src/ingest.py`, `src/validate.py`):** Automated `api.mfapi.in` Direct-Growth NAV retrieval with gap/drop logging; config-driven ingestion of 10 AMC disclosures (`1,020` clean holdings rows, `796` excluded headers/subtotals/footnotes explicitly logged in `excluded_rows.csv`), ISIN-only AMFI rank join, and verified Nifty TRI validation (`2020-01-01` to `2026-12-10`, `1,725` trading dates).
- **Pure-Python Calculation Engine (`src/cashflows.py`, `src/exposure.py`, `src/overlap.py`, `src/performance.py`):** Zero-Streamlit math engine implementing exact PRD §5 formulas with inner-joined common trading dates and `pytest` coverage across synthetic acceptance/edge cases and live data.
- **InsideFund Dashboard & Fact-Grounded AI (`app.py`, `ui_helpers.py`, `src/insights.py`):** 5-page Streamlit dashboard with collapsible `Portfolio Controls` (editable SIPs, transaction CSV upload, user-defined T-bill yield), Indian `₹` formatting, CSV export, and `gemini-3.5-flash-lite` insights strictly checked against the computed JSON with deterministic fallback.

## 4. How AI Was Used and Where It Was Wrong
AI assisted with scaffolding pure modules, parser rules, Plotly styling, and generating plain-English summary prose (`google-genai`) solely from pre-computed JSON facts — never calculating metrics. Key AI/automation errors caught and fixed during development:
- **NAV Scheme Lookup Cap:** Initial `mfapi.in` query for `"Nippon India Growth"` hit an API 15-result cap omitting the Direct-Growth plan until verified against scheme titles and re-queried (`118668`).
- **AMC Workbook Quirks:** Initial ingestion assumptions failed on HDFC headers placed inside the `ISIN` column, ICICI blank-ISIN subtotal rows, SBI naming `"SBI Smallcap Fund"` (one word), and Nippon OOXML files carrying `.xls` extensions.
- **Formula & Rounding Bugs:** Early Sortino test assertions misread the CAGR-based PRD formula on zero-variance NAVs at $r_f > 0$; `insights.py` initially stripped `"2026"` before full date `"2026-12-09"` (flagging `"-12"` as invented) and omitted `benchmark_name` from `facts`; `format_inr_exact(99.996, decimals=2)` rendered `₹99.00` instead of carrying to `₹100.00` until caught in Phase 6 review.

## 5. Limitations
- Monthly holdings (`2026-11-30`) lag daily NAV valuation (`2026-12-09`) by design; intra-month trades are unobservable.
- Category Nifty TRI benchmarks may differ from individual schemes' official Tier-1 benchmarks; Alpha/Sharpe/Sortino use CAGR-based numerators (`rf` defaults to `null` until entered by the user).
- `27` domestic equity rows (`0.67%` of portfolio, including `4.68%` of `nippon_sc`) lack matches in the `2026-06-30` AMFI list (pre-IPO/unlisted names like NSE, Jio Platforms, Mahanadi Coalfields) and remain `Unclassified` without guessing.
- `ppfas_fc` lacks 1 common trading date (`2023-12-20`) in its 3Y aligned window (`735` vs `736` observations).

## 6. Next Steps
1. Deploy the committed repo (`data/clean/` tracked, `data/raw/` and secrets excluded) to Streamlit Community Cloud with `GEMINI_API_KEY` set in Cloud Secrets.
2. Add an optional pre-market scheduled refresh script (`src/nav.py` + monthly `ingest.py`) when December 2026 AMC disclosures and the next semi-annual AMFI list publish.
3. Expand portfolio analytics to support multi-scheme tax-lot capital-gains estimation (STCG/LTCG) for CSV upload mode in a future release.

