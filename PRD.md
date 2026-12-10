# PRD: Mutual Fund Look-Through Analyzer

## 1. Context
Submission for an "AI-first trainee" hiring task (Giga Capital). Deliverables: a live tool or code link plus a one-page memo. How AI is used is part of the evaluation. Timeline: 2–3 days.

**Promise:** enter what you invested in 10 funds, and see what you really own, how it performed and where you are doubling up.

**Users:** an Indian retail investor; a finance reviewer who will test the numbers.

**Success:** all numbers traceable and correct; app loads from a public link; works without an LLM key; a first-time user gets the top findings within one minute.

**Out of scope:** login, database, PDF statement parsing, trading, buy/sell advice, historical holdings changes.

## 2. Fund universe (Direct plan, Growth option for NAV)
| fund_id | Scheme | Category | Benchmark (TRI) | benchmark_id |
|---|---|---|---|---|
| icici_lc | ICICI Prudential Large Cap Fund | Large cap | Nifty 100 | nifty_100 |
| nippon_lc | Nippon India Large Cap Fund | Large cap | Nifty 100 | nifty_100 |
| ppfas_fc | Parag Parikh Flexi Cap Fund | Flexi cap | Nifty 500 | nifty_500 |
| hdfc_fc | HDFC Flexi Cap Fund | Flexi cap | Nifty 500 | nifty_500 |
| hdfc_mc | HDFC Mid Cap Fund | Mid cap | Nifty Midcap 150 | nifty_midcap_150 |
| nippon_mc | Nippon India Growth Mid Cap Fund | Mid cap | Nifty Midcap 150 | nifty_midcap_150 |
| nippon_sc | Nippon India Small Cap Fund | Small cap | Nifty Smallcap 250 | nifty_smallcap_250 |
| sbi_sc | SBI Small Cap Fund | Small cap | Nifty Smallcap 250 | nifty_smallcap_250 |
| sbi_elss | SBI ELSS Tax Saver Fund | ELSS | Nifty 500 | nifty_500 |
| hdfc_n50 | HDFC Nifty 50 Index Fund | Index | Nifty 50 | nifty_50 |

Scheme names and AMFI codes must be verified against the live API. Direct plan, Growth option applies to NAV only; AMC holdings disclosures are per scheme (not per Direct/Regular plan). Benchmarks are a common yardstick per category and may differ from a scheme's official benchmark; disclose this in the app.

## 3. Data
| Data | Source | Location | Who provides |
|---|---|---|---|
| NAV history | https://api.mfapi.in/mf/{code} | data/clean/nav/ (cached) | Code |
| Holdings, same month-end | AMC monthly portfolio disclosures (scheme-level) | data/raw/holdings/{fund_id}.xlsx | User downloads |
| Market cap classes | AMFI stock categorisation list (latest) | data/raw/amfi_marketcap.xlsx | User downloads |
| Benchmark TRI | niftyindices.com (`nifty_50`, `nifty_100`, `nifty_500`, `nifty_midcap_150`, `nifty_smallcap_250`) | data/raw/tri/{benchmark_id}.csv | User downloads |
| Risk-free rate | 91-day T-bill yield | config, editable | User sets |

**Clean holdings schema:** fund_id, as_of_date, isin, instrument_name, industry, asset_type, weight (decimal).

**asset_type:** domestic_equity, foreign_equity, debt, cash, reit_invit, derivative, other.

**Market cap:** join on ISIN; rank 1–100 large, 101–250 mid, 251+ small. Unmatched is "Unclassified"; foreign is "Foreign". Never guess.

## 4. Features
**F1 Inputs.** Default: ₹10,000 monthly SIP per fund for 36 instalments ending in the latest month where every fund has a NAV for that instalment, on the first available NAV date of each month. Value at the latest common NAV date. User can edit amounts or upload CSV (fund_id, date, amount, type = buy/sell).

**F2 Portfolio overview.** Invested, current value, XIRR, blended benchmark XIRR (each fund's cash flows go into its own assigned benchmark on the same dates; no toggle), top 5 findings. Show valuation date and holdings as-of date separately.

**F3 Exposure.** Stock-wise table (₹ and %, contributing funds), sector, market cap, asset type, top-10 concentration, effective number of stocks.

**F4 Overlap.** 10×10 heatmap; click or select a pair to list common stocks; rank most similar pairs.

**F5 Performance and risk.** 1/3/5-year CAGR, rolling 1-year returns, volatility, Sharpe, Sortino, beta, alpha, tracking error, max drawdown, all against benchmark.

**F6 AI insights.** Plain-English findings from computed results only.

**F7 Data and method.** Sources, as-of dates (valuation date and holdings date shown separately), formulas, state that Alpha, Sharpe and Sortino are CAGR-based so they may differ from other websites, limitations, validation report, "not investment advice".

**F8 Export.** Exposure table as CSV.

## 5. Formulas
- Fund weight: w_f = current value of fund / total current value
- Stock exposure: e_s = Σ_f w_f × h_fs
- Overlap(A,B): Σ_s min(h_As, h_Bs) over equity ISINs (`domestic_equity` and `foreign_equity`; exclude all other asset types)
- Effective stocks: 1 / Σ p_s², where p_s = e_s normalised over equity only (`domestic_equity` and `foreign_equity`; exclude all other asset types)
- CAGR: (NAV_end / NAV_start)^(365.25 / days) − 1 (keep 365.25 day count)
- XIRR: rate where Σ CF_i / (1+r)^(days_i/365) = 0; buys negative, sells and final value positive (keep 365 day count). Portfolio benchmark XIRR is blended: each fund's cash flows go into its own benchmark on the same dates.
- Volatility: std(daily returns) × √252
- Sharpe: (CAGR − rf) / volatility
- Sortino: (CAGR − rf) / [√(mean(min(r − rf/252, 0)²)) × √252]
- Beta: cov(fund, bench) / var(bench)
- Alpha: CAGR_f − [rf + beta × (CAGR_b − rf)]
- Tracking error: std(fund − bench daily returns) × √252
- Max drawdown: min(NAV / running max − 1)

Risk window: 3 years by default, on dates common to fund and benchmark. Alignment: keep weekend rows in the NAV cache, and inner-join NAV and benchmark TRI on common dates first before computing all return and risk metrics (including CAGR, max drawdown, rolling returns, and simple daily returns). Insufficient history shows "Not enough data". Any portfolio-level return series using current weights must be labelled hypothetical.

## 6. Architecture
Offline ingestion → validation → clean CSV/Parquet → pure calculation engine → Streamlit UI → AI insight layer.

Stack: Python 3.11+, pandas, numpy, scipy, openpyxl, plotly, streamlit, requests, pytest, google-genai.

```
app.py
config/funds.yaml
src/{ingest,validate,nav,cashflows,exposure,overlap,performance,insights}.py
tests/
data/raw/  data/clean/
README.md  AI_LOG.md  requirements.txt
```

## 7. Validation
- ISIN matches ^[A-Z]{2}[A-Z0-9]{9}[0-9]$ (cash rows may be blank)
- Fund weights total 99–101%
- No duplicate ISIN within a fund after aggregation
- All funds share one month-end
- Each benchmark CSV must be verified as Total Returns (TRI), not a price index; stop if unclear
- Handle percent vs decimal, merged headers, subtotal rows and footnotes
- A failed fund stops ingestion with a clear message

## 8. AI layer
- LLM never calculates. Code sends a JSON of computed facts.
- Every number in the response is checked against that JSON; on failure, use rule-based template text.
- Same template fallback when the key is missing or the call fails.
- Key: GEMINI_API_KEY in Streamlit secrets. Model name in config.
- No buy or sell recommendations.
- Optional at ingestion: LLM suggests column mappings, saved to config for human review.

## 9. Acceptance tests
- Fund A = X 60%, Y 40%; Fund B = X 30%, Z 70%; equal value. Exposure X 45%, Y 20%, Z 35%. Overlap 30%. Effective stocks ≈ 2.74.
- −1,000 on 2025-01-01 and +1,100 on 2026-01-01 gives XIRR 10.00%.
- Overlap is symmetric; a fund against itself equals its equity weight.
- Exposure across all asset types totals about 100%.
- App runs with no API key.

## 10. One-page memo outline
Problem; 3 key findings with numbers; what was built; how AI was used and where it was wrong; limitations; next steps.
