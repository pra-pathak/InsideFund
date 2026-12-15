# InsideFund — Mutual Fund Look-Through Analyzer

**Live App:** https://insidefund-s6klfxxaiwmlm9e7zymfba.streamlit.app/

**InsideFund** is a Python & Streamlit portfolio look-through analyzer built to audit a 10-fund Indian equity mutual fund portfolio against AMFI market-cap classifications and NSE Nifty Total Returns Index (TRI) benchmarks. It separates offline data ingestion and deterministic calculations from the interactive UI and fact-grounded Gemini AI insights.

---

## What InsideFund Does

- **Portfolio Cash-Flow Simulation (`Portfolio`):** Evaluates a default 36-month ₹10,000 monthly SIP across all 10 funds (`2024-01-01` to `2026-12-01`, valued on the latest common NAV date `2026-12-09`), or a user-uploaded CSV (`fund_id, date, amount, type`) with unit accounting (`buy`/`sell`). Computes Net Invested, Current Value, Fund Weights, Portfolio XIRR (365-day), and a **Blended Benchmark XIRR** matching each fund's exact trade dates to its category TRI.
- **Look-Through Equity & Asset Exposure (`Exposure`):** Rolls up scheme-level AMC monthly portfolio disclosures (`2026-11-30`) across all held funds ($e_s = \sum_f w_f h_{fs}$), reporting Top-10 concentration, Effective Number of Stocks ($1 / \sum p_s^2$), Sector breakdown, AMFI Market-Cap split (ISIN-only join, no name guessing), Asset-Type allocation, searchable/filterable stock table, and CSV export (`insidefund_exposure.csv`).
- **Pairwise Fund Overlap (`Overlap`):** Renders a 10×10 interactive heatmap of pairwise equity overlap ($\sum_s \min(h_{As}, h_{Bs})$ over `domestic_equity` + `foreign_equity`), ranks the most similar fund pairs, and provides a common-stock drilldown.
- **Risk & Return vs Benchmark (`Risk and Returns`):** Computes 1Y/3Y/5Y CAGRs (`365.25` day count), Rolling 1-Year returns, annualized Volatility ($\times\sqrt{252}$), Beta, Tracking Error, Max Drawdown, and CAGR-based Sharpe, Sortino, and Alpha (enabled once the user sets the 91-day Indian T-bill yield). All metrics inner-join fund NAV and benchmark TRI on common trading dates before computation.
- **Methodology & Validation Disclosures (`Data and Method`):** Displays separate **Holdings As-Of Date** (`2026-11-30`) and **Portfolio Valuation Date** (`2026-12-09`), exact formulas, benchmark TRI verification status, per-fund weight validation totals, `Unclassified` ISINs, and the complete logged excluded-rows audit (`data/clean/excluded_rows.csv`).
- **Fact-Grounded AI Insights:** Sends a compact JSON of computed facts to `google-genai` (`gemini-3.5-flash-lite`), enforces strict numeric grounding and a no-buy/sell-advice filter, and falls back deterministically to rule-based summary findings if the API key is missing, the API fails, or any ungrounded number appears.

---

## Fund Universe (`config/funds.yaml`)

| `fund_id` | Scheme Name (Direct Plan – Growth) | Category | Category Benchmark (TRI) | AMFI Code |
| :--- | :--- | :--- | :--- | :--- |
| `icici_lc` | ICICI Prudential Large Cap Fund | Large cap | Nifty 100 TRI | `120586` |
| `nippon_lc` | Nippon India Large Cap Fund | Large cap | Nifty 100 TRI | `118632` |
| `ppfas_fc` | Parag Parikh Flexi Cap Fund | Flexi cap | Nifty 500 TRI | `122639` |
| `hdfc_fc` | HDFC Flexi Cap Fund | Flexi cap | Nifty 500 TRI | `118955` |
| `hdfc_mc` | HDFC Mid Cap Fund | Mid cap | Nifty Midcap 150 TRI | `118989` |
| `nippon_mc` | Nippon India Growth Mid Cap Fund | Mid cap | Nifty Midcap 150 TRI | `118668` |
| `nippon_sc` | Nippon India Small Cap Fund | Small cap | Nifty Smallcap 250 TRI | `118778` |
| `sbi_sc` | SBI Small Cap Fund | Small cap | Nifty Smallcap 250 TRI | `125497` |
| `sbi_elss` | SBI ELSS Tax Saver Fund | ELSS | Nifty 500 TRI | `119723` |
| `hdfc_n50` | HDFC Nifty 50 Index Fund | Index | Nifty 50 TRI | `119063` |

---

## Project Structure

```text
app.py                         # InsideFund 5-page Streamlit UI (vertical Portfolio Controls sidebar)
ui_helpers.py                  # Indian ₹ formatting, cached data loader, CSV validator, fallback findings
config/
  funds.yaml                   # 10-fund definitions, benchmarks, LLM model name, null T-bill default
  ingestion.yaml               # Per-AMC workbook layout configs and AMFI/TRI schema settings
src/
  nav.py                       # AMFI mfapi.in Direct-Growth fetcher, CSV cache, gap & dropped-row logging
  ingest.py                    # Offline AMC portfolio, AMFI market-cap, and TRI CSV ingestion
  validate.py                  # ISIN regex, 99–101% totals, duplicate ISIN, common date, TRI checks
  cashflows.py                 # 36M SIP generator, CSV transaction parser, 365-day XIRR & blended TRI XIRR
  exposure.py                  # Look-through stock/sector/market-cap/asset weights & effective stocks
  overlap.py                   # Symmetric pairwise equity overlap matrix & common-stock drilldown
  performance.py               # Inner-joined CAGRs (365.25), rolling 1Y returns, risk metrics (252d)
  insights.py                  # Fact-grounded google-genai client, numeric verifier, rule-based fallback
data/
  raw/                         # Ignored in git: official AMC Excel sheets, AMFI list, Nifty TRI CSVs
  clean/                       # Clean validated CSV/Parquet tables tracked for zero-config app launch
tests/                         # Pytest unit & real-data integration tests
```

---

## Local Setup & Running

**Requirements:** Python 3.11+ (tested on Python 3.13.3).

```powershell
# 1. Create and activate a virtual environment (recommended)
python -m venv .venv
.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Optional: enable live Gemini AI insights (app works without a key using rule-based findings)
New-Item -ItemType Directory -Force .streamlit | Out-Null
'GEMINI_API_KEY = "your-google-ai-studio-key"' | Out-File -Encoding utf8 .streamlit\secrets.toml

# 4. Run tests
python -m pytest -v

# 5. Launch InsideFund
streamlit run app.py
```

---

## Data Refresh Workflow

1. **Refresh Daily NAVs (`data/clean/nav/*.csv`):** Uses `https://api.mfapi.in` for Direct Plan – Growth NAVs configured in `config/funds.yaml`.
2. **Download Official Raw Disclosures (`data/raw/`):**
   - AMC monthly portfolio disclosures for all 10 schemes (`data/raw/holdings/{fund_id}.xlsx`), sharing a single month-end date.
   - AMFI semi-annual market capitalization categorization workbook (`data/raw/amfi_marketcap.xlsx`).
   - NSE Nifty Total Returns Index (TRI) historical CSVs (`data/raw/tri/{benchmark_id}.csv`), verified for the `Total Returns Index` column (never price-only).
3. **Run Offline Ingestion & Validation (`src/ingest.py` / `src/validate.py`):** Produces `data/clean/holdings.csv`, `data/clean/holdings.parquet`, `data/clean/excluded_rows.csv`, and `data/clean/tri/*.csv`. Every excluded header, subtotal, or footnote row is logged with a reason; ingestion stops on any validation failure.

---

## Methodology & Key Formulas

- **Portfolio Weight:** $w_f = \text{Current Value}_f / \sum_k \text{Current Value}_k$
- **Look-Through Stock Exposure:** $e_s = \sum_f w_f \cdot h_{fs}$
- **Pairwise Equity Overlap:** $\text{Overlap}(A, B) = \sum_s \min(h_{As}, h_{Bs})$ over `domestic_equity` + `foreign_equity` ISINs.
- **Effective Number of Stocks:** $N_{\text{eff}} = 1 / \sum_s p_s^2$ where $p_s$ is normalized over equity holdings only.
- **XIRR (365-day):** Annualized rate $r$ solving $\sum_i \text{CF}_i / (1+r)^{\text{days}_i / 365} = 0$ via `scipy.optimize.brentq`. Portfolio benchmark XIRR is **blended** using identical cash-flow dates mapped to each fund's assigned TRI.
- **CAGR (365.25-day):** $(\text{NAV}_{\text{end}} / \text{NAV}_{\text{start}})^{365.25 / \text{days}} - 1$.
- **Risk Ratios (3Y default window, common fund–TRI dates):**
  - Volatility: $\text{std}(r_{\text{daily}}) \times \sqrt{252}$
  - Beta: $\text{cov}(r_f, r_b) / \text{var}(r_b)$
  - Tracking Error: $\text{std}(r_f - r_b) \times \sqrt{252}$
  - Max Drawdown: $\min(\text{NAV} / \text{running max} - 1)$
  - Sharpe: $(\text{CAGR}_f - r_f) / \text{Vol}_f$
  - Sortino: $(\text{CAGR}_f - r_f) / \left(\sqrt{\text{mean}(\min(r_f - r_f/252, 0)^2)} \times \sqrt{252}\right)$
  - Alpha: $\text{CAGR}_f - [r_f + \beta \cdot (\text{CAGR}_b - r_f)]$

---

## Limitations & Disclosures

- **Not investment advice:** Educational portfolio analytics only; InsideFund never issues buy, sell, or hold recommendations.
- **CAGR-based risk metrics:** Alpha, Sharpe, and Sortino use 3Y CAGRs in the numerator rather than arithmetic/monthly mean returns, and Sortino evaluates daily downside deviation across all common days; figures may differ from AMC factsheets or third-party portals.
- **Category vs Tier-1 Benchmarks:** Comparisons use Nifty category TRI indices (`Nifty 50`, `Nifty 100`, `Nifty Midcap 150`, `Nifty Smallcap 250`, `Nifty 500`), which may differ from schemes benchmarked to BSE or custom Tier-1 indices.
- **Scheme-Level Holdings Lag:** Direct-Growth daily NAVs are valued as of `2026-12-09`, while AMC portfolio disclosures reflect scheme-level month-end holdings (`2026-11-30`).
- **ISIN-Only Market Cap Join:** Domestic equities missing from the `2026-06-30` AMFI semi-annual list (pre-IPO/unlisted holdings such as NSE, Jio Platforms, Mahanadi Coalfields, or post-cutoff listings, notably `4.68%` in `nippon_sc`) remain `Unclassified` (`0.67%` of default portfolio) without heuristic guessing.

---

## Deploying to Streamlit Community Cloud

1. Ensure the latest code and `data/clean/` files are committed and pushed to your GitHub repository (raw files under `data/raw/` and `.streamlit/secrets.toml` remain gitignored).
2. Sign in to [share.streamlit.io](https://share.streamlit.io) and click **Create app** → **Yup, I have an app**.
3. Select your GitHub repository, branch (`master`), and main file path: **`app.py`**.
4. *(Optional)* In **Advanced settings → Secrets**, add:
   ```toml
   GEMINI_API_KEY = "your-google-ai-studio-key"
   ```
   (If omitted, the app runs normally using deterministic rule-based findings.)
5. Click **Deploy** — Streamlit Cloud will install `requirements.txt` and serve InsideFund directly from `data/clean/`.

