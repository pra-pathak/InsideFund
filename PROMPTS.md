# Antigravity prompts

Put PRD.md, AGENTS.md and this file in the project root. Use Planning mode. Paste one prompt at a time.

## 0. Kickoff
```
You are the lead engineer on this project. Read PRD.md and AGENTS.md fully. Do not write code yet.
Give me: (1) your understanding in 10 lines, (2) a phase-wise implementation plan with files and tests, (3) ambiguities or errors you see in the PRD, including any formula you disagree with, (4) the exact files I must download, with filenames and folders.
Wait for my approval.
```

## 1. Setup and NAV
```
Phase 1. Create the structure in PRD section 6, requirements.txt, .gitignore and config/funds.yaml.
Resolve each scheme's AMFI code through the mfapi.in search endpoint, Direct plan Growth option only. Show me a table of matched names and codes to confirm.
Then build src/nav.py with caching, retries and a report of history length and gaps per fund. Add tests. Stop.
```

## 2. Holdings ingestion (most important)
```
Phase 2. Inspect every file in data/raw/holdings/ and describe its sheet and column layout before writing a parser. An AMC file may hold many schemes, so pick the correct one by name.
Build src/ingest.py with per-AMC settings in config, and src/validate.py following PRD sections 3 and 7. Join the AMFI market cap list on ISIN.
Output a validation report: per fund, weight total, row count, excluded rows with reasons, unclassified ISINs. Show it to me and stop.
```

## 3. Calculation engine
```
Phase 3. Build cashflows.py, exposure.py, overlap.py and performance.py using the exact formulas in PRD section 5. Pure functions only. Implement every test in section 9 plus edge cases: short history, missing dates, zero variance, sells.
Then print a hand-checkable trace for two stocks' look-through exposure, one overlap pair and one fund's XIRR, with an Excel-ready cash flow CSV. Stop.
```

## 4. Streamlit app
```
Phase 4. Build app.py with five pages: Portfolio, Exposure, Overlap, Risk and Returns, Data and Method (features F1–F5, F7, F8).
Clean and readable: key numbers first, then charts, then tables. Indian rupee formatting (lakh, crore). Show the holdings as-of date on every page. Cache loading. Handle empty or bad uploads with a helpful message.
Run it, test each page in the browser, share screenshots. Stop.
```

## 5. AI insights
```
Phase 5. Build src/insights.py as in PRD section 8. Create a compact facts JSON (top exposures, most overlapping pairs, concentration, performance against benchmarks). Ask the model for 5 findings, each with its supporting figures.
Add the numeric check and template fallback. Test: no key, API error, and a response containing an invented number. Stop.
```

## 6. Review
```
Phase 6. Act as a sceptical fund analyst trying to break this app. Check formulas, date alignment, joins, rounding, labels and misleading claims. List issues by severity with evidence. Do not fix anything until I choose.
```

## 7. Ship
```
Phase 7. Write README.md (what it does, setup, data refresh, method, limitations) and complete AI_LOG.md.
Prepare for Streamlit Community Cloud, scan the repo for secrets, and give me deployment steps. Draft the one-page memo from PRD section 10 using only real outputs from the app.
```

## When something breaks
```
Do not patch yet. Reproduce the problem, state the root cause with evidence, add a failing test, then fix it and run all tests.
```
