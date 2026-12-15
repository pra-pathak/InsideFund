"""Fact-grounded AI insights using google-genai with strict numeric verification and template fallback."""

from __future__ import annotations

import json
import logging
import math
import re
import time
from typing import Any

import pandas as pd
from pydantic import BaseModel

from src.overlap import rank_similar_pairs

logger = logging.getLogger(__name__)

_BUY_SELL_PATTERN = re.compile(
    r"\b(should buy|should sell|recommend buying|recommend selling|"
    r"buy more|sell off|exit this fund|exit the fund|switch into|switch to|"
    r"strong buy|strong sell|target price)\b",
    flags=re.IGNORECASE,
)
_NUMBER_PATTERN = re.compile(r"(?<![A-Za-z0-9_])[-+]?\d[\d,]*(?:\.\d+)?(?![A-Za-z0-9_])")
_LEADING_BULLET_PATTERN = re.compile(r"^\s*\d+[.)]\s+")
DEFAULT_FALLBACK_MODELS: tuple[str, ...] = ("gemini-3.5-flash", "gemini-3.7-flash")
_TRANSIENT_ERR_MARKERS = ("503", "unavailable", "high demand", "overloaded", "429", "resource_exhausted", "404", "not_found")


def _is_retryable_model_error(exc: Exception) -> bool:
    """Return True if an exception represents transient capacity/rate/availability errors."""
    msg = str(exc).lower()
    return any(m in msg for m in _TRANSIENT_ERR_MARKERS)


def call_gemini_with_model_fallback(
    prompt: str,
    *,
    api_key: str | None,
    model_name: str,
    fallback_models: tuple[str, ...] | list[str] = DEFAULT_FALLBACK_MODELS,
    response_schema: Any = None,
    client: Any = None,
    retry_delay_s: float = 0.4,
) -> tuple[str, str]:
    """Call Gemini with transient 503/429 retry and fallback model rotation; returns (text, used_model)."""
    if client is not None:
        resp = client.models.generate_content(model=model_name, contents=prompt)
        raw_text = str(getattr(resp, "text", "") or "").strip()
        if not raw_text:
            raise ValueError("Empty response from Gemini model")
        return raw_text, model_name

    from google import genai
    from google.genai import types

    genai_client = genai.Client(api_key=api_key)
    config_kwargs: dict[str, Any] = {
        "temperature": 0.2,
        "response_mime_type": "application/json",
    }
    if response_schema is not None:
        config_kwargs["response_schema"] = response_schema
    config = types.GenerateContentConfig(**config_kwargs)

    candidates: list[str] = []
    for m in [model_name, *list(fallback_models)]:
        if m and m not in candidates:
            candidates.append(m)

    last_exc: Exception | None = None
    for idx, cand in enumerate(candidates):
        attempts = 2 if idx == 0 else 1
        for attempt in range(attempts):
            try:
                resp = genai_client.models.generate_content(
                    model=cand, contents=prompt, config=config
                )
                raw_text = str(getattr(resp, "text", "") or "").strip()
                if not raw_text:
                    raise ValueError("Empty response from Gemini model")
                return raw_text, cand
            except Exception as exc:
                last_exc = exc
                if not _is_retryable_model_error(exc):
                    raise
                if attempt + 1 < attempts and retry_delay_s > 0:
                    time.sleep(retry_delay_s)
        logger.warning("Gemini model %s unavailable (%s); trying next fallback.", cand, last_exc)

    assert last_exc is not None
    raise last_exc


class _FindingsPayload(BaseModel):
    """Structured schema requested from Gemini."""

    findings: list[str]


def build_facts_json(
    portfolio_res: dict[str, Any],
    exposure_res: dict[str, Any],
    overlap_matrix: pd.DataFrame,
    perf_by_fund: dict[str, dict[str, Any]],
    fund_names: dict[str, str],
    *,
    holdings_as_of: str,
    valuation_date: str,
    rf_decimal: float | None = None,
    sip_months: int = 36,
    fund_benchmarks: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Assemble a compact, strictly factual JSON payload from computed portfolio results."""
    net_inv = float(portfolio_res.get("net_invested", 0.0))
    curr_val = float(portfolio_res.get("current_value", 0.0))
    gain = float(portfolio_res.get("gain", curr_val - net_inv))
    p_xirr = portfolio_res.get("portfolio_xirr")
    b_xirr = portfolio_res.get("blended_benchmark_xirr")

    summary_df = portfolio_res.get("fund_summary", pd.DataFrame())
    fund_perf_rows: list[dict[str, Any]] = []
    best_xirr: dict[str, Any] | None = None
    worst_xirr: dict[str, Any] | None = None
    if not summary_df.empty:
        valid_xirr = summary_df.dropna(subset=["xirr"]).sort_values("xirr", ascending=False)
        if not valid_xirr.empty:
            top_r = valid_xirr.iloc[0]
            bot_r = valid_xirr.iloc[-1]
            best_xirr = {
                "fund_id": str(top_r["fund_id"]),
                "scheme_name": fund_names.get(str(top_r["fund_id"]), str(top_r["fund_id"])),
                "xirr_pct": round(float(top_r["xirr"]) * 100.0, 2),
                "bench_xirr_pct": round(float(top_r["bench_xirr"]) * 100.0, 2)
                if pd.notna(top_r["bench_xirr"])
                else None,
            }
            worst_xirr = {
                "fund_id": str(bot_r["fund_id"]),
                "scheme_name": fund_names.get(str(bot_r["fund_id"]), str(bot_r["fund_id"])),
                "xirr_pct": round(float(bot_r["xirr"]) * 100.0, 2),
                "bench_xirr_pct": round(float(bot_r["bench_xirr"]) * 100.0, 2)
                if pd.notna(bot_r["bench_xirr"])
                else None,
            }

    beating_3y = 0
    best_3y: dict[str, Any] | None = None
    lowest_vol: dict[str, Any] | None = None
    for fid, pres in perf_by_fund.items():
        cagr_3y = pres["cagr"]["3y"]["fund"]
        bench_3y = pres["cagr"]["3y"]["bench"]
        risk = pres["risk"]
        if cagr_3y is not None and bench_3y is not None and cagr_3y > bench_3y:
            beating_3y += 1
        row_dict: dict[str, Any] = {
            "fund_id": fid,
            "scheme_name": fund_names.get(fid, fid),
            "benchmark_name": (fund_benchmarks or {}).get(fid, ""),
            "cagr_1y_pct": round(pres["cagr"]["1y"]["fund"] * 100.0, 2)
            if pres["cagr"]["1y"]["fund"] is not None
            else None,
            "bench_1y_pct": round(pres["cagr"]["1y"]["bench"] * 100.0, 2)
            if pres["cagr"]["1y"]["bench"] is not None
            else None,
            "cagr_3y_pct": round(cagr_3y * 100.0, 2) if cagr_3y is not None else None,
            "bench_3y_pct": round(bench_3y * 100.0, 2) if bench_3y is not None else None,
            "volatility_3y_pct": round(risk["volatility_fund"] * 100.0, 2)
            if risk["volatility_fund"] is not None
            else None,
            "beta_3y": round(risk["beta"], 2) if risk["beta"] is not None else None,
            "max_drawdown_3y_pct": round(risk["max_drawdown_fund"] * 100.0, 2)
            if risk["max_drawdown_fund"] is not None
            else None,
        }
        if rf_decimal is not None:
            row_dict["sharpe_3y"] = round(risk["sharpe_fund"], 2) if risk["sharpe_fund"] is not None else None
            row_dict["alpha_3y_pct"] = round(risk["alpha"] * 100.0, 2) if risk["alpha"] is not None else None
        fund_perf_rows.append(row_dict)

    valid_3y = [r for r in fund_perf_rows if r["cagr_3y_pct"] is not None]
    if valid_3y:
        best_3y = max(valid_3y, key=lambda x: x["cagr_3y_pct"])
    valid_vol = [r for r in fund_perf_rows if r["volatility_3y_pct"] is not None]
    if valid_vol:
        lowest_vol = min(valid_vol, key=lambda x: x["volatility_3y_pct"])

    eq_df = exposure_res.get("equity_exposure", pd.DataFrame())
    top_stocks = [
        {
            "instrument_name": str(r["instrument_name"]),
            "isin": str(r["isin"]),
            "exposure_pct": round(float(r["exposure"]) * 100.0, 2),
            "value_lakhs": round(float(r["value_inr"]) / 1e5, 2),
            "contributing_fund_count": int(r["contributing_fund_count"]),
        }
        for _, r in eq_df.head(5).iterrows()
    ]

    sec_df = exposure_res.get("sector_exposure", pd.DataFrame())
    top_sectors = [
        {
            "industry": str(r["industry"]),
            "exposure_pct": round(float(r["exposure"]) * 100.0, 2),
        }
        for _, r in sec_df.head(5).iterrows()
    ]

    mcap_df = exposure_res.get("market_cap_exposure", pd.DataFrame())
    market_cap_pct = {
        str(r["market_cap"]): round(float(r["exposure"]) * 100.0, 2)
        for _, r in mcap_df.iterrows()
    }
    asset_df = exposure_res.get("asset_type_exposure", pd.DataFrame())
    asset_type_pct = {
        str(r["asset_type"]): round(float(r["exposure"]) * 100.0, 2)
        for _, r in asset_df.iterrows()
    }

    ranked_pairs = rank_similar_pairs(overlap_matrix)
    top_pairs = [
        {
            "fund_a": fund_names.get(str(r["fund_a"]), str(r["fund_a"])),
            "fund_b": fund_names.get(str(r["fund_b"]), str(r["fund_b"])),
            "overlap_pct": round(float(r["overlap"]) * 100.0, 2),
        }
        for _, r in ranked_pairs.head(5).iterrows()
    ]

    facts: dict[str, Any] = {
        "metadata": {
            "holdings_as_of_date": holdings_as_of,
            "valuation_date": valuation_date,
            "fund_count": len(fund_names),
            "sip_months": sip_months,
            "risk_window_years": 3,
            "horizons_years": [1, 3, 5],
            "risk_free_rate_pct": round(rf_decimal * 100.0, 2) if rf_decimal is not None else None,
        },
        "portfolio": {
            "net_invested_inr": round(net_inv, 2),
            "net_invested_lakhs": round(net_inv / 1e5, 2),
            "current_value_inr": round(curr_val, 2),
            "current_value_lakhs": round(curr_val / 1e5, 2),
            "gain_inr": round(gain, 2),
            "gain_lakhs": round(gain / 1e5, 2),
            "gain_pct": round((gain / net_inv) * 100.0, 2) if net_inv > 0 else 0.0,
            "portfolio_xirr_pct": round(float(p_xirr) * 100.0, 2) if p_xirr is not None else None,
            "blended_benchmark_xirr_pct": round(float(b_xirr) * 100.0, 2) if b_xirr is not None else None,
            "xirr_spread_pp": round((float(p_xirr) - float(b_xirr)) * 100.0, 2)
            if p_xirr is not None and b_xirr is not None
            else None,
            "best_xirr_fund": best_xirr,
            "worst_xirr_fund": worst_xirr,
        },
        "exposure": {
            "total_equity_pct": round(float(exposure_res.get("total_equity_weight", 0.0)) * 100.0, 2),
            "non_equity_pct": round(
                (float(exposure_res.get("total_exposure", 0.0)) - float(exposure_res.get("total_equity_weight", 0.0)))
                * 100.0,
                2,
            ),
            "unique_equity_stocks": int(len(eq_df)),
            "effective_stocks": round(float(exposure_res.get("effective_stocks", 0.0)), 1),
            "top_10_concentration_pct": round(float(exposure_res.get("top_10_concentration", 0.0)) * 100.0, 2),
            "top_10_equity_concentration_pct": round(
                float(exposure_res.get("top_10_equity_concentration", 0.0)) * 100.0, 2
            ),
            "top_5_stocks": top_stocks,
            "top_5_sectors": top_sectors,
            "market_cap_pct": market_cap_pct,
            "asset_type_pct": asset_type_pct,
        },
        "overlap": {
            "average_overlap_pct": round(float(ranked_pairs["overlap"].mean()) * 100.0, 2)
            if not ranked_pairs.empty
            else 0.0,
            "top_5_pairs": top_pairs,
            "lowest_overlap_pct": round(float(ranked_pairs["overlap"].iloc[-1]) * 100.0, 2)
            if not ranked_pairs.empty
            else 0.0,
        },
        "performance_vs_benchmarks": {
            "funds_beating_3y_bench": beating_3y,
            "total_funds": len(perf_by_fund),
            "best_3y_cagr_fund": best_3y,
            "lowest_vol_fund": lowest_vol,
            "funds": fund_perf_rows,
        },
    }
    return facts


def extract_allowed_numbers(facts: Any) -> set[float]:
    """Collect all numeric values from facts JSON along with standard rounded variants."""
    raw_nums: list[float] = []

    def _walk(node: Any) -> None:
        if isinstance(node, bool) or node is None:
            return
        if isinstance(node, (int, float)):
            val = float(node)
            if math.isfinite(val):
                raw_nums.append(val)
            return
        if isinstance(node, dict):
            for v in node.values():
                _walk(v)
        elif isinstance(node, (list, tuple)):
            for item in node:
                _walk(item)

    _walk(facts)

    allowed: set[float] = set()
    for val in raw_nums:
        allowed.add(val)
        allowed.add(abs(val))
        for dec in (0, 1, 2):
            allowed.add(round(val, dec))
            allowed.add(round(abs(val), dec))
    # Common structural constants in 5-finding / top-10 prose
    allowed.update({1.0, 2.0, 3.0, 4.0, 5.0, 10.0})
    return allowed


def _strip_known_dates_and_names(text: str, facts: dict[str, Any]) -> str:
    """Remove known metadata date literals and benchmark/scheme names containing numbers."""
    cleaned = text
    meta = facts.get("metadata", {})
    full_date_tokens: list[str] = []
    years: set[str] = set()
    for key in ("holdings_as_of_date", "valuation_date"):
        d = meta.get(key)
        if isinstance(d, str) and d:
            full_date_tokens.append(d)
            try:
                ts = pd.Timestamp(d)
                years.add(ts.strftime("%Y"))
                for fmt in ("%d %b %Y", "%b %d, %Y", "%B %d, %Y", "%d-%b-%Y"):
                    full_date_tokens.append(ts.strftime(fmt))
            except Exception:
                pass

    # Strip full dates longest-first before standalone years
    for tok in sorted(set(full_date_tokens), key=len, reverse=True):
        cleaned = cleaned.replace(tok, " ")
    for yr in years:
        cleaned = re.sub(rf"\b{re.escape(yr)}\b", " ", cleaned)

    # Strip exact scheme/benchmark/stock names appearing in facts (e.g. "Nifty 50", "Nifty 500", "91-day")
    named_entities: set[str] = {"91-day", "91-Day"}
    for f in facts.get("performance_vs_benchmarks", {}).get("funds", []):
        for k in ("scheme_name", "benchmark_name"):
            v = f.get(k)
            if isinstance(v, str) and v:
                named_entities.add(v)
    for p in facts.get("overlap", {}).get("top_5_pairs", []):
        for k in ("fund_a", "fund_b"):
            v = p.get(k)
            if isinstance(v, str) and v:
                named_entities.add(v)
    for k in ("best_xirr_fund", "worst_xirr_fund"):
        obj = facts.get("portfolio", {}).get(k)
        if isinstance(obj, dict) and obj.get("scheme_name"):
            named_entities.add(str(obj["scheme_name"]))
    for s in facts.get("exposure", {}).get("top_5_stocks", []):
        if s.get("instrument_name"):
            named_entities.add(str(s["instrument_name"]))

    for ent in sorted(named_entities, key=len, reverse=True):
        cleaned = cleaned.replace(ent, " ")
    return cleaned


def verify_insights_response(
    findings: list[str],
    facts: dict[str, Any],
) -> tuple[bool, str]:
    """Verify exactly 5 findings, no buy/sell advice, and every number grounded in facts JSON."""
    if not isinstance(findings, list) or len(findings) != 5:
        return False, f"expected 5 findings, got {len(findings) if isinstance(findings, list) else type(findings)}"

    allowed = extract_allowed_numbers(facts)

    for idx, raw_line in enumerate(findings):
        line = str(raw_line).strip()
        if not line:
            return False, f"finding {idx + 1} is empty"
        if _BUY_SELL_PATTERN.search(line):
            return False, f"finding {idx + 1} contains prohibited buy/sell advice language"

        stripped = _LEADING_BULLET_PATTERN.sub("", line)
        stripped = _strip_known_dates_and_names(stripped, facts)
        for match in _NUMBER_PATTERN.finditer(stripped):
            token = match.group(0).replace(",", "")
            try:
                num = float(token)
            except ValueError:
                continue
            if not any(abs(num - target) <= 0.011 for target in allowed):
                return False, f"ungrounded number {match.group(0)!r} in finding {idx + 1}"

    return True, "verified"


def build_prompt(facts: dict[str, Any]) -> str:
    """Create the prompt instructing Gemini to produce 5 grounded plain-English findings."""
    facts_str = json.dumps(facts, indent=2)
    return (
        "You are a factual mutual fund portfolio analyst.\n"
        "Using ONLY the numbers present in the JSON facts below, write exactly 5 concise, "
        "plain-English findings covering: (1) portfolio return/XIRR vs blended benchmark, "
        "(2) top vs lagging fund performance, (3) look-through stock/sector concentration and effective stocks, "
        "(4) market-cap/asset-type mix, and (5) pairwise fund overlap.\n\n"
        "STRICT RULES:\n"
        "- Do NOT calculate new metrics or invent any numbers. Every number in your text must appear in the JSON.\n"
        "- Include the supporting figures from the JSON in each finding.\n"
        "- Do NOT make any buy, sell, hold, or switch recommendations.\n"
        "- Return JSON matching {\"findings\": [\"...\", \"...\", \"...\", \"...\", \"...\"]}.\n\n"
        f"FACTS JSON:\n{facts_str}"
    )


def generate_ai_insights(
    facts: dict[str, Any],
    template_findings: list[str],
    *,
    api_key: str | None = None,
    model_name: str = "gemini-3.5-flash-lite",
    fallback_models: tuple[str, ...] | list[str] = DEFAULT_FALLBACK_MODELS,
    client: Any = None,
) -> dict[str, Any]:
    """Generate 5 AI findings via google-genai, falling back to template_findings on any failure."""
    if not api_key and client is None:
        return {
            "source": "template",
            "findings": list(template_findings),
            "reason": "missing_api_key",
            "facts": facts,
        }

    used_model = model_name
    try:
        prompt = build_prompt(facts)
        raw_text, used_model = call_gemini_with_model_fallback(
            prompt,
            api_key=api_key,
            model_name=model_name,
            fallback_models=fallback_models,
            response_schema=_FindingsPayload,
            client=client,
        )
        parsed = json.loads(raw_text)
        findings = [str(x).strip() for x in parsed.get("findings", [])]
    except Exception as exc:
        logger.warning("Gemini insights failed (%s); using template fallback.", exc)
        return {
            "source": "template",
            "findings": list(template_findings),
            "reason": f"api_error: {exc}",
            "facts": facts,
        }

    ok, reason = verify_insights_response(findings, facts)
    if not ok:
        logger.warning("Gemini insights verification failed (%s); using template fallback.", reason)
        return {
            "source": "template",
            "findings": list(template_findings),
            "reason": f"verification_failed: {reason}",
            "facts": facts,
        }

    return {
        "source": "gemini",
        "model": used_model,
        "findings": findings,
        "reason": "verified",
        "facts": facts,
    }
