"""Fact-grounded Portfolio Q&A engine reusing computed analytics and numeric verification."""

from __future__ import annotations

import json
import logging
import re
from typing import Any

import pandas as pd
from pydantic import BaseModel

from src.insights import (
    _BUY_SELL_PATTERN,
    _NUMBER_PATTERN,
    DEFAULT_FALLBACK_MODELS,
    _strip_known_dates_and_names,
    call_gemini_with_model_fallback,
    extract_allowed_numbers,
)
from src.overlap import compute_pairwise_overlap, get_common_stocks, rank_similar_pairs
from src.scenarios import (
    STRESS_ASSUMPTION,
    WHAT_IF_DISCLOSURE,
    compute_portfolio_value_on_date,
    compute_stress_test,
    compute_what_if_exclusion,
    search_stock_exposure,
)

logger = logging.getLogger(__name__)

_PCT_IN_TEXT = re.compile(r"(\d+(?:\.\d+)?)\s*%")
_ISIN_IN_TEXT = re.compile(r"\b([A-Z]{2}[A-Z0-9]{9}[0-9])\b", flags=re.IGNORECASE)
_DATE_IN_TEXT = re.compile(
    r"\b(\d{4}-\d{1,2}-\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{4}|\d{1,2}\s+[A-Za-z]{3,9}\s+\d{4})\b"
)
_ADVICE_INTENT = re.compile(
    r"\b(should i buy|should i sell|should i exit|should i invest|which fund to buy|"
    r"recommend|target price|will .+ double|predict|forecast|best fund to buy)\b",
    flags=re.IGNORECASE,
)
_FUND_SHORT_ALIASES: dict[str, tuple[str, ...]] = {
    "icici_lc": ("icici", "icici large cap", "icici pru large cap", "bluechip"),
    "nippon_lc": ("nippon large cap", "nippon india large cap"),
    "ppfas_fc": ("ppfas", "parag parikh", "parag parikh flexi"),
    "hdfc_fc": ("hdfc flexi", "hdfc flexi cap"),
    "hdfc_mc": ("hdfc mid", "hdfc mid cap", "hdfc mid-cap"),
    "nippon_mc": ("nippon mid", "nippon growth", "nippon india growth"),
    "nippon_sc": ("nippon small", "nippon india small"),
    "sbi_sc": ("sbi small", "sbi small cap", "sbi smallcap"),
    "sbi_elss": ("sbi elss", "sbi tax saver", "elss"),
    "hdfc_n50": ("hdfc nifty 50", "nifty 50 index", "index fund"),
}
_SECTOR_ALIASES: dict[str, str] = {
    "banking": "Banks",
    "banks": "Banks",
    "bank": "Banks",
    "pharma": "Pharmaceuticals & Biotechnology",
    "pharmaceuticals": "Pharmaceuticals & Biotechnology",
    "software": "IT - Software",
    "it sector": "IT - Software",
    "tech": "IT - Software",
    "technology": "IT - Software",
    "auto components": "Auto Components",
    "automobiles": "Automobiles",
    "auto sector": "Automobiles",
    "finance": "Finance",
    "financials": "Finance",
    "nbfc": "Finance",
    "telecom": "Telecom - Services",
    "oil": "Petroleum Products",
    "power": "Power",
}
_STRUCTURAL_TOKENS = (
    "Top-10",
    "Top 10",
    "Top 5",
    "1-year",
    "3-year",
    "5-year",
    "1Y",
    "3Y",
    "5Y",
    "36M",
    "36-month",
    "91-day",
    "91-Day",
    "0%",
)


class _ChatAnswerPayload(BaseModel):
    """Structured answer payload requested from Gemini."""

    answer: str


def _clean_stock_phrase(name: str) -> str:
    """Strip common legal suffixes from an instrument name for substring matching."""
    cleaned = re.sub(
        r"\b(ltd\.?|limited|pvt\.?|private|inc\.?|corp\.?|corporation|plc)\b",
        "",
        name,
        flags=re.IGNORECASE,
    )
    return re.sub(r"\s+", " ", cleaned).strip(" .,()-")


def _match_funds_in_question(
    q_lower: str,
    fund_names: dict[str, str],
) -> list[str]:
    """Identify fund_ids referenced in the user's question."""
    matched: list[str] = []
    for fid, scheme_name in fund_names.items():
        if re.search(rf"\b{re.escape(fid.lower())}\b", q_lower):
            matched.append(fid)
            continue
        # Strip trailing 'Fund' for more flexible match
        base = re.sub(r"\s+fund$", "", scheme_name.lower()).strip()
        if scheme_name.lower() in q_lower or (len(base) >= 6 and base in q_lower):
            matched.append(fid)
            continue
        aliases = _FUND_SHORT_ALIASES.get(fid, ())
        # Prefer multi-word aliases before single words like 'icici' or 'elss'
        if any(re.search(rf"\b{re.escape(alias)}\b", q_lower) for alias in aliases):
            matched.append(fid)
    return matched


def _match_stocks_in_question(
    question: str,
    exposure_res: dict[str, Any],
    matched_funds: list[str],
) -> list[dict[str, str]]:
    """Identify specific held stocks/instruments referenced by ISIN or name in the question."""
    q_lower = question.lower()
    all_exp = exposure_res.get("all_holdings_exposure", pd.DataFrame())
    if all_exp.empty:
        return []

    isins_in_q = {m.group(1).upper() for m in _ISIN_IN_TEXT.finditer(question)}
    hits: list[dict[str, str]] = []
    seen_keys: set[str] = set()

    # Ignore generic bank/company words if user clearly asked about a fund/sector alone
    for _, row in all_exp.iterrows():
        isin = str(row.get("isin", "")).strip()
        inst = str(row.get("instrument_name", "")).strip()
        key = isin or inst
        if not key or key in seen_keys:
            continue

        if isin and isin.upper() in isins_in_q:
            hits.append({"isin": isin, "instrument_name": inst})
            seen_keys.add(key)
            continue

        core = _clean_stock_phrase(inst).lower()
        if len(core) < 3 or core in {"for", "and", "the", "tax", "cap", "mid", "net", "all", "new", "one", "two", "ten"}:
            continue
        # Require full cleaned name match (e.g. "hdfc bank", "icici bank", "infosys", "state bank of india")
        if re.search(rf"\b{re.escape(core)}\b", q_lower):
            hits.append({"isin": isin, "instrument_name": inst})
            seen_keys.add(key)
            continue
        # Also allow leading two significant words when >= 8 chars and not matching fund brand alone
        words = core.split()
        if len(words) >= 2:
            two_word = " ".join(words[:2])
            if len(two_word) >= 8 and re.search(rf"\b{re.escape(two_word)}\b", q_lower):
                if not (matched_funds and any(w in ("bank", "india") for w in words[:2]) and two_word not in q_lower):
                    hits.append({"isin": isin, "instrument_name": inst})
                    seen_keys.add(key)

    return hits[:5]


def _match_sectors_in_question(
    q_lower: str,
    exposure_res: dict[str, Any],
) -> list[str]:
    """Identify equity sector/industry names referenced in the user's question."""
    sec_df = exposure_res.get("sector_exposure", pd.DataFrame())
    if sec_df.empty:
        return []

    available = sec_df["industry"].astype(str).tolist()
    avail_lower = {s.lower(): s for s in available}
    matched: list[str] = []

    for sec in available:
        s_low = sec.lower()
        if len(s_low) >= 4 and re.search(rf"\b{re.escape(s_low)}\b", q_lower):
            if sec not in matched:
                matched.append(sec)

    for alias, canonical in _SECTOR_ALIASES.items():
        if canonical.lower() in avail_lower and re.search(rf"\b{re.escape(alias)}\b", q_lower):
            canon_exact = avail_lower[canonical.lower()]
            if canon_exact not in matched:
                matched.append(canon_exact)

    return matched[:5]


def _format_rupee_lakhs(val_inr: float) -> str:
    """Format INR concisely in Lakhs/Crores or integer rupees matching numbers in facts."""
    if abs(val_inr) >= 1e7:
        return f"₹{val_inr / 1e7:,.2f} Cr"
    if abs(val_inr) >= 1e5:
        return f"₹{val_inr / 1e5:,.2f} L"
    return f"₹{round(val_inr):,.0f}"


def _extract_date_from_question(question: str) -> tuple[pd.Timestamp | None, list[str]]:
    """Extract an explicit calendar date from the question along with display token variants."""
    m = _DATE_IN_TEXT.search(question)
    if not m:
        return None, []
    raw_tok = m.group(1).strip()
    # Try ISO first, then day-first formats (common in India)
    try:
        ts = (
            pd.to_datetime(raw_tok, format="%Y-%m-%d")
            if re.match(r"^\d{4}-", raw_tok)
            else pd.to_datetime(raw_tok, dayfirst=True)
        )
    except Exception:
        return None, []
    if pd.isna(ts):
        return None, []
    norm = pd.Timestamp(ts).normalize()
    tokens = [
        raw_tok,
        norm.strftime("%Y-%m-%d"),
        norm.strftime("%d-%m-%Y"),
        norm.strftime("%d %b %Y"),
        norm.strftime("%d %B %Y"),
        norm.strftime("%b %d, %Y"),
        norm.strftime("%B %d, %Y"),
        norm.strftime("%Y"),
    ]
    return norm, tokens


def resolve_question_context(
    question: str,
    *,
    holdings_df: pd.DataFrame,
    port_res: dict[str, Any],
    exposure_res: dict[str, Any],
    overlap_matrix: pd.DataFrame,
    perf_by_fund: dict[str, dict[str, Any]],
    facts: dict[str, Any],
    fund_names: dict[str, str],
    fund_benchmarks: dict[str, str] | None = None,
    nav_by_fund: dict[str, pd.DataFrame] | None = None,
) -> tuple[dict[str, Any], str, list[str]]:
    """Deterministically retrieve relevant computed slices and draft a fact-only fallback answer."""
    q_clean = question.strip()
    q_lower = q_clean.lower()
    extra_entities: list[str] = list(_STRUCTURAL_TOKENS)

    matched_funds = _match_funds_in_question(q_lower, fund_names)
    matched_stocks = _match_stocks_in_question(q_clean, exposure_res, matched_funds)
    matched_sectors = _match_sectors_in_question(q_lower, exposure_res)

    context: dict[str, Any] = {
        "question": q_clean,
        "facts": facts,
        "disclosures": {
            "advice_policy": "Educational analytics only; not investment advice.",
        },
    }

    # Add fund-specific computed slices
    summary_df = port_res.get("fund_summary", pd.DataFrame())
    sum_map = (
        {str(r["fund_id"]): r for _, r in summary_df.iterrows()}
        if not summary_df.empty
        else {}
    )
    matched_fund_details: list[dict[str, Any]] = []
    for fid in matched_funds:
        sname = fund_names.get(fid, fid)
        bname = (fund_benchmarks or {}).get(fid, "")
        extra_entities.extend([sname, bname, fid])
        srow = sum_map.get(fid, {})
        pres = perf_by_fund.get(fid, {})
        cagr = pres.get("cagr", {})
        risk = pres.get("risk", {})
        entry: dict[str, Any] = {
            "fund_id": fid,
            "scheme_name": sname,
            "benchmark_name": bname,
            "net_invested_inr": round(float(srow.get("net_invested", 0.0)), 2) if srow is not None else 0.0,
            "current_value_inr": round(float(srow.get("current_value", 0.0)), 2) if srow is not None else 0.0,
            "current_value_lakhs": round(float(srow.get("current_value", 0.0)) / 1e5, 2) if srow is not None else 0.0,
            "weight_pct": round(float(srow.get("fund_weight", 0.0)) * 100.0, 2) if srow is not None else 0.0,
            "xirr_pct": round(float(srow["xirr"]) * 100.0, 2) if pd.notna(srow.get("xirr")) else None,
            "bench_xirr_pct": round(float(srow["bench_xirr"]) * 100.0, 2)
            if pd.notna(srow.get("bench_xirr"))
            else None,
            "cagr_1y_pct": round(float(cagr["1y"]["fund"]) * 100.0, 2)
            if cagr.get("1y", {}).get("fund") is not None
            else None,
            "bench_1y_pct": round(float(cagr["1y"]["bench"]) * 100.0, 2)
            if cagr.get("1y", {}).get("bench") is not None
            else None,
            "cagr_3y_pct": round(float(cagr["3y"]["fund"]) * 100.0, 2)
            if cagr.get("3y", {}).get("fund") is not None
            else None,
            "bench_3y_pct": round(float(cagr["3y"]["bench"]) * 100.0, 2)
            if cagr.get("3y", {}).get("bench") is not None
            else None,
            "cagr_5y_pct": round(float(cagr["5y"]["fund"]) * 100.0, 2)
            if cagr.get("5y", {}).get("fund") is not None
            else None,
            "bench_5y_pct": round(float(cagr["5y"]["bench"]) * 100.0, 2)
            if cagr.get("5y", {}).get("bench") is not None
            else None,
            "volatility_3y_pct": round(float(risk["volatility_fund"]) * 100.0, 2)
            if risk.get("volatility_fund") is not None
            else None,
            "beta_3y": round(float(risk["beta"]), 2) if risk.get("beta") is not None else None,
            "max_drawdown_3y_pct": round(float(risk["max_drawdown_fund"]) * 100.0, 2)
            if risk.get("max_drawdown_fund") is not None
            else None,
            "sharpe_3y": round(float(risk["sharpe_fund"]), 2)
            if risk.get("sharpe_fund") is not None
            else None,
            "sortino_3y": round(float(risk["sortino_fund"]), 2)
            if risk.get("sortino_fund") is not None
            else None,
            "alpha_3y_pct": round(float(risk["alpha"]) * 100.0, 2)
            if risk.get("alpha") is not None
            else None,
        }
        matched_fund_details.append(entry)
    if matched_fund_details:
        context["matched_funds"] = matched_fund_details

    # Add stock lookup slices
    matched_stock_details: list[dict[str, Any]] = []
    for st_hit in matched_stocks:
        search_q = st_hit["isin"] or st_hit["instrument_name"]
        sres = search_stock_exposure(
            holdings_df,
            port_res["fund_weights"],
            port_res["current_value"],
            search_q,
            fund_names=fund_names,
        )
        if sres["match_count"] > 0:
            top_row = sres["stock_matches"].iloc[0]
            extra_entities.extend(
                [str(top_row["instrument_name"]), str(top_row["isin"]), str(top_row["industry"])]
            )
            bd_list = [
                {
                    "fund_id": str(r["fund_id"]),
                    "scheme_name": str(r["scheme_name"]),
                    "weight_in_fund_pct": round(float(r["weight_in_fund"]) * 100.0, 2),
                    "portfolio_exposure_pct": round(float(r["portfolio_exposure"]) * 100.0, 2),
                    "value_inr": round(float(r["value_inr"]), 2),
                }
                for _, r in sres["fund_breakdown"].iterrows()
            ]
            matched_stock_details.append(
                {
                    "isin": str(top_row["isin"]),
                    "instrument_name": str(top_row["instrument_name"]),
                    "industry": str(top_row["industry"]),
                    "market_cap": str(top_row["market_cap"]),
                    "exposure_pct": round(float(sres["total_exposure"]) * 100.0, 2),
                    "value_inr": round(float(sres["total_value_inr"]), 2),
                    "value_lakhs": round(float(sres["total_value_inr"]) / 1e5, 2),
                    "holding_fund_count": len(bd_list),
                    "holding_funds": bd_list,
                }
            )
    if matched_stock_details:
        context["matched_stocks"] = matched_stock_details

    # Add sector slices
    sec_df = exposure_res.get("sector_exposure", pd.DataFrame())
    eq_df = exposure_res.get("equity_exposure", pd.DataFrame())
    matched_sector_details: list[dict[str, Any]] = []
    for sec in matched_sectors:
        extra_entities.append(sec)
        srow = sec_df[sec_df["industry"] == sec].iloc[0]
        top_in_sec = (
            eq_df[eq_df["industry"] == sec]
            .head(5)[["instrument_name", "exposure", "value_inr"]]
            .to_dict("records")
        )
        for t in top_in_sec:
            extra_entities.append(str(t["instrument_name"]))
        matched_sector_details.append(
            {
                "industry": sec,
                "exposure_pct": round(float(srow["exposure"]) * 100.0, 2),
                "equity_share_pct": round(float(srow["equity_share"]) * 100.0, 2),
                "value_inr": round(float(srow["value_inr"]), 2),
                "value_lakhs": round(float(srow["value_inr"]) / 1e5, 2),
                "top_stocks": [
                    {
                        "instrument_name": str(t["instrument_name"]),
                        "exposure_pct": round(float(t["exposure"]) * 100.0, 2),
                        "value_inr": round(float(t["value_inr"]), 2),
                    }
                    for t in top_in_sec
                ],
            }
        )
    if matched_sector_details:
        context["matched_sectors"] = matched_sector_details

    # Pairwise overlap slice if 2+ funds mentioned
    overlap_pair_detail: dict[str, Any] | None = None
    if len(matched_funds) >= 2:
        fa, fb = matched_funds[0], matched_funds[1]
        ov_val = compute_pairwise_overlap(holdings_df, fa, fb)
        common_df = get_common_stocks(holdings_df, fa, fb)
        overlap_pair_detail = {
            "fund_a": fund_names.get(fa, fa),
            "fund_b": fund_names.get(fb, fb),
            "overlap_pct": round(ov_val * 100.0, 2),
            "common_stock_count": int(len(common_df)),
            "top_common_stocks": [
                {
                    "instrument_name": str(r["instrument_name"]),
                    "overlap_pct": round(float(r["overlap_weight"]) * 100.0, 2),
                }
                for _, r in common_df.head(5).iterrows()
            ],
        }
        for cs in overlap_pair_detail["top_common_stocks"]:
            extra_entities.append(cs["instrument_name"])
        context["matched_overlap_pair"] = overlap_pair_detail

    # Stress-test slice if shock intent + % + matched stock/sector
    stress_detail: dict[str, Any] | None = None
    has_stress_words = any(
        w in q_lower for w in ("fall", "falls", "drop", "drops", "crash", "decline", "shock", "down")
    )
    pct_match = _PCT_IN_TEXT.search(q_clean)
    if has_stress_words and pct_match and (matched_stock_details or matched_sector_details):
        pct_num = float(pct_match.group(1))
        if 0.0 <= pct_num <= 100.0 and port_res.get("current_value", 0.0) > 0.0:
            if matched_stock_details:
                t_type = "stock"
                t_val = matched_stock_details[0]["isin"] or matched_stock_details[0]["instrument_name"]
            else:
                t_type = "sector"
                t_val = matched_sector_details[0]["industry"]
            s_out = compute_stress_test(
                holdings_df,
                port_res["fund_weights"],
                port_res["current_value"],
                target_type=t_type,
                target_value=t_val,
                fall_pct=pct_num / 100.0,
            )
            stress_detail = {
                "target_type": s_out["target_type"],
                "target_label": s_out["target_label"],
                "fall_pct": round(pct_num, 2),
                "target_exposure_pct": round(s_out["target_exposure"] * 100.0, 2),
                "target_value_inr": round(s_out["target_value_inr"], 2),
                "rupee_impact_inr": round(s_out["rupee_impact"], 2),
                "rupee_loss_inr": round(s_out["rupee_loss"], 2),
                "rupee_loss_lakhs": round(s_out["rupee_loss"] / 1e5, 2),
                "portfolio_impact_pct": round(s_out["portfolio_impact_pct"] * 100.0, 2),
                "post_stress_value_inr": round(s_out["post_stress_portfolio_value"], 2),
                "post_stress_value_lakhs": round(s_out["post_stress_portfolio_value"] / 1e5, 2),
                "assumption": STRESS_ASSUMPTION,
            }
            context["stress_test"] = stress_detail

    # What-if exclusion slice if exclude intent + subset of funds
    what_if_detail: dict[str, Any] | None = None
    has_exclude_words = any(
        w in q_lower for w in ("exclude", "excluding", "remove", "without", "drop")
    )
    if has_exclude_words and matched_funds:
        fund_values = {
            fid: float(r["current_value"])
            for fid, r in port_res["per_fund"].items()
        }
        active_ids = [fid for fid, val in fund_values.items() if val > 0.0]
        excl = [fid for fid in matched_funds if fid in active_ids]
        if 0 < len(excl) < len(active_ids):
            wi = compute_what_if_exclusion(
                holdings_df, fund_values, excl, all_fund_ids=active_ids
            )
            what_if_detail = {
                "excluded_schemes": [fund_names.get(fid, fid) for fid in excl],
                "before_effective_stocks": round(wi["before"]["effective_stocks"], 1),
                "after_effective_stocks": round(wi["after"]["effective_stocks"], 1),
                "before_top_10_pct": round(wi["before"]["top_10_concentration"] * 100.0, 2),
                "after_top_10_pct": round(wi["after"]["top_10_concentration"] * 100.0, 2),
                "before_avg_overlap_pct": round(wi["before"]["avg_overlap"] * 100.0, 2),
                "after_avg_overlap_pct": round(wi["after"]["avg_overlap"] * 100.0, 2),
                "after_portfolio_value_lakhs": round(wi["after"]["portfolio_value"] / 1e5, 2),
                "disclosure": WHAT_IF_DISCLOSURE,
            }
            context["what_if"] = what_if_detail

    # Historical portfolio valuation on a requested date (e.g., "portfolio value on 2025-11-12")
    req_dt, dt_tokens = _extract_date_from_question(q_clean)
    if req_dt is not None and nav_by_fund:
        extra_entities.extend(dt_tokens)
        hv = compute_portfolio_value_on_date(port_res, nav_by_fund, req_dt)
        if hv["status"] == "ok":
            extra_entities.append(hv["effective_nav_date"])
            context["historical_valuation"] = {
                "status": "ok",
                "requested_date": hv["requested_date"],
                "effective_nav_date": hv["effective_nav_date"],
                "net_invested_inr": round(hv["net_invested"], 2),
                "net_invested_lakhs": round(hv["net_invested"] / 1e5, 2),
                "portfolio_value_inr": round(hv["portfolio_value"], 2),
                "portfolio_value_lakhs": round(hv["portfolio_value"] / 1e5, 2),
                "gain_inr": round(hv["gain"], 2),
                "gain_lakhs": round(hv["gain"] / 1e5, 2),
                "gain_pct": round((hv["gain"] / hv["net_invested"]) * 100.0, 2)
                if hv["net_invested"] > 0
                else 0.0,
                "xirr_pct": round(hv["xirr"] * 100.0, 2) if hv["xirr"] is not None else None,
            }
        else:
            context["historical_valuation"] = hv

    # Construct deterministic fact-grounded answer
    rule_answer = _build_deterministic_answer(
        q_lower,
        context=context,
        overlap_matrix=overlap_matrix,
        fund_names=fund_names,
    )
    return context, rule_answer, extra_entities


def _build_deterministic_answer(
    q_lower: str,
    *,
    context: dict[str, Any],
    overlap_matrix: pd.DataFrame,
    fund_names: dict[str, str],
) -> str:
    """Create a concise, accurate, rule-based answer strictly from `context`."""
    facts = context["facts"]
    meta = facts["metadata"]
    port = facts["portfolio"]
    exp = facts["exposure"]
    ov = facts["overlap"]
    perf = facts["performance_vs_benchmarks"]

    if _ADVICE_INTENT.search(q_lower):
        return (
            "InsideFund provides historical and look-through analytics only and does not give "
            "buy, sell, hold, or future return forecasts. Based on computed data as of "
            f"{meta['valuation_date']}, portfolio XIRR is {port['portfolio_xirr_pct']}% vs "
            f"{port['blended_benchmark_xirr_pct']}% blended benchmark, and {perf['funds_beating_3y_bench']} "
            f"of {perf['total_funds']} funds outperformed their 3-year Nifty TRI benchmark."
        )

    if "historical_valuation" in context:
        h = context["historical_valuation"]
        if h["status"] == "ok":
            xirr_part = (
                f" ({h['xirr_pct']}% XIRR through {h['effective_nav_date']})"
                if h.get("xirr_pct") is not None
                else ""
            )
            return (
                f"On {h['requested_date']} (using latest NAV on or before that date: "
                f"{h['effective_nav_date']}), portfolio value was "
                f"{_format_rupee_lakhs(h['portfolio_value_inr'])} (₹{h['portfolio_value_inr']:,.0f}) "
                f"on {_format_rupee_lakhs(h['net_invested_inr'])} net invested "
                f"(gain {_format_rupee_lakhs(h['gain_inr'])}, {h['gain_pct']}%{xirr_part})."
            )
        if h["status"] == "before_first_transaction":
            return (
                f"No holdings or transactions existed on {h['requested_date']}. "
                f"The first portfolio transaction date is {h['earliest_transaction_date']}."
            )
        if h["status"] == "after_latest_nav":
            return (
                f"Portfolio NAV data is only available through {h['latest_available_date']}, "
                f"so valuation cannot be computed for {h['requested_date']}."
            )

    if "stress_test" in context:
        s = context["stress_test"]
        return (
            f"If {s['target_label']} ({s['target_exposure_pct']}% of portfolio, "
            f"{_format_rupee_lakhs(s['target_value_inr'])}) falls by {s['fall_pct']}%, "
            f"the estimated portfolio impact is -{_format_rupee_lakhs(s['rupee_loss_inr'])} "
            f"({s['portfolio_impact_pct']}%), bringing portfolio value to "
            f"{_format_rupee_lakhs(s['post_stress_value_inr'])}. {s['assumption']}"
        )

    if "what_if" in context:
        w = context["what_if"]
        excl_str = ", ".join(w["excluded_schemes"])
        return (
            f"Excluding {excl_str} changes remaining portfolio value to ₹{w['after_portfolio_value_lakhs']:.2f} L: "
            f"effective stocks shift from {w['before_effective_stocks']} to {w['after_effective_stocks']}, "
            f"top-10 concentration moves from {w['before_top_10_pct']}% to {w['after_top_10_pct']}%, "
            f"and average pairwise overlap changes from {w['before_avg_overlap_pct']}% to {w['after_avg_overlap_pct']}%. "
            f"{w['disclosure']}"
        )

    if "matched_overlap_pair" in context:
        p = context["matched_overlap_pair"]
        top_cs = ", ".join(
            f"{c['instrument_name']} ({c['overlap_pct']}%)" for c in p["top_common_stocks"][:3]
        )
        extra = f" Top overlapping stocks: {top_cs}." if top_cs else ""
        return (
            f"{p['fund_a']} and {p['fund_b']} share {p['common_stock_count']} equity stocks "
            f"with a pairwise overlap of {p['overlap_pct']}% (holdings as of {meta['holdings_as_of_date']}).{extra}"
        )

    if "matched_stocks" in context:
        s = context["matched_stocks"][0]
        holders = ", ".join(
            f"{h['scheme_name']} ({h['portfolio_exposure_pct']}%)" for h in s["holding_funds"][:4]
        )
        return (
            f"{s['instrument_name']} ({s['isin'] or 'No ISIN'}, {s['market_cap']}) represents "
            f"{s['exposure_pct']}% of the portfolio ({_format_rupee_lakhs(s['value_inr'])}), "
            f"held across {s['holding_fund_count']} fund(s): {holders}. "
            f"(Holdings as of {meta['holdings_as_of_date']}.)"
        )

    if "matched_sectors" in context:
        sec = context["matched_sectors"][0]
        top_st = ", ".join(
            f"{t['instrument_name']} ({t['exposure_pct']}%)" for t in sec["top_stocks"][:3]
        )
        return (
            f"The {sec['industry']} sector accounts for {sec['exposure_pct']}% of total portfolio value "
            f"({_format_rupee_lakhs(sec['value_inr'])}, or {sec['equity_share_pct']}% of the equity sleeve). "
            f"Top holdings in this sector: {top_st}."
        )

    if "matched_funds" in context:
        f = context["matched_funds"][0]
        cagr_3y = f"{f['cagr_3y_pct']}%" if f["cagr_3y_pct"] is not None else "Not enough data"
        b_3y = f"{f['bench_3y_pct']}%" if f["bench_3y_pct"] is not None else "Not enough data"
        xirr_s = f"{f['xirr_pct']}%" if f["xirr_pct"] is not None else "N/A"
        return (
            f"{f['scheme_name']} holds {f['weight_pct']}% of the portfolio "
            f"(₹{f['current_value_lakhs']:.2f} L) with {xirr_s} SIP XIRR vs {f['bench_xirr_pct']}% benchmark XIRR. "
            f"Over 3 years, its CAGR is {cagr_3y} vs {b_3y} ({f['benchmark_name']}), "
            f"with {f['volatility_3y_pct']}% volatility and {f['max_drawdown_3y_pct']}% max drawdown."
        )

    if any(w in q_lower for w in ("overlap", "duplicate", "similar")):
        top_p = ov["top_5_pairs"][0] if ov["top_5_pairs"] else None
        if top_p:
            return (
                f"Average pairwise equity overlap across the portfolio is {ov['average_overlap_pct']}%. "
                f"The highest overlap is {top_p['overlap_pct']}% between {top_p['fund_a']} and {top_p['fund_b']}, "
                f"while the lowest pair is at {ov['lowest_overlap_pct']}%."
            )

    if any(w in q_lower for w in ("sector", "bank", "concentration", "effective", "stock", "market cap", "allocation")):
        top_stock = exp["top_5_stocks"][0] if exp["top_5_stocks"] else None
        top_sec = exp["top_5_sectors"][0] if exp["top_5_sectors"] else None
        mcap = exp["market_cap_pct"]
        parts = [
            f"Look-through covers {exp['unique_equity_stocks']} equity stocks with "
            f"{exp['effective_stocks']} effective stocks and {exp['top_10_concentration_pct']}% in the top 10 stocks."
        ]
        if top_stock:
            parts.append(
                f"Top holding is {top_stock['instrument_name']} at {top_stock['exposure_pct']}% "
                f"(₹{top_stock['value_lakhs']:.2f} L)."
            )
        if top_sec:
            parts.append(f"Largest sector is {top_sec['industry']} at {top_sec['exposure_pct']}%.")
        parts.append(
            f"Market cap mix: {mcap.get('Large Cap', 0.0)}% Large Cap, "
            f"{mcap.get('Mid Cap', 0.0)}% Mid Cap, {mcap.get('Small Cap', 0.0)}% Small Cap."
        )
        return " ".join(parts)

    if any(w in q_lower for w in ("xirr", "return", "cagr", "risk", "sharpe", "alpha", "beta", "drawdown", "perform")):
        best_3y = perf.get("best_3y_cagr_fund")
        extra = (
            f" Highest 3Y CAGR is {best_3y['scheme_name']} at {best_3y['cagr_3y_pct']}%."
            if best_3y
            else ""
        )
        return (
            f"On ₹{port['net_invested_lakhs']:.2f} L invested (worth ₹{port['current_value_lakhs']:.2f} L as of "
            f"{meta['valuation_date']}), portfolio XIRR is {port['portfolio_xirr_pct']}% vs "
            f"{port['blended_benchmark_xirr_pct']}% blended benchmark XIRR "
            f"({perf['funds_beating_3y_bench']} of {perf['total_funds']} funds beat 3Y benchmarks).{extra}"
        )

    # Check if user typed an unknown company query without any match
    return (
        f"As of {meta['valuation_date']} (holdings {meta['holdings_as_of_date']}), "
        f"portfolio value is ₹{port['current_value_lakhs']:.2f} L on ₹{port['net_invested_lakhs']:.2f} L invested "
        f"({port['portfolio_xirr_pct']}% XIRR vs {port['blended_benchmark_xirr_pct']}% blended benchmark), "
        f"spanning {exp['unique_equity_stocks']} equity stocks ({exp['effective_stocks']} effective stocks) "
        f"and {ov['average_overlap_pct']}% average fund overlap. "
        "Ask about a specific stock, sector, fund pair overlap, stress scenario (e.g. 'if Banks fall 20%'), or fund exclusion."
    )


def verify_chat_response(
    answer_text: str,
    context: dict[str, Any],
    extra_entities: list[str] | None = None,
) -> tuple[bool, str]:
    """Verify chat response is non-empty, advice-free, and every number exists in `context`."""
    cleaned_ans = str(answer_text or "").strip()
    if not cleaned_ans:
        return False, "empty response"
    if _BUY_SELL_PATTERN.search(cleaned_ans):
        return False, "response contains prohibited buy/sell advice language"

    stripped = _strip_known_dates_and_names(cleaned_ans, context["facts"])

    # Also strip question-specific entities (matched stocks, sectors, benchmarks, structural labels)
    entities = set(extra_entities or [])
    for f in context.get("matched_funds", []):
        entities.add(str(f.get("scheme_name", "")))
        entities.add(str(f.get("benchmark_name", "")))
    for s in context.get("matched_stocks", []):
        entities.add(str(s.get("instrument_name", "")))
        entities.add(str(s.get("isin", "")))
        entities.add(str(s.get("industry", "")))
    for sec in context.get("matched_sectors", []):
        entities.add(str(sec.get("industry", "")))
    hist = context.get("historical_valuation", {})
    hist_years: set[str] = set()
    for k in ("requested_date", "effective_nav_date", "earliest_transaction_date", "latest_available_date"):
        d_str = hist.get(k)
        if isinstance(d_str, str) and d_str:
            entities.add(d_str)
            try:
                ts = pd.Timestamp(d_str)
                hist_years.add(ts.strftime("%Y"))
                for fmt in ("%d %b %Y", "%d %B %Y", "%b %d, %Y", "%B %d, %Y", "%d-%m-%Y"):
                    entities.add(ts.strftime(fmt))
            except Exception:
                pass
    for ent in sorted({e for e in entities if e}, key=len, reverse=True):
        stripped = stripped.replace(ent, " ")
    for yr in hist_years:
        stripped = re.sub(rf"\b{re.escape(yr)}\b", " ", stripped)

    allowed = extract_allowed_numbers(context)
    for match in _NUMBER_PATTERN.finditer(stripped):
        token = match.group(0).replace(",", "")
        try:
            num = float(token)
        except ValueError:
            continue
        if not any(abs(num - target) <= 1e-4 for target in allowed):
            return False, f"ungrounded number {match.group(0)!r}"

    return True, "verified"


def build_chat_prompt(question: str, context: dict[str, Any]) -> str:
    """Create the prompt for Gemini to answer a portfolio Q&A strictly from `context`."""
    ctx_json = json.dumps(context, indent=2)
    return (
        "You are InsideFund's factual portfolio Q&A assistant.\n"
        "Answer the user's question concisely in 2-4 sentences using ONLY the numbers and facts in the JSON below.\n\n"
        "STRICT RULES:\n"
        "- Do NOT compute new metrics or invent any numbers. Every number in your answer must appear in the JSON.\n"
        "- Never recommend buying, selling, holding, exiting, or switching any fund or stock.\n"
        "- Include the assumption verbatim if a 'stress_test' or 'what_if' disclosure is present in the JSON.\n"
        "- If the JSON does not contain data to answer the question, state clearly what is missing.\n"
        "- Return JSON matching {\"answer\": \"...\"}.\n\n"
        f"USER QUESTION: {question}\n\n"
        f"COMPUTED CONTEXT JSON:\n{ctx_json}"
    )


def answer_portfolio_question(
    question: str,
    *,
    holdings_df: pd.DataFrame,
    port_res: dict[str, Any],
    exposure_res: dict[str, Any],
    overlap_matrix: pd.DataFrame,
    perf_by_fund: dict[str, dict[str, Any]],
    facts: dict[str, Any],
    fund_names: dict[str, str],
    fund_benchmarks: dict[str, str] | None = None,
    nav_by_fund: dict[str, pd.DataFrame] | None = None,
    api_key: str | None = None,
    model_name: str = "gemini-3.5-flash-lite",
    fallback_models: tuple[str, ...] | list[str] = DEFAULT_FALLBACK_MODELS,
    client: Any = None,
) -> dict[str, Any]:
    """Answer a user portfolio question strictly grounded in computed numbers with deterministic fallback."""
    if not question.strip():
        raise ValueError("Question cannot be empty")

    context, rule_answer, extra_entities = resolve_question_context(
        question,
        holdings_df=holdings_df,
        port_res=port_res,
        exposure_res=exposure_res,
        overlap_matrix=overlap_matrix,
        perf_by_fund=perf_by_fund,
        facts=facts,
        fund_names=fund_names,
        fund_benchmarks=fund_benchmarks,
        nav_by_fund=nav_by_fund,
    )

    # Never invoke Gemini on explicit buy/sell advice requests; answer deterministically with boundary
    if _ADVICE_INTENT.search(question):
        return {
            "source": "rule_based",
            "answer": rule_answer,
            "reason": "advice_guardrail",
            "context": context,
        }

    if not api_key and client is None:
        return {
            "source": "rule_based",
            "answer": rule_answer,
            "reason": "missing_api_key",
            "context": context,
        }

    used_model = model_name
    try:
        prompt = build_chat_prompt(question, context)
        raw_text, used_model = call_gemini_with_model_fallback(
            prompt,
            api_key=api_key,
            model_name=model_name,
            fallback_models=fallback_models,
            response_schema=_ChatAnswerPayload,
            client=client,
        )
        parsed = json.loads(raw_text)
        answer_text = str(parsed.get("answer", "")).strip()
    except Exception as exc:
        logger.warning("Gemini Q&A failed (%s); using rule-based answer.", exc)
        return {
            "source": "rule_based",
            "answer": rule_answer,
            "reason": f"api_error: {exc}",
            "context": context,
        }

    ok, reason = verify_chat_response(answer_text, context, extra_entities)
    if not ok:
        logger.warning("Gemini Q&A verification failed (%s); using rule-based answer.", reason)
        return {
            "source": "rule_based",
            "answer": rule_answer,
            "reason": f"verification_failed: {reason}",
            "context": context,
        }

    return {
        "source": "gemini",
        "model": used_model,
        "answer": answer_text,
        "reason": "verified",
        "context": context,
    }
