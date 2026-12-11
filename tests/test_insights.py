"""Unit tests for src/insights.py (no key, API error, invented numbers, advice ban, verified response)."""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import MagicMock

import pandas as pd

from src.insights import (
    build_facts_json,
    generate_ai_insights,
    verify_insights_response,
)


def _sample_facts() -> dict[str, Any]:
    port_res = {
        "net_invested": 3_600_000.0,
        "current_value": 4_051_461.18,
        "gain": 451_461.18,
        "portfolio_xirr": 0.081467,
        "blended_benchmark_xirr": 0.070673,
        "fund_summary": pd.DataFrame(
            [
                {"fund_id": "hdfc_fc", "xirr": 0.126161, "bench_xirr": 0.068419},
                {"fund_id": "sbi_elss", "xirr": 0.049319, "bench_xirr": 0.068419},
            ]
        ),
    }
    exp_res = {
        "total_equity_weight": 0.9508,
        "total_exposure": 1.0,
        "effective_stocks": 78.3,
        "top_10_concentration": 0.2584,
        "top_10_equity_concentration": 0.2718,
        "equity_exposure": pd.DataFrame(
            [
                {
                    "instrument_name": "HDFC Bank Ltd.",
                    "isin": "INE040A01034",
                    "exposure": 0.0565,
                    "value_inr": 228_917.05,
                    "contributing_fund_count": 8,
                }
            ]
        ),
        "sector_exposure": pd.DataFrame([{"industry": "Banks", "exposure": 0.205}]),
        "market_cap_exposure": pd.DataFrame(
            [{"market_cap": "Large Cap", "exposure": 0.525}, {"market_cap": "Mid Cap", "exposure": 0.208}]
        ),
        "asset_type_exposure": pd.DataFrame(
            [{"asset_type": "domestic_equity", "exposure": 0.941}, {"asset_type": "cash", "exposure": 0.035}]
        ),
    }
    ov_mat = pd.DataFrame(
        [[0.96, 0.6682], [0.6682, 1.0]],
        index=["icici_lc", "hdfc_n50"],
        columns=["icici_lc", "hdfc_n50"],
    )
    perf_by_fund = {
        "hdfc_fc": {
            "cagr": {
                "1y": {"fund": 0.11, "bench": 0.08},
                "3y": {"fund": 0.1590, "bench": 0.1050},
                "5y": {"fund": 0.18, "bench": 0.14},
            },
            "risk": {
                "volatility_fund": 0.1230,
                "beta": 0.80,
                "max_drawdown_fund": -0.14,
                "sharpe_fund": 0.84,
                "alpha": 0.0664,
            },
        }
    }
    return build_facts_json(
        port_res,
        exp_res,
        ov_mat,
        perf_by_fund,
        {"hdfc_fc": "HDFC Flexi Cap Fund", "sbi_elss": "SBI ELSS Tax Saver Fund", "icici_lc": "ICICI Pru Large Cap", "hdfc_n50": "HDFC Nifty 50"},
        holdings_as_of="2026-11-30",
        valuation_date="2026-12-09",
        rf_decimal=0.056,
        fund_benchmarks={"hdfc_fc": "Nifty 500 TRI"},
    )


def _template_fallback() -> list[str]:
    return [
        "Template finding 1: XIRR 8.15% vs 7.07%.",
        "Template finding 2: Best fund 12.62%.",
        "Template finding 3: Effective stocks 78.3.",
        "Template finding 4: Large Cap 52.5%.",
        "Template finding 5: Top overlap 66.82%.",
    ]


def test_insights_falls_back_when_no_api_key() -> None:
    facts = _sample_facts()
    fallback = _template_fallback()
    res = generate_ai_insights(facts, fallback, api_key=None)
    assert res["source"] == "template"
    assert res["reason"] == "missing_api_key"
    assert res["findings"] == fallback


def test_insights_falls_back_on_api_error() -> None:
    facts = _sample_facts()
    fallback = _template_fallback()
    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = RuntimeError("429 quota exceeded")

    res = generate_ai_insights(facts, fallback, api_key="dummy-key", client=mock_client)
    assert res["source"] == "template"
    assert "api_error" in res["reason"]
    assert res["findings"] == fallback


def test_insights_rejects_invented_number_and_falls_back() -> None:
    facts = _sample_facts()
    fallback = _template_fallback()
    invented_payload = {
        "findings": [
            "Portfolio invested ₹36.00 L and reached ₹40.51 L with an 8.15% XIRR vs 7.07% benchmark.",
            "HDFC Flexi Cap Fund led with 12.62% XIRR while SBI ELSS lagged at 4.93%.",
            "Top 10 stocks represent 25.84% of the portfolio with 78.3 effective stocks.",
            "Large Cap exposure is 52.5% and cash sits at 3.5%.",
            "Highest overlap is 99.99% between ICICI Pru Large Cap and HDFC Nifty 50.",  # 99.99 is invented!
        ]
    }
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = MagicMock(text=json.dumps(invented_payload))

    res = generate_ai_insights(facts, fallback, api_key="dummy-key", client=mock_client)
    assert res["source"] == "template"
    assert "verification_failed" in res["reason"]
    assert "99.99" in res["reason"]
    assert res["findings"] == fallback


def test_insights_rejects_buy_sell_advice_and_accepts_grounded_response() -> None:
    facts = _sample_facts()
    fallback = _template_fallback()

    advice_findings = [
        "Portfolio XIRR is 8.15% vs 7.07% benchmark.",
        "You should buy more HDFC Flexi Cap Fund after its 12.62% XIRR.",
        "Effective stocks are 78.3 with 25.84% top-10 concentration.",
        "Large Cap exposure is 52.5%.",
        "Overlap is 66.82% between ICICI Pru Large Cap and HDFC Nifty 50.",
    ]
    ok_adv, reason_adv = verify_insights_response(advice_findings, facts)
    assert not ok_adv
    assert "buy/sell advice" in reason_adv

    valid_payload = {
        "findings": [
            "As of 2026-12-09, net invested ₹36.00 L grew to ₹40.51 L, delivering 8.15% XIRR vs 7.07% blended benchmark.",
            "HDFC Flexi Cap Fund delivered 12.62% XIRR (vs Nifty 500 TRI) compared with 4.93% for SBI ELSS Tax Saver Fund.",
            "Top-10 concentration stands at 25.84% across 78.3 effective stocks, led by HDFC Bank Ltd. at 5.65%.",
            "Portfolio exposure is 52.5% Large Cap and 20.8% Mid Cap, with 3.5% in cash.",
            "ICICI Pru Large Cap and HDFC Nifty 50 show the highest pairwise equity overlap at 66.82%.",
        ]
    }
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = MagicMock(text=json.dumps(valid_payload))
    res = generate_ai_insights(facts, fallback, api_key="dummy-key", client=mock_client)
    assert res["source"] == "gemini"
    assert res["reason"] == "verified"
    assert res["findings"] == valid_payload["findings"]

