"""Unit tests for src/chat.py (grounded deterministic resolution, fallback, invented-number & advice rejection)."""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import MagicMock

import pandas as pd

from src.chat import answer_portfolio_question, verify_chat_response
from src.exposure import compute_exposure_breakdown
from src.insights import build_facts_json
from src.overlap import compute_overlap_matrix
from src.scenarios import STRESS_ASSUMPTION, WHAT_IF_DISCLOSURE


def _build_chat_fixtures() -> dict[str, Any]:
    holdings = pd.DataFrame(
        [
            {
                "fund_id": "A",
                "isin": "INE000000001",
                "instrument_name": "Alpha Tech Ltd",
                "industry": "IT",
                "asset_type": "domestic_equity",
                "market_cap": "Large Cap",
                "weight": 0.60,
            },
            {
                "fund_id": "A",
                "isin": "INE000000002",
                "instrument_name": "Beta Bank Ltd",
                "industry": "Banks",
                "asset_type": "domestic_equity",
                "market_cap": "Large Cap",
                "weight": 0.40,
            },
            {
                "fund_id": "B",
                "isin": "INE000000001",
                "instrument_name": "Alpha Tech Ltd",
                "industry": "IT",
                "asset_type": "domestic_equity",
                "market_cap": "Large Cap",
                "weight": 0.30,
            },
            {
                "fund_id": "B",
                "isin": "INE000000003",
                "instrument_name": "Gamma Bank Ltd",
                "industry": "Banks",
                "asset_type": "domestic_equity",
                "market_cap": "Mid Cap",
                "weight": 0.70,
            },
        ]
    )
    fund_names = {"A": "Fund Alpha", "B": "Fund Beta"}
    fund_benchmarks = {"A": "Nifty 100 TRI", "B": "Nifty 500 TRI"}
    port_res = {
        "net_invested": 900_000.0,
        "current_value": 1_000_000.0,
        "gain": 100_000.0,
        "portfolio_xirr": 0.10,
        "blended_benchmark_xirr": 0.08,
        "fund_weights": {"A": 0.50, "B": 0.50},
        "fund_summary": pd.DataFrame(
            [
                {
                    "fund_id": "A",
                    "net_invested": 450_000.0,
                    "current_value": 500_000.0,
                    "fund_weight": 0.50,
                    "xirr": 0.12,
                    "bench_xirr": 0.08,
                },
                {
                    "fund_id": "B",
                    "net_invested": 450_000.0,
                    "current_value": 500_000.0,
                    "fund_weight": 0.50,
                    "xirr": 0.08,
                    "bench_xirr": 0.08,
                },
            ]
        ),
        "per_fund": {
            "A": {"current_value": 500_000.0},
            "B": {"current_value": 500_000.0},
        },
    }
    exp_res = compute_exposure_breakdown(holdings, {"A": 0.50, "B": 0.50}, 1_000_000.0)
    ov_mat = compute_overlap_matrix(holdings, ["A", "B"])
    perf_by_fund = {
        "A": {
            "cagr": {
                "1y": {"fund": 0.11, "bench": 0.09},
                "3y": {"fund": 0.14, "bench": 0.10},
                "5y": {"fund": 0.16, "bench": 0.12},
            },
            "risk": {
                "volatility_fund": 0.12,
                "beta": 0.90,
                "max_drawdown_fund": -0.10,
                "sharpe_fund": None,
                "sortino_fund": None,
                "alpha": None,
            },
        },
        "B": {
            "cagr": {
                "1y": {"fund": 0.09, "bench": 0.08},
                "3y": {"fund": 0.11, "bench": 0.10},
                "5y": {"fund": 0.13, "bench": 0.12},
            },
            "risk": {
                "volatility_fund": 0.14,
                "beta": 1.00,
                "max_drawdown_fund": -0.14,
                "sharpe_fund": None,
                "sortino_fund": None,
                "alpha": None,
            },
        },
    }
    facts = build_facts_json(
        port_res,
        exp_res,
        ov_mat,
        perf_by_fund,
        fund_names,
        holdings_as_of="2026-11-30",
        valuation_date="2026-12-09",
        rf_decimal=None,
        fund_benchmarks=fund_benchmarks,
    )
    return {
        "holdings_df": holdings,
        "port_res": port_res,
        "exposure_res": exp_res,
        "overlap_matrix": ov_mat,
        "perf_by_fund": perf_by_fund,
        "facts": facts,
        "fund_names": fund_names,
        "fund_benchmarks": fund_benchmarks,
    }


def test_chat_rule_based_answers_stock_stress_whatif_and_overlap() -> None:
    fx = _build_chat_fixtures()

    # 1. Stock lookup question (no key)
    res_stock = answer_portfolio_question("What is my exposure to Alpha Tech?", **fx, api_key=None)
    assert res_stock["source"] == "rule_based"
    assert "45.0%" in res_stock["answer"]
    assert "4.50 L" in res_stock["answer"]
    assert "Fund Alpha" in res_stock["answer"]

    # 2. Stress test question -> -20% of ₹5,50,000 Banks = -₹1,10,000 (-1.10 L, -11.0%)
    res_stress = answer_portfolio_question("What happens if Banks fall 20%?", **fx, api_key=None)
    assert res_stress["source"] == "rule_based"
    assert "1.10 L" in res_stress["answer"]
    assert STRESS_ASSUMPTION in res_stress["answer"]

    # 3. What-if exclusion question
    res_wi = answer_portfolio_question("What if I exclude Fund Beta?", **fx, api_key=None)
    assert res_wi["source"] == "rule_based"
    assert WHAT_IF_DISCLOSURE in res_wi["answer"]
    assert "2.7" in res_wi["answer"]
    assert "1.9" in res_wi["answer"]

    # 4. Pairwise overlap question
    res_ov = answer_portfolio_question("What is the overlap between Fund Alpha and Fund Beta?", **fx, api_key=None)
    assert res_ov["source"] == "rule_based"
    assert "30.0%" in res_ov["answer"]


def test_chat_rejects_invented_numbers_and_buy_advice_then_falls_back() -> None:
    fx = _build_chat_fixtures()

    # Advice question must trigger guardrail before calling Gemini
    mock_client = MagicMock()
    res_adv = answer_portfolio_question("Should I buy more Fund Alpha?", **fx, api_key="k", client=mock_client)
    assert res_adv["source"] == "rule_based"
    assert res_adv["reason"] == "advice_guardrail"
    mock_client.models.generate_content.assert_not_called()

    # Gemini response inventing 99.99% must fail verifier and fall back deterministically
    mock_client.models.generate_content.return_value = MagicMock(
        text=json.dumps({"answer": "Portfolio XIRR is 99.99% across 2 funds."})
    )
    res_inv = answer_portfolio_question("What is my portfolio XIRR?", **fx, api_key="k", client=mock_client)
    assert res_inv["source"] == "rule_based"
    assert "verification_failed" in res_inv["reason"]
    assert "99.99" in res_inv["reason"]
    assert "10.0%" in res_inv["answer"]

    # API failure falls back safely
    mock_client.models.generate_content.side_effect = RuntimeError("timeout")
    res_err = answer_portfolio_question("What is my portfolio XIRR?", **fx, api_key="k", client=mock_client)
    assert res_err["source"] == "rule_based"
    assert "api_error" in res_err["reason"]


def test_chat_accepts_grounded_gemini_response() -> None:
    fx = _build_chat_fixtures()
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = MagicMock(
        text=json.dumps(
            {
                "answer": (
                    "As of 2026-12-09, Alpha Tech Ltd accounts for 45.0% of the portfolio "
                    "(₹4.50 L) across Fund Alpha (30.0%) and Fund Beta (15.0%)."
                )
            }
        )
    )
    res = answer_portfolio_question("What is my Alpha Tech exposure?", **fx, api_key="k", client=mock_client)
    assert res["source"] == "gemini"
    assert res["reason"] == "verified"
    assert "45.0%" in res["answer"]

    ok, _ = verify_chat_response(res["answer"], res["context"])
    assert ok


def test_chat_answers_historical_date_valuation() -> None:
    fx = _build_chat_fixtures()
    ledger_a = pd.DataFrame(
        [{"date": pd.Timestamp("2025-01-01"), "type": "buy", "amount": 10_000.0, "units_delta": 100.0, "cashflow": -10_000.0}]
    )
    fx["port_res"]["valuation_date"] = pd.Timestamp("2026-12-09")
    fx["port_res"]["per_fund"] = {"A": {"ledger": ledger_a}}
    nav_a = pd.DataFrame(
        [
            {"date": pd.Timestamp("2025-01-01"), "nav": 100.0},
            {"date": pd.Timestamp("2025-11-12"), "nav": 120.0},
            {"date": pd.Timestamp("2026-12-09"), "nav": 130.0},
        ]
    )

    res = answer_portfolio_question(
        "what is the portfolio value on 2025-11-12",
        **fx,
        nav_by_fund={"A": nav_a},
        api_key=None,
    )
    assert res["source"] == "rule_based"
    assert "2025-11-12" in res["answer"]
    assert "12,000" in res["answer"]

    ok, reason = verify_chat_response(
        "On 2025-11-12, your portfolio value was ₹12,000 on ₹10,000 net invested.",
        res["context"],
    )
    assert ok, reason
