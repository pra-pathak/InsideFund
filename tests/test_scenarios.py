"""Hand-checkable unit tests for src/scenarios.py (what-if exclusion, stress test, stock search)."""

from __future__ import annotations

import pandas as pd
import pytest

from src.scenarios import (
    STRESS_ASSUMPTION,
    WHAT_IF_DISCLOSURE,
    compute_portfolio_value_on_date,
    compute_stress_test,
    compute_what_if_exclusion,
    search_stock_exposure,
)


def _sample_holdings() -> pd.DataFrame:
    """Toy 3-fund portfolio with hand-checkable weights, overlap, and sectors.

    - Fund A: Stock X (Tech) 60%, Stock Y (Banks) 40%
    - Fund B: Stock X (Tech) 30%, Stock Z (Banks) 70%
    - Fund C: Stock Y (Banks) 50%, Stock W (Pharma) 50%
    """
    return pd.DataFrame(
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
            {
                "fund_id": "C",
                "isin": "INE000000002",
                "instrument_name": "Beta Bank Ltd",
                "industry": "Banks",
                "asset_type": "domestic_equity",
                "market_cap": "Large Cap",
                "weight": 0.50,
            },
            {
                "fund_id": "C",
                "isin": "INE000000004",
                "instrument_name": "Delta Pharma Ltd",
                "industry": "Pharma",
                "asset_type": "domestic_equity",
                "market_cap": "Mid Cap",
                "weight": 0.50,
            },
        ]
    )


def test_what_if_exclusion_hand_checkable() -> None:
    holdings = _sample_holdings()
    # A=500, B=500, C=0 -> exact 2-fund acceptance setup before excluding B
    res = compute_what_if_exclusion(
        holdings,
        fund_values={"A": 500.0, "B": 500.0},
        excluded_fund_ids=["B"],
    )
    assert res["disclosure"] == WHAT_IF_DISCLOSURE

    # Before: equal weights (0.50, 0.50), overlap 0.30, N_eff = 1/(0.45^2 + 0.20^2 + 0.35^2) = 1/0.365
    assert res["before"]["fund_count"] == 2
    assert res["before"]["portfolio_value"] == pytest.approx(1000.0)
    assert res["before"]["avg_overlap"] == pytest.approx(0.30)
    assert res["before"]["effective_stocks"] == pytest.approx(1.0 / 0.365, rel=1e-6)

    # After excluding B: only A remains at ₹500 -> weight A=1.0, B=0.0, N_eff = 1/(0.6^2 + 0.4^2) = 1/0.52
    assert res["after"]["fund_count"] == 1
    assert res["after"]["portfolio_value"] == pytest.approx(500.0)
    assert res["after"]["avg_overlap"] == pytest.approx(0.0)
    assert res["after"]["effective_stocks"] == pytest.approx(1.0 / 0.52, rel=1e-6)

    w_map = dict(zip(res["weights_comparison"]["fund_id"], res["weights_comparison"]["weight_after"]))
    assert w_map["A"] == pytest.approx(1.0)
    assert w_map["B"] == pytest.approx(0.0)

    # Sector mix: IT before = 0.5*0.6 + 0.5*0.3 = 0.45, after = 0.60; Banks before = 0.55, after = 0.40
    sec = res["sector_comparison"].set_index("industry")
    assert sec.loc["IT", "exposure_before"] == pytest.approx(0.45)
    assert sec.loc["IT", "exposure_after"] == pytest.approx(0.60)
    assert sec.loc["IT", "exposure_change"] == pytest.approx(0.15)
    assert sec.loc["Banks", "exposure_before"] == pytest.approx(0.55)
    assert sec.loc["Banks", "exposure_after"] == pytest.approx(0.40)

    # Multi-fund re-normalization: A=400, B=400, C=200; exclude B -> A=400/600=2/3, C=200/600=1/3
    res_3 = compute_what_if_exclusion(
        holdings,
        fund_values={"A": 400.0, "B": 400.0, "C": 200.0},
        excluded_fund_ids=["B"],
    )
    w3 = dict(zip(res_3["weights_comparison"]["fund_id"], res_3["weights_comparison"]["weight_after"]))
    assert w3["A"] == pytest.approx(2.0 / 3.0)
    assert w3["B"] == pytest.approx(0.0)
    assert w3["C"] == pytest.approx(1.0 / 3.0)
    # Only remaining pair is A vs C: common stock is Beta Bank min(0.40, 0.50) = 0.40
    assert res_3["after"]["avg_overlap"] == pytest.approx(0.40)
    assert res_3["after"]["max_overlap"] == pytest.approx(0.40)

    with pytest.raises(ValueError, match="At least one fund"):
        compute_what_if_exclusion(holdings, {"A": 500.0, "B": 500.0}, ["A", "B"])


def test_stress_test_stock_and_sector_hand_checkable() -> None:
    holdings = _sample_holdings()
    # Equal ₹5,00,000 in A and ₹5,00,000 in B -> ₹10,00,000 total
    # Alpha Tech (INE000000001): 0.45 * 10,00,000 = ₹4,50,000 (45%)
    # 20% fall -> impact = -₹90,000 (-9% of portfolio), post-stress = ₹9,10,000
    stock_res = compute_stress_test(
        holdings,
        fund_weights={"A": 0.5, "B": 0.5},
        total_portfolio_value=1_000_000.0,
        target_type="stock",
        target_value="INE000000001",
        fall_pct=0.20,
    )
    assert stock_res["assumption"] == STRESS_ASSUMPTION
    assert stock_res["target_value_inr"] == pytest.approx(450_000.0)
    assert stock_res["target_exposure"] == pytest.approx(0.45)
    assert stock_res["rupee_impact"] == pytest.approx(-90_000.0)
    assert stock_res["rupee_loss"] == pytest.approx(90_000.0)
    assert stock_res["portfolio_impact_pct"] == pytest.approx(-0.09)
    assert stock_res["post_stress_portfolio_value"] == pytest.approx(910_000.0)

    # Sector "Banks": 0.5*0.4 + 0.5*0.7 = 0.55 -> ₹5,50,000; 10% fall -> -₹55,000 (-5.5%)
    sec_res = compute_stress_test(
        holdings,
        fund_weights={"A": 0.5, "B": 0.5},
        total_portfolio_value=1_000_000.0,
        target_type="sector",
        target_value="Banks",
        fall_pct=0.10,
    )
    assert sec_res["target_value_inr"] == pytest.approx(550_000.0)
    assert sec_res["rupee_impact"] == pytest.approx(-55_000.0)
    assert sec_res["portfolio_impact_pct"] == pytest.approx(-0.055)
    assert sec_res["post_stress_portfolio_value"] == pytest.approx(945_000.0)
    assert len(sec_res["fund_contributions"]) == 2

    with pytest.raises(ValueError, match="between 0.0 and 1.0"):
        compute_stress_test(
            holdings, {"A": 0.5, "B": 0.5}, 1_000_000.0, target_type="sector", target_value="Banks", fall_pct=1.5
        )


def test_stock_search_exposure_hand_checkable() -> None:
    holdings = _sample_holdings()
    # A=0.5, B=0.5 on ₹1,000,000 -> Alpha Tech Ltd is 0.5*0.6 + 0.5*0.3 = 0.45 (₹4,50,000)
    res = search_stock_exposure(
        holdings,
        fund_weights={"A": 0.5, "B": 0.5, "C": 0.0},
        total_portfolio_value=1_000_000.0,
        query="Alpha Tech",
        fund_names={"A": "Fund Alpha", "B": "Fund Beta", "C": "Fund Gamma"},
    )
    assert res["match_count"] == 1
    assert res["total_exposure"] == pytest.approx(0.45)
    assert res["total_value_inr"] == pytest.approx(450_000.0)

    bd = res["fund_breakdown"].set_index("fund_id")
    assert list(bd.index) == ["A", "B"]
    assert bd.loc["A", "scheme_name"] == "Fund Alpha"
    assert bd.loc["A", "weight_in_fund"] == pytest.approx(0.60)
    assert bd.loc["A", "portfolio_exposure"] == pytest.approx(0.30)
    assert bd.loc["A", "value_inr"] == pytest.approx(300_000.0)
    assert bd.loc["B", "portfolio_exposure"] == pytest.approx(0.15)
    assert bd.loc["B", "value_inr"] == pytest.approx(150_000.0)

    # Multi-match query ("Bank") returns both Beta Bank and Gamma Bank totaling 55% / ₹5,50,000
    bank_res = search_stock_exposure(
        holdings,
        fund_weights={"A": 0.5, "B": 0.5},
        total_portfolio_value=1_000_000.0,
        query="Bank",
    )
    assert bank_res["match_count"] == 2
    assert bank_res["total_exposure"] == pytest.approx(0.55)
    assert bank_res["total_value_inr"] == pytest.approx(550_000.0)

    empty_res = search_stock_exposure(
        holdings, {"A": 0.5, "B": 0.5}, 1_000_000.0, query="Nonexistent"
    )
    assert empty_res["match_count"] == 0
    assert empty_res["total_value_inr"] == 0.0


def test_compute_portfolio_value_on_date_hand_checkable() -> None:
    # Fund A: buy ₹10,000 on 2025-01-01 @ NAV 100 (100 units), buy ₹10,000 on 2025-02-01 @ NAV 125 (80 units)
    ledger_a = pd.DataFrame(
        [
            {"date": pd.Timestamp("2025-01-01"), "type": "buy", "amount": 10_000.0, "units_delta": 100.0, "cashflow": -10_000.0},
            {"date": pd.Timestamp("2025-02-01"), "type": "buy", "amount": 10_000.0, "units_delta": 80.0, "cashflow": -10_000.0},
        ]
    )
    nav_a = pd.DataFrame(
        [
            {"date": pd.Timestamp("2025-01-01"), "nav": 100.0},
            {"date": pd.Timestamp("2025-01-15"), "nav": 110.0},
            {"date": pd.Timestamp("2025-02-01"), "nav": 125.0},
            {"date": pd.Timestamp("2025-03-01"), "nav": 150.0},
        ]
    )
    port_res = {
        "valuation_date": pd.Timestamp("2025-03-01"),
        "per_fund": {"A": {"ledger": ledger_a}},
    }

    # On 2025-01-20 (snaps back to 2025-01-15 NAV 110): 100 units -> ₹11,000 on ₹10,000 invested
    res = compute_portfolio_value_on_date(port_res, {"A": nav_a}, "2025-01-20")
    assert res["status"] == "ok"
    assert res["effective_nav_date"] == "2025-01-15"
    assert res["net_invested"] == pytest.approx(10_000.0)
    assert res["portfolio_value"] == pytest.approx(11_000.0)
    assert res["gain"] == pytest.approx(1_000.0)

    # Before first transaction
    early = compute_portfolio_value_on_date(port_res, {"A": nav_a}, "2024-12-01")
    assert early["status"] == "before_first_transaction"

    # After latest available date
    future = compute_portfolio_value_on_date(port_res, {"A": nav_a}, "2026-01-01")
    assert future["status"] == "after_latest_nav"

