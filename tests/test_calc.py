"""Tests for src/cashflows.py, src/exposure.py, src/overlap.py, and src/performance.py."""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import pytest

from src.cashflows import (
    build_sip_transactions,
    compute_xirr,
    evaluate_portfolio_cashflows,
    parse_transaction_csv,
    simulate_fund_cashflows,
)
from src.exposure import compute_effective_stocks, compute_exposure_breakdown
from src.nav import load_fund_configs
from src.overlap import (
    compute_overlap_matrix,
    compute_pairwise_overlap,
    get_common_stocks,
    rank_similar_pairs,
)
from src.performance import (
    align_fund_and_benchmark,
    compute_cagr,
    compute_fund_performance,
    compute_max_drawdown,
    compute_sharpe,
    compute_sortino,
)


def _make_holdings_ab() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"fund_id": "A", "isin": "INE001A01001", "instrument_name": "Stock X", "industry": "Banks", "asset_type": "domestic_equity", "market_cap": "Large Cap", "weight": 0.60},
            {"fund_id": "A", "isin": "INE002A01002", "instrument_name": "Stock Y", "industry": "IT", "asset_type": "domestic_equity", "market_cap": "Mid Cap", "weight": 0.40},
            {"fund_id": "B", "isin": "INE001A01001", "instrument_name": "Stock X", "industry": "Banks", "asset_type": "domestic_equity", "market_cap": "Large Cap", "weight": 0.30},
            {"fund_id": "B", "isin": "INE003A01003", "instrument_name": "Stock Z", "industry": "Pharma", "asset_type": "domestic_equity", "market_cap": "Small Cap", "weight": 0.70},
        ]
    )


def test_acceptance_exposure_overlap_effective_stocks() -> None:
    holdings = _make_holdings_ab()
    weights = {"A": 0.5, "B": 0.5}
    breakdown = compute_exposure_breakdown(holdings, weights, total_portfolio_value=100000.0)
    eq = breakdown["equity_exposure"].set_index("isin")["exposure"].to_dict()

    assert eq["INE001A01001"] == pytest.approx(0.45)
    assert eq["INE002A01002"] == pytest.approx(0.20)
    assert eq["INE003A01003"] == pytest.approx(0.35)
    assert breakdown["effective_stocks"] == pytest.approx(1.0 / (0.45**2 + 0.20**2 + 0.35**2))
    assert round(breakdown["effective_stocks"], 2) == 2.74
    assert breakdown["asset_type_exposure"]["exposure"].sum() == pytest.approx(1.0)

    overlap_ab = compute_pairwise_overlap(holdings, "A", "B")
    overlap_ba = compute_pairwise_overlap(holdings, "B", "A")
    assert overlap_ab == pytest.approx(0.30)
    assert overlap_ab == pytest.approx(overlap_ba)


def test_acceptance_xirr_ten_percent() -> None:
    rate = compute_xirr([("2025-01-01", -1000.0), ("2026-01-01", 1100.0)])
    assert rate == pytest.approx(0.10, rel=1e-9)


def test_overlap_symmetry_self_overlap_and_foreign_equity_inclusion() -> None:
    holdings = pd.DataFrame(
        [
            {"fund_id": "F1", "isin": "INE001A01001", "instrument_name": "Dom1", "industry": "Banks", "asset_type": "domestic_equity", "market_cap": "Large Cap", "weight": 0.70},
            {"fund_id": "F1", "isin": "US02079K3059", "instrument_name": "Alphabet", "industry": "Tech", "asset_type": "foreign_equity", "market_cap": "Foreign", "weight": 0.15},
            {"fund_id": "F1", "isin": "", "instrument_name": "TREPS", "industry": "", "asset_type": "cash", "market_cap": "Non-Equity", "weight": 0.10},
            {"fund_id": "F1", "isin": "INE041025011", "instrument_name": "Embassy REIT", "industry": "Realty", "asset_type": "reit_invit", "market_cap": "Non-Equity", "weight": 0.05},
            {"fund_id": "F2", "isin": "INE001A01001", "instrument_name": "Dom1", "industry": "Banks", "asset_type": "domestic_equity", "market_cap": "Large Cap", "weight": 0.50},
            {"fund_id": "F2", "isin": "US02079K3059", "instrument_name": "Alphabet", "industry": "Tech", "asset_type": "foreign_equity", "market_cap": "Foreign", "weight": 0.25},
            {"fund_id": "F2", "isin": "INE041025011", "instrument_name": "Embassy REIT", "industry": "Realty", "asset_type": "reit_invit", "market_cap": "Non-Equity", "weight": 0.25},
        ]
    )
    mat = compute_overlap_matrix(holdings)
    assert mat.loc["F1", "F2"] == pytest.approx(mat.loc["F2", "F1"])
    # Overlap = min(0.70, 0.50) + min(0.15, 0.25) = 0.65 (REIT & cash excluded)
    assert mat.loc["F1", "F2"] == pytest.approx(0.65)
    # Self-overlap equals total equity weight (domestic + foreign)
    assert mat.loc["F1", "F1"] == pytest.approx(0.85)
    assert mat.loc["F2", "F2"] == pytest.approx(0.75)

    common = get_common_stocks(holdings, "F1", "F2")
    assert set(common["isin"]) == {"INE001A01001", "US02079K3059"}
    ranked = rank_similar_pairs(mat)
    assert len(ranked) == 1
    assert ranked.loc[0, "overlap"] == pytest.approx(0.65)

    breakdown = compute_exposure_breakdown(holdings, {"F1": 0.5, "F2": 0.5}, 100000.0)
    assert breakdown["total_exposure"] == pytest.approx(1.0)
    # Effective stocks excludes REIT and cash: normalized Dom1=0.60/0.80=0.75, Alphabet=0.20/0.80=0.25
    assert breakdown["effective_stocks"] == pytest.approx(1.0 / (0.75**2 + 0.25**2))


def test_edge_case_sells_missing_dates_and_blended_benchmark() -> None:
    nav_df = pd.DataFrame(
        {
            "fund_id": ["f1"] * 4,
            "date": pd.to_datetime(["2025-01-02", "2025-07-02", "2026-01-02", "2026-01-05"]),
            "nav": [100.0, 120.0, 121.0, 125.0],
        }
    )
    tri_df = pd.DataFrame(
        {
            "benchmark_id": ["b1"] * 4,
            "date": pd.to_datetime(["2025-01-02", "2025-07-02", "2026-01-02", "2026-01-05"]),
            "tri": [1000.0, 1100.0, 1120.0, 1150.0],
        }
    )
    # Buy 1000 on 2025-01-01 (holiday -> snaps to 2025-01-02, 10 units), sell 600 on 2025-07-02 (5 units), value on 2026-01-05 (5 * 125 = 625)
    txns = pd.DataFrame(
        [
            {"fund_id": "f1", "date": pd.Timestamp("2025-01-01"), "amount": 1000.0, "type": "buy"},
            {"fund_id": "f1", "date": pd.Timestamp("2025-07-02"), "amount": 600.0, "type": "sell"},
        ]
    )
    res = simulate_fund_cashflows("f1", txns, nav_df, tri_df, pd.Timestamp("2026-01-05"))
    assert res["terminal_units"] == pytest.approx(5.0)
    assert res["current_value"] == pytest.approx(625.0)
    assert res["net_invested"] == pytest.approx(400.0)
    expected_xirr = compute_xirr(
        [("2025-01-02", -1000.0), ("2025-07-02", 600.0), ("2026-01-05", 625.0)]
    )
    assert res["xirr"] == pytest.approx(expected_xirr)

    # Overselling raises clear ValueError
    bad_txns = pd.DataFrame(
        [
            {"fund_id": "f1", "date": pd.Timestamp("2025-01-02"), "amount": 1000.0, "type": "buy"},
            {"fund_id": "f1", "date": pd.Timestamp("2025-07-02"), "amount": 5000.0, "type": "sell"},
        ]
    )
    with pytest.raises(ValueError, match="exceeds held units"):
        simulate_fund_cashflows("f1", bad_txns, nav_df, tri_df, pd.Timestamp("2026-01-05"))


def test_parse_transaction_csv_validation() -> None:
    good = pd.DataFrame(
        [{"fund_id": "icici_lc", "date": "2025-01-01", "amount": 5000, "type": "BUY"}]
    )
    parsed = parse_transaction_csv(good, valid_fund_ids={"icici_lc"})
    assert parsed.loc[0, "type"] == "buy"

    bad = pd.DataFrame([{"fund_id": "unknown", "date": "2025-01-01", "amount": 5000, "type": "buy"}])
    with pytest.raises(ValueError, match="unknown fund_id"):
        parse_transaction_csv(bad, valid_fund_ids={"icici_lc"})


def test_edge_case_short_history_zero_variance_and_weekend_alignment() -> None:
    # 1. Short history (~6 months): 1Y/3Y/5Y CAGR -> None, risk sufficient_data -> False
    short_dates = pd.bdate_range("2026-06-01", "2026-12-01")
    short_nav = pd.DataFrame({"date": short_dates, "nav": [100.0 + i * 0.1 for i in range(len(short_dates))]})
    short_tri = pd.DataFrame({"date": short_dates, "tri": [1000.0 + i * 0.5 for i in range(len(short_dates))]})
    perf_short = compute_fund_performance("short", short_nav, short_tri, rf=0.06, risk_window_years=3)
    assert perf_short["cagr"]["1y"]["fund"] is None
    assert perf_short["cagr"]["3y"]["fund"] is None
    assert perf_short["cagr"]["5y"]["fund"] is None
    assert perf_short["risk"]["sufficient_data"] is False
    assert perf_short["rolling_1y_df"].empty

    # 2. Zero variance (constant NAV & constant TRI over > 3 years)
    long_dates = pd.bdate_range("2022-01-03", "2026-12-01")
    flat_nav = pd.DataFrame({"date": long_dates, "nav": [100.0] * len(long_dates)})
    flat_tri = pd.DataFrame({"date": long_dates, "tri": [1000.0] * len(long_dates)})
    perf_flat = compute_fund_performance("flat", flat_nav, flat_tri, rf=0.06, risk_window_years=3)
    assert perf_flat["risk"]["sufficient_data"] is True
    assert perf_flat["risk"]["cagr_fund"] == pytest.approx(0.0)
    assert perf_flat["risk"]["volatility_fund"] == pytest.approx(0.0)
    assert perf_flat["risk"]["sharpe_fund"] is None
    assert perf_flat["risk"]["sortino_fund"] == pytest.approx(-math.sqrt(252.0))
    assert perf_flat["risk"]["beta"] is None
    assert perf_flat["risk"]["alpha"] is None
    assert perf_flat["risk"]["max_drawdown_fund"] == pytest.approx(0.0)

    perf_flat_zero_rf = compute_fund_performance("flat", flat_nav, flat_tri, rf=0.0, risk_window_years=3)
    assert perf_flat_zero_rf["risk"]["sortino_fund"] is None

    # 3. Weekend NAV row excluded on alignment (must NOT affect CAGR / drawdown / daily returns)
    nav_with_weekend = pd.DataFrame(
        {
            "date": pd.to_datetime(["2025-01-01", "2025-01-04", "2026-01-01"]),  # 2025-01-04 is Saturday
            "nav": [100.0, 50.0, 110.0],  # artificial dip on weekend row only
        }
    )
    tri_weekdays = pd.DataFrame(
        {
            "date": pd.to_datetime(["2025-01-01", "2026-01-01"]),
            "tri": [1000.0, 1120.0],
        }
    )
    aligned = align_fund_and_benchmark(nav_with_weekend, tri_weekdays)
    assert len(aligned) == 2
    assert compute_max_drawdown(aligned["nav"]) == pytest.approx(0.0)
    assert compute_cagr(aligned["nav"], aligned["date"]) == pytest.approx(1.1 ** (365.25 / 365.0) - 1.0)
    assert compute_sharpe(0.10, 0.06, 0.0) is None
    assert compute_sortino(0.10, 0.06, pd.Series([0.01, 0.02, 0.03])) is None


def test_real_portfolio_end_to_end_smoke() -> None:
    holdings_path = Path("data/clean/holdings.csv")
    if not holdings_path.exists():
        pytest.skip("Clean data not present")

    funds = load_fund_configs("config/funds.yaml")
    holdings_df = pd.read_csv(holdings_path, parse_dates=["as_of_date"])
    holdings_df["isin"] = holdings_df["isin"].fillna("")
    nav_by_fund = {
        f.fund_id: pd.read_csv(f"data/clean/nav/{f.fund_id}.csv", parse_dates=["date"])
        for f in funds
    }
    tri_by_bench = {
        bid: pd.read_csv(f"data/clean/tri/{bid}.csv", parse_dates=["date"])
        for bid in sorted({f.benchmark_id for f in funds})
    }
    f2b = {f.fund_id: f.benchmark_id for f in funds}

    txns, val_dt = build_sip_transactions(nav_by_fund, sip_amounts=10000.0, months=36)
    assert len(txns) == 360

    port = evaluate_portfolio_cashflows(txns, nav_by_fund, tri_by_bench, f2b, valuation_date=val_dt)
    assert port["net_invested"] == pytest.approx(3_600_000.0)
    assert port["current_value"] > 0
    assert port["portfolio_xirr"] is not None
    assert port["blended_benchmark_xirr"] is not None

    exp = compute_exposure_breakdown(holdings_df, port["fund_weights"], port["current_value"])
    assert exp["total_exposure"] == pytest.approx(1.0, abs=0.002)
    assert exp["asset_type_exposure"]["exposure"].sum() == pytest.approx(1.0, abs=0.002)

    ov = compute_overlap_matrix(holdings_df, [f.fund_id for f in funds])
    assert ov.shape == (10, 10)
    assert (ov - ov.T).abs().max().max() == pytest.approx(0.0)
    for f in funds:
        eq_w = holdings_df[
            (holdings_df["fund_id"] == f.fund_id)
            & (holdings_df["asset_type"].isin(["domestic_equity", "foreign_equity"]))
        ]["weight"].sum()
        assert ov.loc[f.fund_id, f.fund_id] == pytest.approx(eq_w)

