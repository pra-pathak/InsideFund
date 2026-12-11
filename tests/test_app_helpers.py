"""Unit tests for ui_helpers.py formatting, CSV upload parsing, and deterministic findings."""

from __future__ import annotations

import pandas as pd
import pytest

from ui_helpers import (
    format_inr,
    format_inr_exact,
    format_pct,
    generate_rule_based_findings,
    parse_uploaded_transactions_bytes,
    prepare_exposure_export_csv,
)


def test_indian_rupee_formatting() -> None:
    assert format_inr_exact(4051461.18) == "₹40,51,461"
    assert format_inr_exact(99.996, decimals=2) == "₹100.00"
    assert format_inr_exact(-99.996, decimals=2) == "-₹100.00"
    assert format_inr_exact(-123456.0) == "-₹1,23,456"
    assert format_inr(4051461.18) == "₹40.51 L"
    assert format_inr(12500000.0) == "₹1.25 Cr"
    assert format_inr(-9500.0) == "-₹9,500"
    assert format_pct(0.081467) == "8.15%"
    assert format_pct(None) == "Not enough data"


def test_parse_uploaded_transactions_bytes_handles_valid_and_bad_uploads() -> None:
    valid_csv = b"fund_id,date,amount,type\nicici_lc,2025-01-01,10000,buy\n"
    df = parse_uploaded_transactions_bytes(valid_csv, {"icici_lc"})
    assert len(df) == 1
    assert df.loc[0, "amount"] == 10000.0

    with pytest.raises(ValueError, match="empty"):
        parse_uploaded_transactions_bytes(b"   ", {"icici_lc"})

    with pytest.raises(ValueError, match="zero transaction rows"):
        parse_uploaded_transactions_bytes(b"fund_id,date,amount,type\n", {"icici_lc"})

    with pytest.raises(ValueError, match="missing required column"):
        parse_uploaded_transactions_bytes(b"fund_id,date,amount\nicici_lc,2025-01-01,100\n", {"icici_lc"})

    with pytest.raises(ValueError, match="unknown fund_id"):
        parse_uploaded_transactions_bytes(b"fund_id,date,amount,type\nbad,2025-01-01,100,buy\n", {"icici_lc"})


def test_prepare_exposure_export_csv_and_findings() -> None:
    eq_df = pd.DataFrame(
        [
            {
                "isin": "INE040A01034",
                "instrument_name": "HDFC Bank Ltd.",
                "industry": "Banks",
                "asset_type": "domestic_equity",
                "market_cap": "Large Cap",
                "value_inr": 228917.05,
                "exposure": 0.0565,
                "contributing_fund_count": 8,
                "contributing_funds": "hdfc_n50 (1.08%)",
            }
        ]
    )
    csv_bytes = prepare_exposure_export_csv(eq_df)
    text = csv_bytes.decode("utf-8")
    assert "exposure_pct" in text
    assert "INE040A01034" in text

    port_res = {
        "net_invested": 3600000.0,
        "current_value": 4051461.18,
        "portfolio_xirr": 0.0815,
        "blended_benchmark_xirr": 0.0707,
        "fund_summary": pd.DataFrame(
            [
                {"fund_id": "A", "xirr": 0.12},
                {"fund_id": "B", "xirr": 0.05},
            ]
        ),
    }
    exp_res = {
        "equity_exposure": eq_df,
        "effective_stocks": 45.2,
        "top_10_concentration": 0.30,
        "market_cap_exposure": pd.DataFrame(
            [
                {"market_cap": "Large Cap", "exposure": 0.60},
                {"market_cap": "Mid Cap", "exposure": 0.25},
                {"market_cap": "Small Cap", "exposure": 0.10},
            ]
        ),
        "asset_type_exposure": pd.DataFrame([{"asset_type": "cash", "exposure": 0.05}]),
    }
    ov_mat = pd.DataFrame([[0.9, 0.66], [0.66, 0.9]], index=["A", "B"], columns=["A", "B"])
    findings = generate_rule_based_findings(port_res, exp_res, ov_mat, {"A": "Fund A", "B": "Fund B"})
    assert len(findings) == 5
    assert "40.51 L" in findings[0]
    assert "5.0% non-equity" in findings[3]
    assert "66.0%" in findings[4]

