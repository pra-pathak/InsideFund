"""Unit and integration tests for src/ingest.py and src/validate.py."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import openpyxl
import pandas as pd
import pytest

from src.ingest import (
    aggregate_duplicate_isins,
    classify_asset_type,
    ingest_tri_file,
    join_market_cap,
    parse_fund_holdings,
    resolve_scheme_sheet,
    run_ingestion,
)
from src.validate import (
    ValidationError,
    validate_common_month_end,
    validate_fund_weight_totals,
    validate_isin_rules,
    validate_no_duplicate_isins,
    validate_tri_dataframe,
)


def _create_mock_multi_scheme_workbook(path: Path) -> None:
    wb = openpyxl.Workbook()
    ws_idx = wb.active
    ws_idx.title = "Index"
    ws_idx.append(["Scheme Code", "Short Code", "Scheme Name"])
    ws_idx.append(["001", "OTHER", "Other Equity Fund"])
    ws_idx.append(["346", "SSCF", "SBI Smallcap Fund"])

    ws_other = wb.create_sheet("OTHER")
    ws_other.append(["Ignore"])

    ws_target = wb.create_sheet("SSCF")
    ws_target.append([None, None, "SBI Mutual Fund"])
    ws_target.append([None, None, "SCHEME NAME :", "SBI Smallcap Fund"])
    ws_target.append([None, None, "PORTFOLIO STATEMENT AS ON :", datetime(2026, 11, 30)])
    ws_target.append([None, None, "Name of the Instrument / Issuer", "ISIN", "Rating / Industry^", "Quantity", "Market value", "% to AUM"])
    ws_target.append([None, None, "EQUITY & EQUITY RELATED"])
    ws_target.append([None, None, "Equity Shares"])
    ws_target.append([None, "1", "Alpha Ltd.", "INE001A01036", "Banks", 100, 950.0, 95.0])
    ws_target.append([None, "2", "Unlisted Co", "INE122R01018", "Beverages", 10, 0.0, "#"])
    ws_target.append([None, None, "TREPS"])
    ws_target.append([None, "9", "TREPS", None, None, None, 50.0, 5.0])
    ws_target.append([None, None, "GRAND TOTAL (AUM)", None, None, None, 1000.0, 100.0])
    ws_target.append([None, None, "DERIVATIVES"])
    ws_target.append([None, "10", "Nifty Index Future", None, "Index", 100, 200.0, 20.0])
    wb.save(path)
    wb.close()


def test_resolve_scheme_sheet_by_name_not_position(tmp_path: Path) -> None:
    xlsx_path = tmp_path / "sbi_like.xlsx"
    _create_mock_multi_scheme_workbook(xlsx_path)

    wb = openpyxl.load_workbook(xlsx_path, read_only=True)
    amc_cfg = {"multi_scheme": True, "index_sheet": "Index", "index_sheet_col": 1, "index_name_col": 2}
    sheet = resolve_scheme_sheet(wb, ["SBI Smallcap Fund", "SBI Small Cap Fund"], amc_cfg, fund_id="sbi_sc")
    assert sheet == "SSCF"

    with pytest.raises(ValidationError, match="not found in Index"):
        resolve_scheme_sheet(wb, ["Nonexistent Fund"], amc_cfg, fund_id="bad")
    wb.close()


def test_parse_multi_scheme_percent_and_post_grand_total_exclusion(tmp_path: Path) -> None:
    xlsx_path = tmp_path / "sbi_like.xlsx"
    _create_mock_multi_scheme_workbook(xlsx_path)
    amc_cfg = {
        "multi_scheme": True,
        "index_sheet": "Index",
        "index_sheet_col": 1,
        "index_name_col": 2,
        "header_search_max_rows": 10,
        "grand_total_markers": ["grand total (aum)", "grand total"],
        "as_of_date_patterns": ["portfolio\\s+statement\\s+as\\s+on"],
    }
    df, excl = parse_fund_holdings(
        "sbi_sc", xlsx_path, amc_cfg, ["SBI Smallcap Fund"], {"$0.00%", "^", "#"}
    )
    assert len(df) == 3
    assert df["weight"].sum() == pytest.approx(1.0)
    assert df.loc[df["isin"] == "INE122R01018", "weight"].iloc[0] == 0.0
    reasons = [e["reason"] for e in excl]
    assert "grand_total_row" in reasons
    assert reasons.count("post_grand_total_disclosure") == 2


def test_hdfc_section_headers_in_isin_col_and_icici_inline_subtotals(tmp_path: Path) -> None:
    # Case 1: HDFC puts section header text in the ISIN column
    hdfc_path = tmp_path / "hdfc.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "HDFCEQ"
    ws.append(["HDFC Flexi Cap Fund"])
    ws.append(["Portfolio as on 30-Nov-2026"])
    ws.append([None, "ISIN", "Name Of the Instrument", "Industry+ /Rating", "Market/ Fair Value", "% to NAV"])
    ws.append([None, "EQUITY & EQUITY RELATED"])
    ws.append([None, "Equity"])
    ws.append(["|", "INE090A01021", "ICICI Bank Ltd.", "Banks", 980.0, 98.0])
    ws.append([None, "MONEY MARKET INSTRUMENTS"])
    ws.append(["", "", "TREPS - Tri-party Repo", "", 20.0, 2.0])
    ws.append([None, "Grand Total", None, None, 1000.0, 100.0])
    wb.save(hdfc_path)
    wb.close()

    hdfc_cfg = {
        "multi_scheme": False,
        "header_search_max_rows": 10,
        "grand_total_markers": ["grand total"],
        "as_of_date_patterns": ["portfolio\\s+as\\s+on\\s+([0-9]{1,2}-[A-Za-z]{3}-[0-9]{4})"],
    }
    df_h, excl_h = parse_fund_holdings("hdfc_fc", hdfc_path, hdfc_cfg, ["HDFC Flexi Cap Fund"], {"$0.00%", "^", "#"})
    assert df_h.loc[df_h["isin"] == "INE090A01021", "asset_type"].iloc[0] == "domestic_equity"
    assert df_h.loc[df_h["isin"] == "", "asset_type"].iloc[0] == "cash"
    assert df_h["weight"].sum() == pytest.approx(1.0)
    assert all(e["reason"] != "unparseable_weight" for e in excl_h)

    # Case 2: ICICI puts subtotal values on section header rows + '^' on covered call
    icici_path = tmp_path / "icici.xlsx"
    wb2 = openpyxl.Workbook()
    ws2 = wb2.active
    ws2.title = "BLUECHIP"
    ws2.append([None, "ICICI Prudential Large Cap Fund"])
    ws2.append([None, "Portfolio as on Nov 30,2026"])
    ws2.append([None, "Company/Issuer/Instrument Name", "ISIN", "Industry/Rating", "Exposure/Market Value(Rs.Lakh)", "% to Nav"])
    ws2.append([None, "Equity & Equity Related Instruments (Note -1)", "", "", 9600.0, 0.96])
    ws2.append([None, "ICICI Bank Ltd.", "INE090A01021", "Banks", 9600.0, 0.96])
    ws2.append([None, "Interglobe Aviation Ltd. (Covered Call) $$", None, "Transport", -1.0, "^"])
    ws2.append([None, "TREPS", "", "", 401.0, 0.0401])
    ws2.append([None, "Total Net Assets", "", "", 10000.0, 1.0])
    for row in ws2.iter_rows(min_row=4, max_row=8, min_col=6, max_col=6):
        if isinstance(row[0].value, float):
            row[0].number_format = "##0.00%"
    wb2.save(icici_path)
    wb2.close()

    icici_cfg = {
        "multi_scheme": False,
        "header_search_max_rows": 10,
        "grand_total_markers": ["total net assets", "grand total"],
        "as_of_date_patterns": ["portfolio\\s+as\\s+on\\s+([A-Za-z]{3,9}\\s+[0-9]{1,2},\\s*[0-9]{4})"],
    }
    df_i, excl_i = parse_fund_holdings("icici_lc", icici_path, icici_cfg, ["ICICI Prudential Large Cap Fund"], {"$0.00%", "^", "#"})
    assert len(df_i) == 3
    assert df_i.loc[df_i["asset_type"] == "derivative", "weight"].iloc[0] == pytest.approx(-0.0001)
    assert df_i["weight"].sum() == pytest.approx(1.0)
    assert any(e["reason"] == "section_header_with_subtotal" for e in excl_i)


def test_validation_rules_reject_bad_isin_weight_duplicates_and_dates() -> None:
    base = pd.DataFrame(
        [
            {
                "fund_id": "f1",
                "as_of_date": pd.Timestamp("2026-11-30"),
                "isin": "INE040A01034",
                "instrument_name": "HDFC Bank",
                "industry": "Banks",
                "asset_type": "domestic_equity",
                "weight": 0.95,
            },
            {
                "fund_id": "f1",
                "as_of_date": pd.Timestamp("2026-11-30"),
                "isin": "",
                "instrument_name": "TREPS",
                "industry": "",
                "asset_type": "cash",
                "weight": 0.05,
            },
        ]
    )
    validate_isin_rules(base)
    validate_no_duplicate_isins(base)
    validate_fund_weight_totals(base)
    validate_common_month_end(base)

    # Bad ISIN format
    bad_isin = base.copy()
    bad_isin.loc[0, "isin"] = "BADISIN"
    with pytest.raises(ValidationError, match="invalid ISIN"):
        validate_isin_rules(bad_isin)

    # Blank ISIN on equity
    blank_eq = base.copy()
    blank_eq.loc[0, "isin"] = ""
    with pytest.raises(ValidationError, match="blank ISIN not allowed"):
        validate_isin_rules(blank_eq)

    # Weight outside 99-101%
    bad_w = base.copy()
    bad_w.loc[0, "weight"] = 0.90
    with pytest.raises(ValidationError, match="outside"):
        validate_fund_weight_totals(bad_w)

    # Duplicate ISIN validation & aggregation
    dup_df = pd.concat([base, base.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValidationError, match="Duplicate ISIN"):
        validate_no_duplicate_isins(dup_df)
    agg = aggregate_duplicate_isins(dup_df)
    validate_no_duplicate_isins(agg)
    assert agg.loc[agg["isin"] == "INE040A01034", "weight"].iloc[0] == pytest.approx(1.90)

    # Mismatched month-ends across funds
    f2 = base.copy()
    f2["fund_id"] = "f2"
    f2["as_of_date"] = pd.Timestamp("2026-10-31")
    with pytest.raises(ValidationError, match="share one month-end"):
        validate_common_month_end(pd.concat([base, f2], ignore_index=True))

    # Non-month-end date
    non_me = base.copy()
    non_me["as_of_date"] = pd.Timestamp("2026-11-29")
    with pytest.raises(ValidationError, match="not a calendar month-end"):
        validate_common_month_end(non_me)


def test_join_market_cap_by_isin_only_no_name_guessing() -> None:
    amfi = pd.DataFrame(
        [
            {"isin": "INE040A01034", "amfi_company_name": "HDFC Bank Ltd.", "amfi_rank": 2, "market_cap": "Large Cap"},
            {"isin": "INE171A01029", "amfi_company_name": "Federal Bank Ltd.", "amfi_rank": 101, "market_cap": "Mid Cap"},
            {"isin": "INE0LEZ01016", "amfi_company_name": "Ather Energy Ltd.", "amfi_rank": 251, "market_cap": "Small Cap"},
        ]
    )
    holdings = pd.DataFrame(
        [
            {"fund_id": "f1", "as_of_date": pd.Timestamp("2026-11-30"), "isin": "INE040A01034", "instrument_name": "HDFC Bank", "industry": "Banks", "asset_type": "domestic_equity", "weight": 0.4},
            # Same company name as AMFI row, but different/unmatched ISIN -> MUST be Unclassified!
            {"fund_id": "f1", "as_of_date": pd.Timestamp("2026-11-30"), "isin": "INE999Z01099", "instrument_name": "HDFC Bank Ltd.", "industry": "Banks", "asset_type": "domestic_equity", "weight": 0.1},
            {"fund_id": "f1", "as_of_date": pd.Timestamp("2026-11-30"), "isin": "US02079K3059", "instrument_name": "Alphabet Inc A", "industry": "Tech", "asset_type": "foreign_equity", "weight": 0.3},
            {"fund_id": "f1", "as_of_date": pd.Timestamp("2026-11-30"), "isin": "", "instrument_name": "TREPS", "industry": "", "asset_type": "cash", "weight": 0.2},
        ]
    )
    joined = join_market_cap(holdings, amfi)
    assert joined.loc[0, "market_cap"] == "Large Cap"
    assert joined.loc[1, "market_cap"] == "Unclassified"
    assert joined.loc[2, "market_cap"] == "Foreign"
    assert joined.loc[3, "market_cap"] == "Non-Equity"


def test_tri_csv_rejects_price_only_index_and_large_gaps(tmp_path: Path) -> None:
    price_csv = tmp_path / "price_only.csv"
    price_csv.write_text("IndexName,Date,Close\nNIFTY 50,01 Jan 2025,24000\n", encoding="utf-8")
    tri_cfg = {"date_column": "Date", "value_column": "Total Returns Index", "date_formats": ["%d %b %Y"], "gap_threshold_days": 7}
    with pytest.raises(ValidationError, match="Total Returns Index"):
        ingest_tri_file(price_csv, "nifty_50", tri_cfg)

    gapped_df = pd.DataFrame(
        {
            "benchmark_id": ["nifty_50", "nifty_50"],
            "date": pd.to_datetime(["2025-01-01", "2025-01-20"]),
            "tri": [1000.0, 1020.0],
        }
    )
    with pytest.raises(ValidationError, match="gap"):
        validate_tri_dataframe(gapped_df, "nifty_50", gap_threshold_days=7)


def test_classify_asset_type_handles_real_edge_cases() -> None:
    assert classify_asset_type("Equity & Equity related", "Arbitrage", "Reliance Industries Ltd", "INE002A01018") == "domestic_equity"
    assert classify_asset_type("Equity & Equity related Foreign Investments", "(a) Listed", "Alphabet Inc A", "US02079K3059") == "foreign_equity"
    assert classify_asset_type("Equity & Equity related", "(b) Reits", "Embassy Office Parks REIT", "INE041025011") == "reit_invit"
    assert classify_asset_type("DEBT INSTRUMENTS", "Non-convertible Preference Shares", "TVS Holdings Ltd.", "INE105A04039") == "debt"
    assert classify_asset_type("Others", "Mutual Fund Units", "Parag Parikh Liquid Fund", "INF879O01068") == "other"
    assert classify_asset_type("Others", "Reverse Repo / TREPS", "TRP_011226", "") == "cash"
    assert classify_asset_type("Equity & Equity Related Instruments", "Listed", "Interglobe Aviation Ltd. (Covered Call) $$", "") == "derivative"


def test_real_raw_files_end_to_end_ingestion(tmp_path: Path) -> None:
    if not Path("data/raw/amfi_marketcap.xlsx").exists():
        pytest.skip("Raw files not present")
    res = run_ingestion(clean_dir=tmp_path)
    assert res["as_of_date"] == "2026-11-30"
    assert len(res["fund_report"]) == 10
    assert len(res["tri_reports"]) == 5
    for f in res["fund_report"]:
        assert 0.99 <= f["total_weight"] <= 1.01
    assert (tmp_path / "holdings.csv").exists()
    assert (tmp_path / "excluded_rows.csv").exists()

