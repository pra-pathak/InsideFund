"""Unit tests for src/nav.py."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pandas as pd
import pytest
import requests

from src.nav import (
    analyze_nav_gaps,
    build_nav_report,
    fetch_nav_payload,
    get_nav_history,
    load_fund_configs,
    parse_nav_dataframe,
    select_direct_growth_scheme,
)


def _mock_response(
    status_code: int = 200,
    json_data: Any = None,
    raise_exc: Exception | None = None,
) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    if raise_exc is not None:
        resp.raise_for_status.side_effect = raise_exc
    elif status_code >= 400:
        resp.raise_for_status.side_effect = requests.HTTPError(f"HTTP {status_code}")
    else:
        resp.raise_for_status.return_value = None
    resp.json.return_value = json_data
    return resp


def test_load_fund_configs_has_ten_unique_funds() -> None:
    funds = load_fund_configs(Path("config/funds.yaml"))
    assert len(funds) == 10
    assert len({f.fund_id for f in funds}) == 10
    assert len({f.amfi_code for f in funds}) == 10
    for f in funds:
        assert "direct" in f.amfi_scheme_name.lower()
        assert "growth" in f.amfi_scheme_name.lower()


def test_select_direct_growth_scheme_excludes_regular_and_idcw() -> None:
    candidates = [
        {"schemeCode": 100001, "schemeName": "ICICI Prudential Large Cap Fund - Regular Plan - Growth"},
        {"schemeCode": 100002, "schemeName": "ICICI Prudential Large Cap Fund - Direct Plan - IDCW"},
        {"schemeCode": 120596, "schemeName": "ICICI Prudential Large & Mid Cap Fund - Direct Plan - Growth"},
        {"schemeCode": 120586, "schemeName": "ICICI Prudential Large Cap Fund (erstwhile Bluechip Fund) - Direct Plan - Growth"},
    ]
    picked = select_direct_growth_scheme(candidates, "ICICI Prudential Large Cap Fund")
    assert picked["schemeCode"] == 120586


def test_select_direct_growth_scheme_raises_when_none_match() -> None:
    candidates = [
        {"schemeCode": 100001, "schemeName": "Sample Fund - Regular Plan - Growth"},
        {"schemeCode": 100002, "schemeName": "Sample Fund - Direct Plan - IDCW"},
    ]
    with pytest.raises(ValueError, match="No Direct Plan Growth"):
        select_direct_growth_scheme(candidates, "Sample Fund")


def test_fetch_nav_payload_retries_on_transient_503_then_succeeds() -> None:
    session = MagicMock(spec=requests.Session)
    ok_payload = {"status": "SUCCESS", "data": [{"date": "09-12-2026", "nav": "100.0"}]}
    session.get.side_effect = [
        _mock_response(status_code=503),
        requests.ConnectionError("temporary network glitch"),
        _mock_response(status_code=200, json_data=ok_payload),
    ]
    result = fetch_nav_payload(120586, session=session, max_retries=3, backoff_seconds=0.0)
    assert result == ok_payload
    assert session.get.call_count == 3


def test_fetch_nav_payload_raises_after_exhausting_retries() -> None:
    session = MagicMock(spec=requests.Session)
    session.get.return_value = _mock_response(status_code=500)
    with pytest.raises(RuntimeError, match="after 2 attempts"):
        fetch_nav_payload(120586, session=session, max_retries=2, backoff_seconds=0.0)


def test_parse_nav_dataframe_sorts_dedups_and_filters_bad_rows() -> None:
    payload = {
        "status": "SUCCESS",
        "data": [
            {"date": "03-01-2025", "nav": "105.5"},
            {"date": "01-01-2025", "nav": "100.0"},
            {"date": "02-01-2025", "nav": "0"},
            {"date": "bad-date", "nav": "101.0"},
            {"date": "01-01-2025", "nav": "100.25"},
        ],
    }
    df = parse_nav_dataframe(payload, fund_id="test_fund")
    assert list(df.columns) == ["fund_id", "date", "nav"]
    assert len(df) == 2
    assert df["date"].dt.strftime("%Y-%m-%d").tolist() == ["2025-01-01", "2025-01-03"]
    assert df["nav"].tolist() == [100.25, 105.5]


def test_parse_nav_dataframe_logs_dropped_count_dates_and_reasons(
    caplog: pytest.LogCaptureFixture,
) -> None:
    payload = {
        "status": "SUCCESS",
        "data": [
            {"date": "01-01-2025", "nav": "100.0"},
            {"date": "01-01-2025", "nav": "100.25"},
            {"date": "02-01-2025", "nav": "0"},
            {"date": "03-01-2025", "nav": "not-a-number"},
            {"date": "bad-date", "nav": "101.0"},
            {"date": "05-01-2025", "nav": "105.5"},
        ],
    }
    with caplog.at_level(logging.WARNING, logger="src.nav"):
        df = parse_nav_dataframe(payload, fund_id="test_fund")

    assert len(df) == 2
    assert len(caplog.records) == 1
    msg = caplog.records[0].getMessage()
    assert "dropped 4 NAV row(s)" in msg
    assert "2025-01-02 (non_positive_nav)" in msg
    assert "2025-01-03 (invalid_nav)" in msg
    assert "bad-date (invalid_date)" in msg
    assert "2025-01-01 (duplicate_date)" in msg


def test_get_nav_history_uses_cache_and_respects_force_refresh(tmp_path: Path) -> None:
    session = MagicMock(spec=requests.Session)
    payload_v1 = {
        "status": "SUCCESS",
        "data": [{"date": "01-01-2026", "nav": "50.0"}],
    }
    payload_v2 = {
        "status": "SUCCESS",
        "data": [
            {"date": "02-01-2026", "nav": "51.0"},
            {"date": "01-01-2026", "nav": "50.0"},
        ],
    }
    session.get.side_effect = [
        _mock_response(200, json_data=payload_v1),
        _mock_response(200, json_data=payload_v2),
    ]

    df1 = get_nav_history("sample", 999999, cache_dir=tmp_path, session=session, backoff_seconds=0.0)
    assert len(df1) == 1
    assert (tmp_path / "sample.csv").exists()
    assert session.get.call_count == 1

    # Second call should read from cache without hitting HTTP
    df_cached = get_nav_history("sample", 999999, cache_dir=tmp_path, session=session, backoff_seconds=0.0)
    assert len(df_cached) == 1
    assert session.get.call_count == 1

    # Force refresh hits HTTP again
    df2 = get_nav_history(
        "sample",
        999999,
        cache_dir=tmp_path,
        force_refresh=True,
        session=session,
        backoff_seconds=0.0,
    )
    assert len(df2) == 2
    assert session.get.call_count == 2


def test_analyze_nav_gaps_detects_missing_stretch() -> None:
    df = pd.DataFrame(
        {
            "fund_id": ["f1", "f1", "f1", "f1"],
            "date": pd.to_datetime(["2025-01-01", "2025-01-02", "2025-01-15", "2025-01-16"]),
            "nav": [10.0, 10.1, 10.5, 10.6],
        }
    )
    info = analyze_nav_gaps(df, "f1", amfi_code=12345, gap_threshold_days=7)
    assert info["max_gap_days"] == 13
    assert info["gaps_over_threshold"] == 1
    assert info["gap_details"] == [
        {"from_date": "2025-01-02", "to_date": "2025-01-15", "gap_days": 13}
    ]

    report = build_nav_report({"f1": df})
    assert len(report) == 1
    assert report.loc[0, "observations"] == 4

