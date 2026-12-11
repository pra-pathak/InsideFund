"""Formatting, data-loading, upload-parsing, and deterministic finding helpers for app.py."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import pandas as pd

from src.cashflows import parse_transaction_csv
from src.nav import FundConfig, load_app_config, load_fund_configs
from src.overlap import rank_similar_pairs
from src.validate import build_fund_validation_report, validate_tri_dataframe


def _indian_comma_int(n: int) -> str:
    """Format a non-negative integer using the Indian 2,2,3 digit grouping."""
    s = str(abs(n))
    if len(s) <= 3:
        return s
    last3 = s[-3:]
    rest = s[:-3]
    groups: list[str] = []
    while len(rest) > 2:
        groups.append(rest[-2:])
        rest = rest[:-2]
    if rest:
        groups.append(rest)
    return ",".join(reversed(groups)) + "," + last3


def format_inr_exact(amount: float | None, *, decimals: int = 0) -> str:
    """Format an INR amount with Indian comma grouping (e.g. ₹40,51,461)."""
    if amount is None or pd.isna(amount):
        return "—"
    sign = "-" if amount < 0 else ""
    val = abs(float(amount))
    if decimals <= 0:
        return f"{sign}₹{_indian_comma_int(int(round(val)))}"
    scale = 10 ** decimals
    scaled = int(round(val * scale))
    whole, frac_num = divmod(scaled, scale)
    return f"{sign}₹{_indian_comma_int(whole)}.{frac_num:0{decimals}d}"


def format_inr(amount: float | None, *, compact: bool = True) -> str:
    """Format an INR amount in Cr/Lakh compact form or exact Indian commas."""
    if amount is None or pd.isna(amount):
        return "—"
    if not compact:
        return format_inr_exact(amount)
    sign = "-" if amount < 0 else ""
    val = abs(float(amount))
    if val >= 1e7:
        return f"{sign}₹{val / 1e7:,.2f} Cr"
    if val >= 1e5:
        return f"{sign}₹{val / 1e5:,.2f} L"
    return f"{sign}₹{_indian_comma_int(int(round(val)))}"


def format_pct(
    value: float | None,
    *,
    decimals: int = 2,
    na_label: str = "Not enough data",
) -> str:
    """Format a decimal ratio as a percentage string."""
    if value is None or pd.isna(value):
        return na_label
    return f"{float(value) * 100:.{decimals}f}%"


def format_ratio(
    value: float | None,
    *,
    decimals: int = 2,
    na_label: str = "Not enough data",
) -> str:
    """Format a scalar ratio or metric with fallback label."""
    if value is None or pd.isna(value):
        return na_label
    return f"{float(value):.{decimals}f}"


def load_workspace_data(
    *,
    funds_config_path: Path | str = Path("config/funds.yaml"),
    clean_dir: Path | str = Path("data/clean"),
) -> dict[str, Any]:
    """Load pre-ingested clean holdings, NAVs, TRI benchmarks, and validation reports."""
    clean_root = Path(clean_dir)
    holdings_path = clean_root / "holdings.csv"
    excluded_path = clean_root / "excluded_rows.csv"
    if not holdings_path.exists():
        raise FileNotFoundError(
            f"Clean holdings file not found at {holdings_path}. Run Phase 2 ingestion first."
        )

    app_cfg = load_app_config(funds_config_path)
    funds: list[FundConfig] = load_fund_configs(funds_config_path)

    holdings_df = pd.read_csv(holdings_path, parse_dates=["as_of_date"])
    holdings_df["isin"] = holdings_df["isin"].fillna("").astype(str)
    holdings_df["industry"] = holdings_df["industry"].fillna("").astype(str)

    excluded_df = (
        pd.read_csv(excluded_path)
        if excluded_path.exists()
        else pd.DataFrame(
            columns=["fund_id", "row_number", "instrument_name", "isin", "raw_weight", "reason"]
        )
    )

    nav_by_fund: dict[str, pd.DataFrame] = {}
    for fund in funds:
        nav_path = clean_root / "nav" / f"{fund.fund_id}.csv"
        if not nav_path.exists():
            raise FileNotFoundError(
                f"Cached NAV file missing for {fund.fund_id}: {nav_path}"
            )
        df_nav = pd.read_csv(nav_path, parse_dates=["date"])
        df_nav["date"] = df_nav["date"].dt.normalize()
        nav_by_fund[fund.fund_id] = df_nav.sort_values("date").reset_index(drop=True)

    tri_by_bench: dict[str, pd.DataFrame] = {}
    tri_reports: list[dict[str, Any]] = []
    for bid in sorted({f.benchmark_id for f in funds}):
        tri_path = clean_root / "tri" / f"{bid}.csv"
        if not tri_path.exists():
            raise FileNotFoundError(f"Clean TRI CSV missing for {bid}: {tri_path}")
        df_tri = pd.read_csv(tri_path, parse_dates=["date"])
        df_tri["date"] = df_tri["date"].dt.normalize()
        df_tri = df_tri.sort_values("date").reset_index(drop=True)
        tri_by_bench[bid] = df_tri
        tri_reports.append(validate_tri_dataframe(df_tri, bid))

    import yaml

    validation_report = build_fund_validation_report(holdings_df, excluded_df)
    holdings_as_of = pd.Timestamp(holdings_df["as_of_date"].iloc[0]).strftime("%Y-%m-%d")

    amfi_as_of = "Unknown"
    ing_path = Path(funds_config_path).parent / "ingestion.yaml"
    if ing_path.exists():
        with ing_path.open("r", encoding="utf-8") as fh:
            ing_cfg = yaml.safe_load(fh) or {}
        amfi_as_of = str(ing_cfg.get("amfi", {}).get("as_of_date") or amfi_as_of)

    return {
        "app_config": app_cfg,
        "funds": funds,
        "holdings_df": holdings_df,
        "excluded_df": excluded_df,
        "nav_by_fund": nav_by_fund,
        "tri_by_bench": tri_by_bench,
        "tri_reports": tri_reports,
        "validation_report": validation_report,
        "holdings_as_of": holdings_as_of,
        "amfi_as_of": amfi_as_of,
    }


def parse_uploaded_transactions_bytes(
    raw_bytes: bytes,
    valid_fund_ids: set[str],
) -> pd.DataFrame:
    """Decode and validate an uploaded transaction CSV; raise friendly ValueError on bad input."""
    if not raw_bytes or not raw_bytes.strip():
        raise ValueError("Uploaded CSV file is empty.")
    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("Unable to read uploaded file as UTF-8 CSV.") from exc

    try:
        raw_df = pd.read_csv(io.StringIO(text))
    except Exception as exc:
        raise ValueError(f"Could not parse CSV: {exc}") from exc

    if raw_df.empty:
        raise ValueError("Uploaded CSV contains headers but zero transaction rows.")

    return parse_transaction_csv(raw_df, valid_fund_ids=valid_fund_ids)


def generate_rule_based_findings(
    portfolio_res: dict[str, Any],
    exposure_res: dict[str, Any],
    overlap_matrix: pd.DataFrame,
    fund_names: dict[str, str],
) -> list[str]:
    """Produce 5 factual plain-English findings strictly from computed metrics."""
    findings: list[str] = []

    p_xirr = portfolio_res.get("portfolio_xirr")
    b_xirr = portfolio_res.get("blended_benchmark_xirr")
    invested = float(portfolio_res.get("net_invested", 0.0))
    current = float(portfolio_res.get("current_value", 0.0))
    if p_xirr is not None and b_xirr is not None:
        spread_bps = (p_xirr - b_xirr) * 100
        direction = "ahead of" if spread_bps >= 0 else "behind"
        findings.append(
            f"On {format_inr(invested)} net invested (worth {format_inr(current)}), "
            f"portfolio XIRR is {p_xirr * 100:.2f}%, {abs(spread_bps):.2f} percentage points "
            f"{direction} the blended category benchmark ({b_xirr * 100:.2f}%)."
        )

    summary_df = portfolio_res.get("fund_summary", pd.DataFrame())
    if not summary_df.empty and summary_df["xirr"].notna().any():
        valid = summary_df.dropna(subset=["xirr"])
        best = valid.sort_values("xirr", ascending=False).iloc[0]
        worst = valid.sort_values("xirr", ascending=True).iloc[0]
        findings.append(
            f"Top contributor by XIRR is {fund_names.get(best['fund_id'], best['fund_id'])} "
            f"({best['xirr'] * 100:.2f}%), while {fund_names.get(worst['fund_id'], worst['fund_id'])} "
            f"trailed at {worst['xirr'] * 100:.2f}%."
        )

    eq_df = exposure_res.get("equity_exposure", pd.DataFrame())
    n_eff = float(exposure_res.get("effective_stocks", 0.0))
    top10 = float(exposure_res.get("top_10_concentration", 0.0))
    if not eq_df.empty:
        top_stock = eq_df.iloc[0]
        findings.append(
            f"Look-through spans {len(eq_df)} equity stocks, yet effective diversification is "
            f"{n_eff:.1f} stocks; the top 10 stocks account for {top10 * 100:.2f}% of portfolio value "
            f"(led by {top_stock['instrument_name']} at {top_stock['exposure'] * 100:.2f}%)."
        )

    mcap_df = exposure_res.get("market_cap_exposure", pd.DataFrame())
    asset_df = exposure_res.get("asset_type_exposure", pd.DataFrame())
    if not mcap_df.empty and not asset_df.empty:
        mcap_map = dict(zip(mcap_df["market_cap"], mcap_df["exposure"]))
        cash_w = float(
            asset_df.loc[asset_df["asset_type"] == "cash", "exposure"].sum()
        )
        non_eq_w = float(
            asset_df.loc[
                ~asset_df["asset_type"].isin({"domestic_equity", "foreign_equity"}),
                "exposure",
            ].sum()
        )
        other_eq_w = float(mcap_map.get("Foreign", 0.0)) + float(mcap_map.get("Unclassified", 0.0))
        findings.append(
            f"Portfolio allocation is {mcap_map.get('Large Cap', 0.0) * 100:.1f}% Large Cap, "
            f"{mcap_map.get('Mid Cap', 0.0) * 100:.1f}% Mid Cap, "
            f"{mcap_map.get('Small Cap', 0.0) * 100:.1f}% Small Cap, "
            f"{other_eq_w * 100:.1f}% Foreign/Unclassified equity, and "
            f"{non_eq_w * 100:.1f}% non-equity ({cash_w * 100:.1f}% cash/TREPS)."
        )

    ranked = rank_similar_pairs(overlap_matrix)
    if not ranked.empty:
        top_pair = ranked.iloc[0]
        fa = fund_names.get(top_pair["fund_a"], top_pair["fund_a"])
        fb = fund_names.get(top_pair["fund_b"], top_pair["fund_b"])
        findings.append(
            f"Highest pairwise equity overlap is {top_pair['overlap'] * 100:.1f}% between "
            f"{fa} and {fb}."
        )

    return findings[:5]


def prepare_exposure_export_csv(exposure_df: pd.DataFrame) -> bytes:
    """Format the look-through exposure table for clean CSV download."""
    export = exposure_df.copy()
    export["exposure_pct"] = (export["exposure"].astype(float) * 100.0).round(4)
    export["value_inr"] = export["value_inr"].astype(float).round(2)
    cols = [
        "isin",
        "instrument_name",
        "industry",
        "asset_type",
        "market_cap",
        "value_inr",
        "exposure_pct",
        "contributing_fund_count",
        "contributing_funds",
    ]
    available = [c for c in cols if c in export.columns]
    return export[available].to_csv(index=False).encode("utf-8")

