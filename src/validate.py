"""Validation rules and reporting for holdings, AMFI market cap, and TRI benchmarks."""

from __future__ import annotations

import re
from typing import Any

import pandas as pd

ISIN_PATTERN = re.compile(r"^[A-Z]{2}[A-Z0-9]{9}[0-9]$")
VALID_ASSET_TYPES = frozenset(
    {
        "domestic_equity",
        "foreign_equity",
        "debt",
        "cash",
        "reit_invit",
        "derivative",
        "other",
    }
)
BLANK_ISIN_ALLOWED_TYPES = frozenset({"cash", "derivative"})


class ValidationError(ValueError):
    """Raised when holdings or benchmark validation fails."""


def validate_asset_types(holdings_df: pd.DataFrame) -> None:
    """Ensure every row has a valid PRD asset_type."""
    if holdings_df.empty:
        raise ValidationError("Holdings DataFrame is empty")
    bad = holdings_df[~holdings_df["asset_type"].isin(VALID_ASSET_TYPES)]
    if not bad.empty:
        bad_vals = sorted(bad["asset_type"].astype(str).unique().tolist())
        raise ValidationError(f"Invalid asset_type values found: {bad_vals}")


def validate_isin_rules(holdings_df: pd.DataFrame) -> None:
    """Validate ISIN regex; blank ISINs are permitted only for cash and derivative rows."""
    for idx, row in holdings_df.iterrows():
        isin = "" if pd.isna(row["isin"]) else str(row["isin"]).strip()
        asset_type = str(row["asset_type"])
        fund_id = str(row["fund_id"])
        inst = str(row["instrument_name"])

        if isin == "":
            if asset_type not in BLANK_ISIN_ALLOWED_TYPES:
                raise ValidationError(
                    f"Fund {fund_id}: blank ISIN not allowed for asset_type={asset_type!r} "
                    f"(row {idx}, instrument={inst!r})"
                )
        elif not ISIN_PATTERN.match(isin):
            raise ValidationError(
                f"Fund {fund_id}: invalid ISIN {isin!r} for instrument={inst!r}"
            )


def validate_no_duplicate_isins(holdings_df: pd.DataFrame) -> None:
    """Ensure no duplicate non-blank ISIN exists within any single fund."""
    non_blank = holdings_df[holdings_df["isin"].fillna("").astype(str).str.strip() != ""]
    dups = non_blank[non_blank.duplicated(subset=["fund_id", "isin"], keep=False)]
    if not dups.empty:
        pairs = (
            dups[["fund_id", "isin"]]
            .drop_duplicates()
            .to_dict(orient="records")
        )
        raise ValidationError(f"Duplicate ISIN(s) within fund after aggregation: {pairs}")


def validate_fund_weight_totals(
    holdings_df: pd.DataFrame,
    *,
    min_weight: float = 0.99,
    max_weight: float = 1.01,
) -> dict[str, float]:
    """Check each fund's weight total lies within [0.99, 1.01] without rescaling."""
    totals: dict[str, float] = {}
    for fund_id, grp in holdings_df.groupby("fund_id", sort=False):
        total = float(grp["weight"].sum())
        totals[str(fund_id)] = total
        if not (min_weight <= total <= max_weight):
            raise ValidationError(
                f"Fund {fund_id}: total weight {total:.6f} ({total * 100:.2f}%) "
                f"is outside [{min_weight * 100:.0f}%, {max_weight * 100:.0f}%]"
            )
    return totals


def validate_common_month_end(holdings_df: pd.DataFrame) -> pd.Timestamp:
    """Verify all funds share one identical month-end as_of_date."""
    dates = pd.to_datetime(holdings_df["as_of_date"]).dt.normalize().unique()
    if len(dates) != 1:
        formatted = sorted(pd.Timestamp(d).strftime("%Y-%m-%d") for d in dates)
        raise ValidationError(
            f"All funds must share one month-end as_of_date; found: {formatted}"
        )
    as_of = pd.Timestamp(dates[0])
    if not as_of.is_month_end:
        raise ValidationError(
            f"Holdings as_of_date {as_of.strftime('%Y-%m-%d')} is not a calendar month-end"
        )
    return as_of


def validate_holdings(
    holdings_df: pd.DataFrame,
    *,
    expected_fund_ids: list[str] | None = None,
) -> pd.Timestamp:
    """Run all PRD Section 7 validations on clean holdings DataFrame."""
    validate_asset_types(holdings_df)
    validate_isin_rules(holdings_df)
    validate_no_duplicate_isins(holdings_df)
    validate_fund_weight_totals(holdings_df)
    as_of = validate_common_month_end(holdings_df)

    if expected_fund_ids is not None:
        present = set(holdings_df["fund_id"].astype(str).unique())
        missing = sorted(set(expected_fund_ids) - present)
        if missing:
            raise ValidationError(f"Missing expected fund(s) in holdings: {missing}")

    return as_of


def validate_tri_dataframe(
    tri_df: pd.DataFrame,
    benchmark_id: str,
    *,
    gap_threshold_days: int = 7,
) -> dict[str, Any]:
    """Verify benchmark CSV represents Total Returns Index with clean, gap-checked history."""
    if tri_df.empty:
        raise ValidationError(f"Benchmark {benchmark_id}: TRI DataFrame is empty")
    if "date" not in tri_df.columns or "tri" not in tri_df.columns:
        raise ValidationError(
            f"Benchmark {benchmark_id}: missing normalized 'date' or 'tri' column"
        )
    if tri_df["date"].isna().any():
        raise ValidationError(f"Benchmark {benchmark_id}: unparseable dates present")
    if tri_df["date"].duplicated().any():
        dup_dates = (
            tri_df.loc[tri_df["date"].duplicated(), "date"]
            .dt.strftime("%Y-%m-%d")
            .tolist()
        )
        raise ValidationError(
            f"Benchmark {benchmark_id}: duplicate dates found: {dup_dates[:5]}"
        )
    if (tri_df["tri"] <= 0).any() or tri_df["tri"].isna().any():
        raise ValidationError(
            f"Benchmark {benchmark_id}: non-positive or missing TRI values found"
        )

    ordered = tri_df.sort_values("date").reset_index(drop=True)
    diffs = ordered["date"].diff().dt.days.dropna()
    max_gap_days = int(diffs.max()) if not diffs.empty else 0
    flagged = diffs[diffs > gap_threshold_days]
    if not flagged.empty:
        gap_list = [
            (
                ordered["date"].iloc[idx - 1].strftime("%Y-%m-%d"),
                ordered["date"].iloc[idx].strftime("%Y-%m-%d"),
                int(diffs.loc[idx]),
            )
            for idx in flagged.index
        ]
        raise ValidationError(
            f"Benchmark {benchmark_id}: TRI history has gap(s) > {gap_threshold_days} days: {gap_list}"
        )

    return {
        "benchmark_id": benchmark_id,
        "rows": int(len(ordered)),
        "start_date": ordered["date"].iloc[0].strftime("%Y-%m-%d"),
        "end_date": ordered["date"].iloc[-1].strftime("%Y-%m-%d"),
        "max_gap_days": max_gap_days,
        "verified_tri": True,
    }


def build_fund_validation_report(
    holdings_df: pd.DataFrame,
    excluded_df: pd.DataFrame,
) -> list[dict[str, Any]]:
    """Build per-fund validation summary including asset weights, excluded rows, unclassified ISINs, and top 10."""
    report: list[dict[str, Any]] = []
    for fund_id, grp in holdings_df.groupby("fund_id", sort=False):
        fid = str(fund_id)
        as_of = pd.Timestamp(grp["as_of_date"].iloc[0]).strftime("%Y-%m-%d")
        asset_weights = {
            str(k): round(float(v), 6)
            for k, v in grp.groupby("asset_type")["weight"].sum().items()
        }

        fund_excl = (
            excluded_df[excluded_df["fund_id"] == fid]
            if not excluded_df.empty
            else pd.DataFrame(columns=["reason"])
        )
        excl_by_reason = (
            fund_excl["reason"].value_counts().to_dict()
            if not fund_excl.empty
            else {}
        )

        unclassified = grp[
            (grp["asset_type"] == "domestic_equity")
            & (grp["market_cap"] == "Unclassified")
        ]
        unclassified_list = [
            {
                "isin": str(r["isin"]),
                "instrument_name": str(r["instrument_name"]),
                "weight": float(r["weight"]),
            }
            for _, r in unclassified.sort_values("weight", ascending=False).iterrows()
        ]

        top_10 = [
            {
                "isin": str(r["isin"]),
                "instrument_name": str(r["instrument_name"]),
                "asset_type": str(r["asset_type"]),
                "market_cap": str(r["market_cap"]),
                "weight": float(r["weight"]),
            }
            for _, r in grp.sort_values("weight", ascending=False).head(10).iterrows()
        ]

        report.append(
            {
                "fund_id": fid,
                "as_of_date": as_of,
                "row_count": int(len(grp)),
                "total_weight": float(grp["weight"].sum()),
                "weight_by_asset_type": asset_weights,
                "excluded_row_count": int(len(fund_excl)),
                "excluded_by_reason": excl_by_reason,
                "unclassified_count": len(unclassified_list),
                "unclassified_weight": float(unclassified["weight"].sum()),
                "unclassified_isins": unclassified_list,
                "top_10_holdings": top_10,
            }
        )
    return report

