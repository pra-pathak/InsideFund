"""Look-through portfolio exposure calculations across stocks, sectors, market caps, and asset types."""

from __future__ import annotations

from typing import Any

import pandas as pd

EQUITY_ASSET_TYPES = frozenset({"domestic_equity", "foreign_equity"})


def compute_stock_exposure(
    holdings_df: pd.DataFrame,
    fund_weights: dict[str, float],
    total_portfolio_value: float = 0.0,
    *,
    equity_only: bool = False,
) -> pd.DataFrame:
    """Compute look-through exposure e_s = sum_f(w_f * h_fs) with rupee value and contributing funds."""
    if holdings_df.empty:
        raise ValueError("holdings_df cannot be empty")

    df = holdings_df.copy()
    if equity_only:
        df = df[df["asset_type"].isin(EQUITY_ASSET_TYPES)].copy()

    df["fund_weight"] = df["fund_id"].map(lambda fid: float(fund_weights.get(str(fid), 0.0)))
    df = df[df["fund_weight"] != 0.0].copy()
    if df.empty:
        return pd.DataFrame(
            columns=[
                "isin",
                "instrument_name",
                "industry",
                "asset_type",
                "market_cap",
                "exposure",
                "value_inr",
                "contributing_fund_count",
                "contributing_funds",
            ]
        )

    df["contrib"] = df["fund_weight"] * df["weight"].astype(float)
    df["isin_clean"] = df["isin"].fillna("").astype(str).str.strip()
    # Group ISIN rows by (isin, asset_type); blank-ISIN rows (cash/derivatives) by (instrument_name, asset_type)
    df["group_key"] = df.apply(
        lambda r: f"ISIN::{r['isin_clean']}::{r['asset_type']}"
        if r["isin_clean"] != ""
        else f"NAME::{r['instrument_name']}::{r['asset_type']}",
        axis=1,
    )

    rows: list[dict[str, Any]] = []
    for _, grp in df.groupby("group_key", sort=False):
        exp = float(grp["contrib"].sum())
        non_zero_funds = (
            grp.groupby("fund_id")["contrib"]
            .sum()
            .sort_values(ascending=False)
        )
        non_zero_funds = non_zero_funds[non_zero_funds != 0.0]
        fund_list = ", ".join(
            f"{fid} ({val * 100:.2f}%)" for fid, val in non_zero_funds.items()
        )
        rows.append(
            {
                "isin": str(grp["isin_clean"].iloc[0]),
                "instrument_name": str(grp["instrument_name"].iloc[0]),
                "industry": str(grp["industry"].fillna("").iloc[0]),
                "asset_type": str(grp["asset_type"].iloc[0]),
                "market_cap": str(grp["market_cap"].fillna("").iloc[0])
                if "market_cap" in grp.columns
                else "",
                "exposure": exp,
                "value_inr": exp * float(total_portfolio_value),
                "contributing_fund_count": int(len(non_zero_funds)),
                "contributing_funds": fund_list,
            }
        )

    out = (
        pd.DataFrame(rows)
        .sort_values("exposure", ascending=False)
        .reset_index(drop=True)
    )
    return out


def compute_effective_stocks(equity_exposure_df: pd.DataFrame) -> float:
    """Compute effective number of stocks 1 / sum(p_s^2) where p_s is normalized over equity only."""
    if equity_exposure_df.empty:
        return 0.0
    eq = equity_exposure_df[equity_exposure_df["asset_type"].isin(EQUITY_ASSET_TYPES)]
    weights = eq["exposure"].astype(float)
    total_eq = float(weights.sum())
    if total_eq <= 0.0:
        return 0.0
    p_s = weights / total_eq
    hhi = float((p_s ** 2).sum())
    return (1.0 / hhi) if hhi > 0.0 else 0.0


def compute_exposure_breakdown(
    holdings_df: pd.DataFrame,
    fund_weights: dict[str, float],
    total_portfolio_value: float = 0.0,
) -> dict[str, Any]:
    """Compute full look-through exposure tables: stock, sector, market cap, asset type, top-10, effective stocks."""
    all_exp = compute_stock_exposure(
        holdings_df, fund_weights, total_portfolio_value, equity_only=False
    )
    eq_exp = all_exp[all_exp["asset_type"].isin(EQUITY_ASSET_TYPES)].reset_index(drop=True)

    total_equity_weight = float(eq_exp["exposure"].sum()) if not eq_exp.empty else 0.0
    top_10_portfolio_weight = float(eq_exp.head(10)["exposure"].sum()) if not eq_exp.empty else 0.0
    top_10_equity_share = (
        top_10_portfolio_weight / total_equity_weight if total_equity_weight > 0.0 else 0.0
    )
    effective_stocks = compute_effective_stocks(eq_exp)

    # Sector exposure (over equity stocks, plus normalized equity share)
    if eq_exp.empty:
        sector_df = pd.DataFrame(columns=["industry", "exposure", "equity_share", "value_inr"])
    else:
        eq_tmp = eq_exp.copy()
        eq_tmp["industry"] = eq_tmp["industry"].replace("", "Unclassified / Other")
        sector_df = (
            eq_tmp.groupby("industry", as_index=False)["exposure"]
            .sum()
            .sort_values("exposure", ascending=False)
            .reset_index(drop=True)
        )
        sector_df["equity_share"] = (
            sector_df["exposure"] / total_equity_weight if total_equity_weight > 0 else 0.0
        )
        sector_df["value_inr"] = sector_df["exposure"] * float(total_portfolio_value)

    # Market cap exposure across portfolio (includes Non-Equity so sum ~ 100%)
    if all_exp.empty or "market_cap" not in all_exp.columns:
        mcap_df = pd.DataFrame(columns=["market_cap", "exposure", "value_inr"])
    else:
        mcap_df = (
            all_exp.groupby("market_cap", as_index=False)["exposure"]
            .sum()
            .sort_values("exposure", ascending=False)
            .reset_index(drop=True)
        )
        mcap_df["value_inr"] = mcap_df["exposure"] * float(total_portfolio_value)

    # Asset type exposure across entire portfolio (totals ~ 100%)
    if all_exp.empty:
        asset_df = pd.DataFrame(columns=["asset_type", "exposure", "value_inr"])
    else:
        asset_df = (
            all_exp.groupby("asset_type", as_index=False)["exposure"]
            .sum()
            .sort_values("exposure", ascending=False)
            .reset_index(drop=True)
        )
        asset_df["value_inr"] = asset_df["exposure"] * float(total_portfolio_value)

    return {
        "all_holdings_exposure": all_exp,
        "equity_exposure": eq_exp,
        "sector_exposure": sector_df,
        "market_cap_exposure": mcap_df,
        "asset_type_exposure": asset_df,
        "total_exposure": float(all_exp["exposure"].sum()) if not all_exp.empty else 0.0,
        "total_equity_weight": total_equity_weight,
        "top_10_concentration": top_10_portfolio_weight,
        "top_10_equity_concentration": top_10_equity_share,
        "effective_stocks": effective_stocks,
    }

