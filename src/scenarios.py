"""Pure scenario analysis (what-if exclusion, stress test) and stock search calculations."""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.cashflows import _lookup_price_on_or_before, compute_xirr
from src.exposure import compute_exposure_breakdown
from src.overlap import compute_overlap_matrix, rank_similar_pairs

WHAT_IF_DISCLOSURE = "Past returns are not a forecast and this is not a recommendation."
STRESS_ASSUMPTION = (
    "Assumes only the selected stock or sector falls by the chosen percentage "
    "while all other portfolio holdings remain unchanged (0% move)."
)


def _overlap_summary_for_funds(
    holdings_df: pd.DataFrame,
    fund_ids: list[str],
) -> dict[str, Any]:
    """Summarize average and peak pairwise equity overlap for a set of funds."""
    if len(fund_ids) < 2:
        return {
            "avg_overlap": 0.0,
            "max_overlap": 0.0,
            "top_overlap_pair": None,
        }
    mat = compute_overlap_matrix(holdings_df, fund_ids)
    ranked = rank_similar_pairs(mat)
    if ranked.empty:
        return {
            "avg_overlap": 0.0,
            "max_overlap": 0.0,
            "top_overlap_pair": None,
        }
    top_row = ranked.iloc[0]
    return {
        "avg_overlap": float(ranked["overlap"].mean()),
        "max_overlap": float(top_row["overlap"]),
        "top_overlap_pair": (str(top_row["fund_a"]), str(top_row["fund_b"])),
    }


def compute_what_if_exclusion(
    holdings_df: pd.DataFrame,
    fund_values: dict[str, float],
    excluded_fund_ids: set[str] | list[str] | tuple[str, ...],
    *,
    all_fund_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Recompute weights, overlap, concentration, effective stocks, and sector mix after excluding funds."""
    if holdings_df.empty:
        raise ValueError("holdings_df cannot be empty")
    if not fund_values:
        raise ValueError("fund_values cannot be empty")

    ordered_ids = list(all_fund_ids) if all_fund_ids is not None else list(fund_values.keys())
    known_ids = set(ordered_ids)
    excl_set = {str(fid) for fid in excluded_fund_ids}
    unknown = sorted(excl_set - known_ids)
    if unknown:
        raise ValueError(f"Unknown excluded fund_id(s): {unknown}")

    before_total = sum(float(fund_values.get(fid, 0.0)) for fid in ordered_ids)
    if before_total <= 0.0:
        raise ValueError("Total portfolio value before exclusion must be positive")

    remaining_ids = [fid for fid in ordered_ids if fid not in excl_set]
    after_total = sum(float(fund_values.get(fid, 0.0)) for fid in remaining_ids)
    if not remaining_ids or after_total <= 0.0:
        raise ValueError("At least one fund with positive value must remain in the portfolio")

    before_weights = {
        fid: float(fund_values.get(fid, 0.0)) / before_total for fid in ordered_ids
    }
    after_weights = {
        fid: (0.0 if fid in excl_set else float(fund_values.get(fid, 0.0)) / after_total)
        for fid in ordered_ids
    }

    before_exp = compute_exposure_breakdown(
        holdings_df, before_weights, total_portfolio_value=before_total
    )
    after_exp = compute_exposure_breakdown(
        holdings_df, after_weights, total_portfolio_value=after_total
    )

    before_active = [fid for fid in ordered_ids if before_weights[fid] > 0.0]
    after_active = [fid for fid in ordered_ids if after_weights[fid] > 0.0]
    before_ov_sum = _overlap_summary_for_funds(holdings_df, before_active)
    after_ov_sum = _overlap_summary_for_funds(holdings_df, after_active)

    weights_rows = [
        {
            "fund_id": fid,
            "status": "Excluded" if fid in excl_set else "Included",
            "value_before": float(fund_values.get(fid, 0.0)),
            "weight_before": before_weights[fid],
            "value_after": 0.0 if fid in excl_set else float(fund_values.get(fid, 0.0)),
            "weight_after": after_weights[fid],
            "weight_change": after_weights[fid] - before_weights[fid],
        }
        for fid in ordered_ids
    ]
    weights_df = pd.DataFrame(weights_rows)

    sec_before = before_exp["sector_exposure"][["industry", "exposure", "value_inr"]].rename(
        columns={"exposure": "exposure_before", "value_inr": "value_before"}
    )
    sec_after = after_exp["sector_exposure"][["industry", "exposure", "value_inr"]].rename(
        columns={"exposure": "exposure_after", "value_inr": "value_after"}
    )
    sector_cmp = sec_before.merge(sec_after, on="industry", how="outer").fillna(0.0)
    sector_cmp["exposure_change"] = (
        sector_cmp["exposure_after"] - sector_cmp["exposure_before"]
    )
    sector_cmp = sector_cmp.sort_values(
        ["exposure_after", "exposure_before"], ascending=False
    ).reset_index(drop=True)

    return {
        "excluded_fund_ids": sorted(excl_set),
        "remaining_fund_ids": after_active,
        "disclosure": WHAT_IF_DISCLOSURE,
        "before": {
            "fund_count": len(before_active),
            "portfolio_value": before_total,
            "total_equity_weight": before_exp["total_equity_weight"],
            "top_10_concentration": before_exp["top_10_concentration"],
            "top_10_equity_concentration": before_exp["top_10_equity_concentration"],
            "effective_stocks": before_exp["effective_stocks"],
            "unique_equity_stocks": len(before_exp["equity_exposure"]),
            **before_ov_sum,
        },
        "after": {
            "fund_count": len(after_active),
            "portfolio_value": after_total,
            "total_equity_weight": after_exp["total_equity_weight"],
            "top_10_concentration": after_exp["top_10_concentration"],
            "top_10_equity_concentration": after_exp["top_10_equity_concentration"],
            "effective_stocks": after_exp["effective_stocks"],
            "unique_equity_stocks": len(after_exp["equity_exposure"]),
            **after_ov_sum,
        },
        "weights_comparison": weights_df,
        "sector_comparison": sector_cmp,
        "after_exposure": after_exp,
        "after_overlap_matrix": compute_overlap_matrix(holdings_df, after_active),
    }


def compute_stress_test(
    holdings_df: pd.DataFrame,
    fund_weights: dict[str, float],
    total_portfolio_value: float,
    *,
    target_type: str,
    target_value: str,
    fall_pct: float,
) -> dict[str, Any]:
    """Estimate rupee and portfolio % loss if a chosen stock or sector falls while nothing else moves."""
    if total_portfolio_value <= 0.0:
        raise ValueError("total_portfolio_value must be positive")
    if fall_pct < 0.0 or fall_pct > 1.0:
        raise ValueError(f"fall_pct must be between 0.0 and 1.0 (decimal), got {fall_pct}")

    norm_type = target_type.strip().lower()
    target_clean = target_value.strip()
    if not target_clean:
        raise ValueError("target_value cannot be empty")

    exp_res = compute_exposure_breakdown(
        holdings_df, fund_weights, total_portfolio_value=total_portfolio_value
    )

    if norm_type == "stock":
        all_exp = exp_res["all_holdings_exposure"]
        isin_match = all_exp[all_exp["isin"].astype(str).str.upper() == target_clean.upper()]
        if not isin_match.empty:
            matched = isin_match.copy()
        else:
            name_match = all_exp[
                all_exp["instrument_name"].astype(str).str.strip().str.lower()
                == target_clean.lower()
            ]
            matched = name_match.copy()
        if matched.empty:
            raise ValueError(f"Stock {target_value!r} not found in held portfolio")
        display_label = str(matched.iloc[0]["instrument_name"])
    elif norm_type == "sector":
        eq_exp = exp_res["equity_exposure"].copy()
        eq_exp["industry_clean"] = eq_exp["industry"].replace("", "Unclassified / Other")
        matched = eq_exp[
            eq_exp["industry_clean"].astype(str).str.strip().str.lower()
            == target_clean.lower()
        ].copy()
        if matched.empty:
            raise ValueError(f"Sector {target_value!r} not found in held equity portfolio")
        display_label = str(matched.iloc[0]["industry_clean"])
    else:
        raise ValueError(f"target_type must be 'stock' or 'sector', got {target_type!r}")

    target_exposure = float(matched["exposure"].sum())
    target_value_inr = float(matched["value_inr"].sum())
    rupee_loss = target_value_inr * float(fall_pct)
    rupee_impact = -rupee_loss
    portfolio_impact_pct = -target_exposure * float(fall_pct)
    post_stress_value = float(total_portfolio_value) + rupee_impact

    matched["stressed_rupee_impact"] = -matched["value_inr"].astype(float) * float(fall_pct)

    # Fund-level transmission of the stress shock
    hdf = holdings_df.copy()
    hdf["fund_weight"] = hdf["fund_id"].map(lambda fid: float(fund_weights.get(str(fid), 0.0)))
    hdf = hdf[hdf["fund_weight"] != 0.0].copy()
    if norm_type == "stock":
        if matched["isin"].astype(str).str.strip().ne("").any():
            target_isins = set(matched["isin"].astype(str).str.strip())
            hdf_target = hdf[hdf["isin"].fillna("").astype(str).str.strip().isin(target_isins)].copy()
        else:
            target_names = set(matched["instrument_name"].astype(str).str.strip().str.lower())
            hdf_target = hdf[
                hdf["instrument_name"].astype(str).str.strip().str.lower().isin(target_names)
            ].copy()
    else:
        hdf["industry_clean"] = hdf["industry"].fillna("").astype(str).replace("", "Unclassified / Other")
        hdf_target = hdf[
            (hdf["asset_type"].isin({"domestic_equity", "foreign_equity"}))
            & (hdf["industry_clean"].str.strip().str.lower() == target_clean.lower())
        ].copy()

    hdf_target["portfolio_contrib"] = hdf_target["fund_weight"] * hdf_target["weight"].astype(float)
    fund_contrib = (
        hdf_target.groupby("fund_id", as_index=False)["portfolio_contrib"]
        .sum()
        .sort_values("portfolio_contrib", ascending=False)
        .reset_index(drop=True)
    )
    fund_contrib["target_value_inr"] = fund_contrib["portfolio_contrib"] * float(total_portfolio_value)
    fund_contrib["stressed_rupee_impact"] = -fund_contrib["target_value_inr"] * float(fall_pct)

    return {
        "target_type": norm_type,
        "target_label": display_label,
        "fall_pct": float(fall_pct),
        "target_exposure": target_exposure,
        "target_value_inr": target_value_inr,
        "rupee_loss": rupee_loss,
        "rupee_impact": rupee_impact,
        "portfolio_impact_pct": portfolio_impact_pct,
        "pre_stress_portfolio_value": float(total_portfolio_value),
        "post_stress_portfolio_value": post_stress_value,
        "assumption": STRESS_ASSUMPTION,
        "affected_holdings": matched.sort_values("exposure", ascending=False).reset_index(drop=True),
        "fund_contributions": fund_contrib,
    }


def search_stock_exposure(
    holdings_df: pd.DataFrame,
    fund_weights: dict[str, float],
    total_portfolio_value: float,
    query: str,
    *,
    fund_names: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Search held instruments by name or ISIN and return rupee exposure, portfolio %, and holding funds."""
    if holdings_df.empty:
        raise ValueError("holdings_df cannot be empty")

    q = query.strip().lower()
    if not q:
        return {
            "query": "",
            "match_count": 0,
            "total_exposure": 0.0,
            "total_value_inr": 0.0,
            "stock_matches": pd.DataFrame(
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
            ),
            "fund_breakdown": pd.DataFrame(
                columns=[
                    "isin",
                    "instrument_name",
                    "fund_id",
                    "scheme_name",
                    "fund_weight_in_portfolio",
                    "weight_in_fund",
                    "portfolio_exposure",
                    "value_inr",
                ]
            ),
        }

    exp_res = compute_exposure_breakdown(
        holdings_df, fund_weights, total_portfolio_value=total_portfolio_value
    )
    all_exp = exp_res["all_holdings_exposure"]
    mask = (
        all_exp["instrument_name"].astype(str).str.lower().str.contains(q, regex=False, na=False)
        | all_exp["isin"].astype(str).str.lower().str.contains(q, regex=False, na=False)
    )
    matched_stocks = all_exp[mask].sort_values("exposure", ascending=False).reset_index(drop=True)

    if matched_stocks.empty:
        return {
            "query": query.strip(),
            "match_count": 0,
            "total_exposure": 0.0,
            "total_value_inr": 0.0,
            "stock_matches": matched_stocks,
            "fund_breakdown": pd.DataFrame(
                columns=[
                    "isin",
                    "instrument_name",
                    "fund_id",
                    "scheme_name",
                    "fund_weight_in_portfolio",
                    "weight_in_fund",
                    "portfolio_exposure",
                    "value_inr",
                ]
            ),
        }

    # Build fund-by-fund rows matching these stocks
    hdf = holdings_df.copy()
    hdf["fund_weight"] = hdf["fund_id"].map(lambda fid: float(fund_weights.get(str(fid), 0.0)))
    hdf = hdf[hdf["fund_weight"] != 0.0].copy()
    hdf["isin_clean"] = hdf["isin"].fillna("").astype(str).str.strip()

    matched_isins = set(matched_stocks.loc[matched_stocks["isin"] != "", "isin"].astype(str))
    matched_blank_names = set(
        matched_stocks.loc[matched_stocks["isin"] == "", "instrument_name"].astype(str)
    )
    row_mask = (
        ((hdf["isin_clean"] != "") & hdf["isin_clean"].isin(matched_isins))
        | ((hdf["isin_clean"] == "") & hdf["instrument_name"].astype(str).isin(matched_blank_names))
    )
    sub = hdf[row_mask].copy()
    sub["portfolio_exposure"] = sub["fund_weight"] * sub["weight"].astype(float)
    sub["value_inr"] = sub["portfolio_exposure"] * float(total_portfolio_value)
    sub["scheme_name"] = sub["fund_id"].map(
        lambda fid: (fund_names or {}).get(str(fid), str(fid))
    )

    breakdown = (
        sub.rename(
            columns={
                "isin_clean": "isin_key",
                "fund_weight": "fund_weight_in_portfolio",
                "weight": "weight_in_fund",
            }
        )[
            [
                "isin_key",
                "instrument_name",
                "fund_id",
                "scheme_name",
                "fund_weight_in_portfolio",
                "weight_in_fund",
                "portfolio_exposure",
                "value_inr",
            ]
        ]
        .rename(columns={"isin_key": "isin"})
        .sort_values(["portfolio_exposure", "value_inr"], ascending=False)
        .reset_index(drop=True)
    )

    return {
        "query": query.strip(),
        "match_count": int(len(matched_stocks)),
        "total_exposure": float(matched_stocks["exposure"].sum()),
        "total_value_inr": float(matched_stocks["value_inr"].sum()),
        "stock_matches": matched_stocks,
        "fund_breakdown": breakdown,
    }


def compute_portfolio_value_on_date(
    port_res: dict[str, Any],
    nav_by_fund: dict[str, pd.DataFrame],
    target_date: pd.Timestamp | str,
) -> dict[str, Any]:
    """Compute exact portfolio invested amount, value, gain, and XIRR as of any historical date."""
    target_ts = pd.Timestamp(target_date).normalize()
    latest_val_dt = pd.Timestamp(port_res["valuation_date"]).normalize()

    per_fund_map = port_res.get("per_fund", {})
    if not per_fund_map:
        raise ValueError("port_res['per_fund'] cannot be empty")

    # Determine earliest trade date across held ledgers
    first_trade_dates: list[pd.Timestamp] = []
    for fdata in per_fund_map.values():
        ledger = fdata.get("ledger", pd.DataFrame())
        if isinstance(ledger, pd.DataFrame) and not ledger.empty:
            first_trade_dates.append(pd.Timestamp(ledger["date"].min()).normalize())

    earliest_tx = min(first_trade_dates) if first_trade_dates else None
    if target_ts > latest_val_dt:
        return {
            "status": "after_latest_nav",
            "requested_date": target_ts.strftime("%Y-%m-%d"),
            "latest_available_date": latest_val_dt.strftime("%Y-%m-%d"),
            "net_invested": 0.0,
            "portfolio_value": 0.0,
            "gain": 0.0,
            "xirr": None,
            "per_fund_rows": [],
        }

    if earliest_tx is not None and target_ts < earliest_tx:
        return {
            "status": "before_first_transaction",
            "requested_date": target_ts.strftime("%Y-%m-%d"),
            "earliest_transaction_date": earliest_tx.strftime("%Y-%m-%d"),
            "net_invested": 0.0,
            "portfolio_value": 0.0,
            "gain": 0.0,
            "xirr": None,
            "per_fund_rows": [],
        }

    total_bought = 0.0
    total_sold = 0.0
    total_value = 0.0
    all_cfs: list[tuple[pd.Timestamp, float]] = []
    nav_dates_used: list[pd.Timestamp] = []
    fund_rows: list[dict[str, Any]] = []

    for fid, fdata in per_fund_map.items():
        ledger = fdata.get("ledger", pd.DataFrame())
        if not isinstance(ledger, pd.DataFrame) or ledger.empty:
            continue
        nav_df = nav_by_fund.get(fid)
        if nav_df is None or nav_df.empty:
            continue

        ldates = pd.to_datetime(ledger["date"]).dt.normalize()
        sub = ledger[ldates <= target_ts]
        if sub.empty:
            continue

        units = float(sub["units_delta"].astype(float).sum())
        bought = float(sub.loc[sub["type"].astype(str).str.lower() == "buy", "amount"].sum())
        sold = float(sub.loc[sub["type"].astype(str).str.lower() == "sell", "amount"].sum())
        total_bought += bought
        total_sold += sold

        actual_nav_dt, nav_val = _lookup_price_on_or_before(
            nav_df, "nav", target_ts, f"Fund {fid}"
        )
        nav_dates_used.append(actual_nav_dt)
        val_inr = units * nav_val
        total_value += val_inr

        for d, cf in zip(sub["date"], sub["cashflow"]):
            all_cfs.append((pd.Timestamp(d).normalize(), float(cf)))
        if val_inr > 0:
            all_cfs.append((actual_nav_dt, val_inr))

        fund_rows.append(
            {
                "fund_id": fid,
                "nav_date": actual_nav_dt.strftime("%Y-%m-%d"),
                "nav": nav_val,
                "units": units,
                "net_invested": bought - sold,
                "value_inr": val_inr,
            }
        )

    net_inv = total_bought - total_sold
    effective_dt = max(nav_dates_used) if nav_dates_used else target_ts
    return {
        "status": "ok",
        "requested_date": target_ts.strftime("%Y-%m-%d"),
        "effective_nav_date": effective_dt.strftime("%Y-%m-%d"),
        "net_invested": net_inv,
        "portfolio_value": total_value,
        "gain": total_value - net_inv,
        "xirr": compute_xirr(all_cfs),
        "per_fund_rows": fund_rows,
    }

