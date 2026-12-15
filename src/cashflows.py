"""Cash-flow generation, unit accounting, XIRR, and blended benchmark XIRR."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import brentq

VALID_TXN_TYPES = frozenset({"buy", "sell"})


def get_latest_common_nav_date(nav_by_fund: dict[str, pd.DataFrame]) -> pd.Timestamp:
    """Return the latest date present across every fund's NAV history."""
    if not nav_by_fund:
        raise ValueError("nav_by_fund cannot be empty")
    common_dates: set[pd.Timestamp] | None = None
    for fid, df in nav_by_fund.items():
        if df.empty:
            raise ValueError(f"Fund {fid}: NAV DataFrame is empty")
        dates = set(pd.to_datetime(df["date"]).dt.normalize())
        common_dates = dates if common_dates is None else (common_dates & dates)
    if not common_dates:
        raise ValueError("No common NAV date exists across all funds")
    return pd.Timestamp(max(common_dates))


def build_sip_transactions(
    nav_by_fund: dict[str, pd.DataFrame],
    sip_amounts: dict[str, float] | float = 10000.0,
    months: int = 36,
) -> tuple[pd.DataFrame, pd.Timestamp]:
    """Build monthly SIP buy transactions on the first available NAV date of each month.

    Ends in the latest calendar month where every fund has at least one NAV date,
    and returns (transactions_df, latest_common_nav_date).
    """
    if months < 1:
        raise ValueError("months must be >= 1")
    if not nav_by_fund:
        raise ValueError("nav_by_fund cannot be empty")

    valuation_date = get_latest_common_nav_date(nav_by_fund)

    # Latest month where every fund has a NAV instalment on or before valuation_date
    month_sets: list[set[pd.Period]] = []
    first_nav_by_fund_month: dict[str, pd.Series] = {}
    for fid, df in nav_by_fund.items():
        sub = df[pd.to_datetime(df["date"]).dt.normalize() <= valuation_date].copy()
        sub["date"] = pd.to_datetime(sub["date"]).dt.normalize()
        sub["ym"] = sub["date"].dt.to_period("M")
        firsts = sub.groupby("ym")["date"].min()
        first_nav_by_fund_month[fid] = firsts
        month_sets.append(set(firsts.index))

    common_months = sorted(set.intersection(*month_sets))
    if len(common_months) < months:
        raise ValueError(
            f"Only {len(common_months)} common monthly NAV periods available, need {months}"
        )
    target_months = common_months[-months:]

    rows: list[dict[str, Any]] = []
    for fid in nav_by_fund:
        amt = float(sip_amounts[fid] if isinstance(sip_amounts, dict) else sip_amounts)
        if amt < 0:
            raise ValueError(f"SIP amount for {fid} cannot be negative: {amt}")
        if amt == 0:
            continue
        firsts = first_nav_by_fund_month[fid]
        for ym in target_months:
            rows.append(
                {
                    "fund_id": fid,
                    "date": pd.Timestamp(firsts.loc[ym]).normalize(),
                    "amount": amt,
                    "type": "buy",
                }
            )

    if not rows:
        txns = pd.DataFrame(columns=["fund_id", "date", "amount", "type"])
    else:
        txns = (
            pd.DataFrame(rows)
            .sort_values(["fund_id", "date"])
            .reset_index(drop=True)
        )
    return txns, valuation_date


def parse_transaction_csv(
    csv_df: pd.DataFrame,
    valid_fund_ids: set[str] | None = None,
) -> pd.DataFrame:
    """Validate and normalize an uploaded transaction table [fund_id, date, amount, type]."""
    required = {"fund_id", "date", "amount", "type"}
    normalized_cols = {c.strip().lower(): c for c in csv_df.columns}
    if not required.issubset(normalized_cols):
        missing = sorted(required - set(normalized_cols))
        raise ValueError(f"Transaction CSV missing required column(s): {missing}")

    df = pd.DataFrame(
        {
            "fund_id": csv_df[normalized_cols["fund_id"]].astype(str).str.strip(),
            "date": pd.to_datetime(csv_df[normalized_cols["date"]], errors="coerce").dt.normalize(),
            "amount": pd.to_numeric(csv_df[normalized_cols["amount"]], errors="coerce"),
            "type": csv_df[normalized_cols["type"]].astype(str).str.strip().str.lower(),
        }
    )
    if df["date"].isna().any():
        raise ValueError("Transaction CSV contains invalid or missing date(s)")
    if df["amount"].isna().any() or (df["amount"] <= 0).any():
        raise ValueError("Transaction CSV amounts must be positive numbers")
    if not df["type"].isin(VALID_TXN_TYPES).all():
        bad = sorted(df.loc[~df["type"].isin(VALID_TXN_TYPES), "type"].unique().tolist())
        raise ValueError(f"Transaction CSV type must be 'buy' or 'sell'; found {bad}")
    if valid_fund_ids is not None:
        unknown = sorted(set(df["fund_id"]) - valid_fund_ids)
        if unknown:
            raise ValueError(f"Transaction CSV contains unknown fund_id(s): {unknown}")

    return df.sort_values(["fund_id", "date"]).reset_index(drop=True)


def compute_xirr(
    cashflows: list[tuple[pd.Timestamp | str, float]] | pd.DataFrame,
    *,
    max_rate: float = 100.0,
) -> float | None:
    """Solve for annualized rate r where sum(CF_i / (1+r)^(days_i/365)) = 0."""
    if isinstance(cashflows, pd.DataFrame):
        if cashflows.empty:
            return None
        pairs = [
            (pd.Timestamp(d).normalize(), float(cf))
            for d, cf in zip(cashflows["date"], cashflows["cashflow"])
        ]
    else:
        if not cashflows:
            return None
        pairs = [(pd.Timestamp(d).normalize(), float(cf)) for d, cf in cashflows]

    pairs = [(d, cf) for d, cf in pairs if cf != 0.0]
    if len(pairs) < 2:
        return None

    has_pos = any(cf > 0 for _, cf in pairs)
    has_neg = any(cf < 0 for _, cf in pairs)
    if not (has_pos and has_neg):
        return None

    pairs.sort(key=lambda x: x[0])
    d0 = pairs[0][0]
    years = np.array([(d - d0).days / 365.0 for d, _ in pairs], dtype=float)
    cfs = np.array([cf for _, cf in pairs], dtype=float)

    if np.all(years == 0.0):
        return None

    def _npv(rate: float) -> float:
        return float(np.sum(cfs / np.power(1.0 + rate, years)))

    # Scan candidate brackets to handle steep positive or negative IRRs reliably
    grid = [-0.9999, -0.99, -0.95, -0.8, -0.5, -0.2, 0.0, 0.2, 0.5, 1.0, 2.5, 5.0, 15.0, max_rate]
    prev_x = grid[0]
    prev_y = _npv(prev_x)
    if math.isclose(prev_y, 0.0, abs_tol=1e-10):
        return prev_x

    for curr_x in grid[1:]:
        curr_y = _npv(curr_x)
        if math.isclose(curr_y, 0.0, abs_tol=1e-10):
            return curr_x
        if (prev_y > 0 > curr_y) or (prev_y < 0 < curr_y):
            root = float(brentq(_npv, prev_x, curr_x, xtol=1e-10, maxiter=200))
            return root
        prev_x, prev_y = curr_x, curr_y

    return None


def _lookup_price_on_or_after(
    price_df: pd.DataFrame,
    price_col: str,
    target_date: pd.Timestamp,
    label: str,
) -> tuple[pd.Timestamp, float]:
    """Lookup exact date price, or snap to next available trading date on/after target_date."""
    ordered = price_df.sort_values("date").reset_index(drop=True)
    dates = pd.to_datetime(ordered["date"]).dt.normalize()
    exact = ordered[dates == target_date]
    if not exact.empty:
        return target_date, float(exact[price_col].iloc[0])

    after = ordered[dates > target_date]
    if after.empty:
        raise ValueError(f"{label}: no price available on or after {target_date.strftime('%Y-%m-%d')}")
    matched_date = pd.Timestamp(after["date"].iloc[0]).normalize()
    return matched_date, float(after[price_col].iloc[0])


def _lookup_price_on_or_before(
    price_df: pd.DataFrame,
    price_col: str,
    target_date: pd.Timestamp,
    label: str,
) -> tuple[pd.Timestamp, float]:
    """Lookup exact date price, or latest available price on/before target_date."""
    ordered = price_df.sort_values("date").reset_index(drop=True)
    dates = pd.to_datetime(ordered["date"]).dt.normalize()
    on_or_before = ordered[dates <= target_date]
    if on_or_before.empty:
        raise ValueError(f"{label}: no price available on or before {target_date.strftime('%Y-%m-%d')}")
    matched_date = pd.Timestamp(on_or_before["date"].iloc[-1]).normalize()
    return matched_date, float(on_or_before[price_col].iloc[-1])


def _prepare_sorted_price_series(
    price_df: pd.DataFrame,
    price_col: str,
) -> tuple[pd.DatetimeIndex, np.ndarray]:
    """Pre-sort normalized dates and float prices once per fund for O(log N) lookups."""
    ordered = price_df.sort_values("date", kind="mergesort").reset_index(drop=True)
    dates = pd.DatetimeIndex(pd.to_datetime(ordered["date"]).dt.normalize())
    prices = ordered[price_col].to_numpy(dtype=float)
    return dates, prices


def _lookup_sorted_on_or_after(
    dates: pd.DatetimeIndex,
    prices: np.ndarray,
    target_date: pd.Timestamp,
    label: str,
) -> tuple[pd.Timestamp, float]:
    """Binary-search exact date price, or next available trading date on/after target_date."""
    idx = int(dates.searchsorted(target_date, side="left"))
    if idx >= len(dates):
        raise ValueError(f"{label}: no price available on or after {target_date.strftime('%Y-%m-%d')}")
    return pd.Timestamp(dates[idx]).normalize(), float(prices[idx])


def _lookup_sorted_on_or_before(
    dates: pd.DatetimeIndex,
    prices: np.ndarray,
    target_date: pd.Timestamp,
    label: str,
) -> tuple[pd.Timestamp, float]:
    """Binary-search exact date price, or latest available price on/before target_date."""
    idx = int(dates.searchsorted(target_date, side="right")) - 1
    if idx < 0:
        raise ValueError(f"{label}: no price available on or before {target_date.strftime('%Y-%m-%d')}")
    return pd.Timestamp(dates[idx]).normalize(), float(prices[idx])


def simulate_fund_cashflows(
    fund_id: str,
    txns_df: pd.DataFrame,
    fund_nav_df: pd.DataFrame,
    bench_tri_df: pd.DataFrame,
    valuation_date: pd.Timestamp,
) -> dict[str, Any]:
    """Simulate unit holdings, cash flows, and benchmark-matched cash flows for one fund."""
    val_dt = pd.Timestamp(valuation_date).normalize()
    fund_txns = txns_df[txns_df["fund_id"] == fund_id].sort_values("date")

    nav_dates, nav_prices = _prepare_sorted_price_series(fund_nav_df, "nav")
    tri_dates, tri_prices = _prepare_sorted_price_series(bench_tri_df, "tri")

    nav_end_dt, nav_end = _lookup_sorted_on_or_before(
        nav_dates, nav_prices, val_dt, f"Fund {fund_id}"
    )
    tri_end_dt, tri_end = _lookup_sorted_on_or_before(
        tri_dates, tri_prices, val_dt, f"Benchmark for {fund_id}"
    )

    units = 0.0
    bench_units = 0.0
    total_bought = 0.0
    total_sold = 0.0
    ledger_rows: list[dict[str, Any]] = []
    bench_cf_rows: list[tuple[pd.Timestamp, float]] = []

    req_dates = pd.to_datetime(fund_txns["date"]).dt.normalize().tolist()
    amounts = fund_txns["amount"].astype(float).tolist()
    txn_types = fund_txns["type"].astype(str).str.lower().tolist()

    for req_date, amt, txn_type in zip(req_dates, amounts, txn_types):
        req_ts = pd.Timestamp(req_date)
        if req_ts > val_dt:
            raise ValueError(
                f"Fund {fund_id}: transaction date {req_ts.strftime('%Y-%m-%d')} "
                f"is after valuation date {val_dt.strftime('%Y-%m-%d')}"
            )

        trade_dt, nav = _lookup_sorted_on_or_after(
            nav_dates, nav_prices, req_ts, f"Fund {fund_id}"
        )
        if trade_dt > val_dt:
            raise ValueError(
                f"Fund {fund_id}: matched trade date {trade_dt.strftime('%Y-%m-%d')} "
                f"exceeds valuation date {val_dt.strftime('%Y-%m-%d')}"
            )
        _, tri = _lookup_sorted_on_or_after(
            tri_dates, tri_prices, trade_dt, f"Benchmark for {fund_id}"
        )

        delta_units = amt / nav
        delta_bench_units = amt / tri
        if txn_type == "buy":
            units += delta_units
            bench_units += delta_bench_units
            total_bought += amt
            signed_cf = -amt
        elif txn_type == "sell":
            if delta_units > units + 1e-9:
                raise ValueError(
                    f"Fund {fund_id}: sell of ₹{amt:,.2f} on {trade_dt.strftime('%Y-%m-%d')} "
                    f"exceeds held units ({units:.4f} available, {delta_units:.4f} requested)"
                )
            units = max(0.0, units - delta_units)
            bench_units -= delta_bench_units
            total_sold += amt
            signed_cf = amt
        else:
            raise ValueError(f"Unsupported transaction type: {txn_type!r}")

        ledger_rows.append(
            {
                "fund_id": fund_id,
                "requested_date": req_ts,
                "date": trade_dt,
                "type": txn_type,
                "amount": amt,
                "nav": nav,
                "units_delta": delta_units if txn_type == "buy" else -delta_units,
                "units_balance": units,
                "cashflow": signed_cf,
                "bench_tri": tri,
                "bench_units_balance": bench_units,
            }
        )
        bench_cf_rows.append((trade_dt, signed_cf))

    current_value = units * nav_end
    bench_terminal_value = bench_units * tri_end

    ledger_df = pd.DataFrame(ledger_rows)
    fund_cf_series = [(r["date"], r["cashflow"]) for r in ledger_rows]
    if current_value > 0 or ledger_rows:
        fund_cf_series.append((nav_end_dt, current_value))
        bench_cf_rows.append((tri_end_dt, bench_terminal_value))

    return {
        "fund_id": fund_id,
        "valuation_date": nav_end_dt,
        "total_bought": total_bought,
        "total_sold": total_sold,
        "net_invested": total_bought - total_sold,
        "terminal_units": units,
        "terminal_nav": nav_end,
        "current_value": current_value,
        "xirr": compute_xirr(fund_cf_series),
        "bench_terminal_value": bench_terminal_value,
        "bench_xirr": compute_xirr(bench_cf_rows),
        "ledger": ledger_df,
        "fund_cashflows": fund_cf_series,
        "bench_cashflows": bench_cf_rows,
    }


def evaluate_portfolio_cashflows(
    txns_df: pd.DataFrame,
    nav_by_fund: dict[str, pd.DataFrame],
    tri_by_benchmark: dict[str, pd.DataFrame],
    fund_to_benchmark: dict[str, str],
    *,
    valuation_date: pd.Timestamp | None = None,
) -> dict[str, Any]:
    """Compute portfolio & per-fund invested amount, current value, weights, XIRR, and blended benchmark XIRR."""
    val_dt = (
        pd.Timestamp(valuation_date).normalize()
        if valuation_date is not None
        else get_latest_common_nav_date(nav_by_fund)
    )

    per_fund: dict[str, dict[str, Any]] = {}
    all_fund_cfs: list[tuple[pd.Timestamp, float]] = []
    all_bench_cfs: list[tuple[pd.Timestamp, float]] = []

    for fid in nav_by_fund:
        bid = fund_to_benchmark[fid]
        res = simulate_fund_cashflows(
            fid,
            txns_df,
            nav_by_fund[fid],
            tri_by_benchmark[bid],
            val_dt,
        )
        per_fund[fid] = res
        all_fund_cfs.extend(res["fund_cashflows"])
        all_bench_cfs.extend(res["bench_cashflows"])

    total_current_value = sum(r["current_value"] for r in per_fund.values())
    total_bought = sum(r["total_bought"] for r in per_fund.values())
    total_sold = sum(r["total_sold"] for r in per_fund.values())
    net_invested = total_bought - total_sold
    bench_current_value = sum(r["bench_terminal_value"] for r in per_fund.values())

    fund_weights: dict[str, float] = {}
    for fid, r in per_fund.items():
        w = (r["current_value"] / total_current_value) if total_current_value > 0 else 0.0
        r["weight"] = w
        fund_weights[fid] = w

    summary_rows = [
        {
            "fund_id": fid,
            "valuation_date": r["valuation_date"],
            "total_bought": r["total_bought"],
            "total_sold": r["total_sold"],
            "net_invested": r["net_invested"],
            "terminal_units": r["terminal_units"],
            "terminal_nav": r["terminal_nav"],
            "current_value": r["current_value"],
            "fund_weight": r["weight"],
            "xirr": r["xirr"],
            "bench_terminal_value": r["bench_terminal_value"],
            "bench_xirr": r["bench_xirr"],
        }
        for fid, r in per_fund.items()
    ]

    return {
        "valuation_date": val_dt,
        "total_bought": total_bought,
        "total_sold": total_sold,
        "net_invested": net_invested,
        "current_value": total_current_value,
        "gain": total_current_value - net_invested,
        "portfolio_xirr": compute_xirr(all_fund_cfs),
        "bench_current_value": bench_current_value,
        "blended_benchmark_xirr": compute_xirr(all_bench_cfs),
        "fund_weights": fund_weights,
        "fund_summary": pd.DataFrame(summary_rows),
        "per_fund": per_fund,
    }

