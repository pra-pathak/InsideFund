"""Fund vs benchmark return and risk metrics using common trading dates."""

from __future__ import annotations

from datetime import timedelta
import math
from typing import Any

import numpy as np
import pandas as pd

TRADING_DAYS_PER_YEAR = 252.0
CAGR_DAYS_PER_YEAR = 365.25


def align_fund_and_benchmark(
    fund_nav_df: pd.DataFrame,
    bench_tri_df: pd.DataFrame,
) -> pd.DataFrame:
    """Inner-join fund NAV and benchmark TRI on common dates, sorted ascending."""
    if fund_nav_df.empty or bench_tri_df.empty:
        return pd.DataFrame(columns=["date", "nav", "tri"])

    f = fund_nav_df[["date", "nav"]].copy()
    f["date"] = pd.to_datetime(f["date"]).dt.normalize()
    f["nav"] = pd.to_numeric(f["nav"], errors="coerce")
    f = f[(f["nav"] > 0) & f["date"].notna()].drop_duplicates("date", keep="last")

    b = bench_tri_df[["date", "tri"]].copy()
    b["date"] = pd.to_datetime(b["date"]).dt.normalize()
    b["tri"] = pd.to_numeric(b["tri"], errors="coerce")
    b = b[(b["tri"] > 0) & b["date"].notna()].drop_duplicates("date", keep="last")

    aligned = f.merge(b, on="date", how="inner").sort_values("date").reset_index(drop=True)
    return aligned


def slice_common_window(
    aligned_df: pd.DataFrame,
    years: int,
    *,
    end_date: pd.Timestamp | None = None,
    holiday_tolerance_days: int = 7,
) -> pd.DataFrame | None:
    """Slice aligned_df over `years` ending at end_date; return None if history is insufficient."""
    if aligned_df.empty or len(aligned_df) < 2:
        return None

    ordered = aligned_df.sort_values("date").reset_index(drop=True)
    end_dt = (
        pd.Timestamp(end_date).normalize()
        if end_date is not None
        else pd.Timestamp(ordered["date"].iloc[-1]).normalize()
    )
    sub = ordered[ordered["date"] <= end_dt].reset_index(drop=True)
    if len(sub) < 2:
        return None

    actual_end = pd.Timestamp(sub["date"].iloc[-1]).normalize()
    target_start = actual_end - pd.DateOffset(years=years)
    first_avail = pd.Timestamp(sub["date"].iloc[0]).normalize()

    if first_avail > target_start + timedelta(days=holiday_tolerance_days):
        return None

    on_or_before = sub[sub["date"] <= target_start]
    if not on_or_before.empty:
        start_dt = pd.Timestamp(on_or_before["date"].iloc[-1]).normalize()
    else:
        start_dt = first_avail

    windowed = sub[sub["date"] >= start_dt].reset_index(drop=True)
    return windowed if len(windowed) >= 2 else None


def compute_cagr(prices: pd.Series, dates: pd.Series) -> float | None:
    """Compute CAGR = (NAV_end / NAV_start)^(365.25 / days) - 1."""
    if len(prices) < 2 or len(dates) != len(prices):
        return None
    p0 = float(prices.iloc[0])
    p1 = float(prices.iloc[-1])
    if p0 <= 0 or p1 <= 0:
        return None
    days = (pd.Timestamp(dates.iloc[-1]) - pd.Timestamp(dates.iloc[0])).days
    if days <= 0:
        return None
    return float((p1 / p0) ** (CAGR_DAYS_PER_YEAR / days) - 1.0)


def compute_daily_returns(prices: pd.Series) -> pd.Series:
    """Compute simple daily percentage returns."""
    return prices.astype(float).pct_change().dropna().reset_index(drop=True)


def compute_volatility(daily_returns: pd.Series) -> float | None:
    """Compute annualized volatility = std(daily_returns) * sqrt(252)."""
    if len(daily_returns) < 2:
        return None
    std_val = float(daily_returns.std(ddof=1))
    if not math.isfinite(std_val):
        return None
    return std_val * math.sqrt(TRADING_DAYS_PER_YEAR)


def compute_sharpe(cagr: float | None, rf: float, volatility: float | None) -> float | None:
    """Compute Sharpe = (CAGR - rf) / volatility; None when volatility is zero/unavailable."""
    if cagr is None or volatility is None or volatility <= 0.0:
        return None
    return float((cagr - rf) / volatility)


def compute_sortino(
    cagr: float | None,
    rf: float,
    daily_returns: pd.Series,
) -> float | None:
    """Compute Sortino = (CAGR - rf) / [sqrt(mean(min(r - rf/252, 0)^2)) * sqrt(252)]."""
    if cagr is None or len(daily_returns) < 2:
        return None
    excess_downside = np.minimum(daily_returns.to_numpy(dtype=float) - (rf / TRADING_DAYS_PER_YEAR), 0.0)
    downside_dev = float(np.sqrt(np.mean(excess_downside ** 2)) * np.sqrt(TRADING_DAYS_PER_YEAR))
    if downside_dev <= 0.0 or not math.isfinite(downside_dev):
        return None
    return float((cagr - rf) / downside_dev)


def compute_beta(fund_returns: pd.Series, bench_returns: pd.Series) -> float | None:
    """Compute Beta = cov(fund, bench) / var(bench); None when var(bench) is zero."""
    if len(fund_returns) < 2 or len(fund_returns) != len(bench_returns):
        return None
    f_arr = fund_returns.to_numpy(dtype=float)
    b_arr = bench_returns.to_numpy(dtype=float)
    var_b = float(np.var(b_arr, ddof=1))
    if var_b <= 0.0 or not math.isfinite(var_b):
        return None
    cov_fb = float(np.cov(f_arr, b_arr, ddof=1)[0, 1])
    return float(cov_fb / var_b)


def compute_alpha(
    cagr_fund: float | None,
    cagr_bench: float | None,
    rf: float,
    beta: float | None,
) -> float | None:
    """Compute Alpha = CAGR_f - [rf + beta * (CAGR_b - rf)]."""
    if cagr_fund is None or cagr_bench is None or beta is None:
        return None
    return float(cagr_fund - (rf + beta * (cagr_bench - rf)))


def compute_tracking_error(fund_returns: pd.Series, bench_returns: pd.Series) -> float | None:
    """Compute annualized Tracking Error = std(fund - bench daily returns) * sqrt(252)."""
    if len(fund_returns) < 2 or len(fund_returns) != len(bench_returns):
        return None
    diff = fund_returns.to_numpy(dtype=float) - bench_returns.to_numpy(dtype=float)
    te = float(np.std(diff, ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR))
    return te if math.isfinite(te) else None


def compute_max_drawdown(prices: pd.Series) -> float | None:
    """Compute Max Drawdown = min(NAV / running_max - 1)."""
    if len(prices) < 2:
        return None
    p = prices.astype(float)
    running_max = p.cummax()
    dd = (p / running_max) - 1.0
    return float(dd.min())


def compute_rolling_1y_returns(
    aligned_df: pd.DataFrame,
    *,
    tolerance_days: int = 10,
) -> pd.DataFrame:
    """Compute rolling 1-year annualized returns on common fund and benchmark dates."""
    if aligned_df.empty or len(aligned_df) < 2:
        return pd.DataFrame(columns=["date", "fund_rolling_1y", "bench_rolling_1y", "excess_rolling_1y"])

    ordered = aligned_df.sort_values("date").reset_index(drop=True)
    ordered["target_start"] = ordered["date"] - pd.DateOffset(years=1)

    prev = ordered[["date", "nav", "tri"]].rename(
        columns={"date": "start_date", "nav": "nav_start", "tri": "tri_start"}
    )
    matched = pd.merge_asof(
        ordered.sort_values("target_start"),
        prev.sort_values("start_date"),
        left_on="target_start",
        right_on="start_date",
        direction="backward",
        tolerance=timedelta(days=tolerance_days),
    )
    valid = matched[matched["start_date"].notna()].sort_values("date").reset_index(drop=True)
    if valid.empty:
        return pd.DataFrame(columns=["date", "fund_rolling_1y", "bench_rolling_1y", "excess_rolling_1y"])

    days = (valid["date"] - valid["start_date"]).dt.days.astype(float)
    valid = valid[days > 0].copy()
    days = (valid["date"] - valid["start_date"]).dt.days.astype(float)

    fund_roll = np.power(valid["nav"] / valid["nav_start"], CAGR_DAYS_PER_YEAR / days) - 1.0
    bench_roll = np.power(valid["tri"] / valid["tri_start"], CAGR_DAYS_PER_YEAR / days) - 1.0

    return pd.DataFrame(
        {
            "date": valid["date"],
            "fund_rolling_1y": fund_roll.astype(float),
            "bench_rolling_1y": bench_roll.astype(float),
            "excess_rolling_1y": (fund_roll - bench_roll).astype(float),
        }
    ).reset_index(drop=True)


def compute_fund_performance(
    fund_id: str,
    fund_nav_df: pd.DataFrame,
    bench_tri_df: pd.DataFrame,
    *,
    rf: float | None = None,
    risk_window_years: int = 3,
    end_date: pd.Timestamp | None = None,
) -> dict[str, Any]:
    """Compute 1Y/3Y/5Y CAGRs, rolling 1Y returns, and risk-window metrics vs benchmark."""
    aligned = align_fund_and_benchmark(fund_nav_df, bench_tri_df)
    if end_date is not None and not aligned.empty:
        aligned = aligned[aligned["date"] <= pd.Timestamp(end_date).normalize()].reset_index(drop=True)

    cagrs: dict[str, dict[str, float | None]] = {}
    for yrs in (1, 3, 5):
        win = slice_common_window(aligned, yrs)
        if win is None:
            cagrs[f"{yrs}y"] = {"fund": None, "bench": None}
        else:
            cagrs[f"{yrs}y"] = {
                "fund": compute_cagr(win["nav"], win["date"]),
                "bench": compute_cagr(win["tri"], win["date"]),
            }

    risk_win = slice_common_window(aligned, risk_window_years)
    if risk_win is None:
        risk_metrics: dict[str, Any] = {
            "sufficient_data": False,
            "start_date": None,
            "end_date": None,
            "observations": 0,
            "cagr_fund": None,
            "cagr_bench": None,
            "volatility_fund": None,
            "volatility_bench": None,
            "sharpe_fund": None,
            "sharpe_bench": None,
            "sortino_fund": None,
            "sortino_bench": None,
            "beta": None,
            "alpha": None,
            "tracking_error": None,
            "max_drawdown_fund": None,
            "max_drawdown_bench": None,
        }
    else:
        f_ret = compute_daily_returns(risk_win["nav"])
        b_ret = compute_daily_returns(risk_win["tri"])
        cagr_f = compute_cagr(risk_win["nav"], risk_win["date"])
        cagr_b = compute_cagr(risk_win["tri"], risk_win["date"])
        vol_f = compute_volatility(f_ret)
        vol_b = compute_volatility(b_ret)
        beta = compute_beta(f_ret, b_ret)

        risk_metrics = {
            "sufficient_data": True,
            "start_date": risk_win["date"].iloc[0].strftime("%Y-%m-%d"),
            "end_date": risk_win["date"].iloc[-1].strftime("%Y-%m-%d"),
            "observations": int(len(risk_win)),
            "cagr_fund": cagr_f,
            "cagr_bench": cagr_b,
            "volatility_fund": vol_f,
            "volatility_bench": vol_b,
            "sharpe_fund": compute_sharpe(cagr_f, rf, vol_f) if rf is not None else None,
            "sharpe_bench": compute_sharpe(cagr_b, rf, vol_b) if rf is not None else None,
            "sortino_fund": compute_sortino(cagr_f, rf, f_ret) if rf is not None else None,
            "sortino_bench": compute_sortino(cagr_b, rf, b_ret) if rf is not None else None,
            "beta": beta,
            "alpha": compute_alpha(cagr_f, cagr_b, rf, beta) if rf is not None else None,
            "tracking_error": compute_tracking_error(f_ret, b_ret),
            "max_drawdown_fund": compute_max_drawdown(risk_win["nav"]),
            "max_drawdown_bench": compute_max_drawdown(risk_win["tri"]),
        }

    rolling_df = compute_rolling_1y_returns(aligned)
    if rolling_df.empty:
        rolling_summary: dict[str, Any] = {
            "observations": 0,
            "mean_fund_1y": None,
            "min_fund_1y": None,
            "max_fund_1y": None,
            "pct_outperforming_bench": None,
        }
    else:
        rolling_summary = {
            "observations": int(len(rolling_df)),
            "mean_fund_1y": float(rolling_df["fund_rolling_1y"].mean()),
            "min_fund_1y": float(rolling_df["fund_rolling_1y"].min()),
            "max_fund_1y": float(rolling_df["fund_rolling_1y"].max()),
            "pct_outperforming_bench": float((rolling_df["excess_rolling_1y"] > 0).mean()),
        }

    return {
        "fund_id": fund_id,
        "cagr": cagrs,
        "risk": risk_metrics,
        "rolling_1y_df": rolling_df,
        "rolling_1y_summary": rolling_summary,
    }

