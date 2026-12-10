"""NAV resolution, cached fetching, and history/gap reporting via api.mfapi.in."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import logging
import math
from pathlib import Path
import time
from typing import Any

import pandas as pd
import requests
import yaml

logger = logging.getLogger(__name__)

MFAPI_BASE_URL = "https://api.mfapi.in"
_EXCLUDED_PLAN_TOKENS = ("idcw", "dividend", "bonus", "regular", "institutional")
_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


@dataclass(frozen=True)
class FundConfig:
    """Configuration entry for a single mutual fund scheme."""

    fund_id: str
    scheme_name: str
    amfi_code: int
    amfi_scheme_name: str
    category: str
    benchmark_name: str
    benchmark_id: str


def load_app_config(config_path: Path | str = Path("config/funds.yaml")) -> dict[str, Any]:
    """Load the full YAML configuration dictionary."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict) or "funds" not in data:
        raise ValueError(f"Invalid config format in {path}: missing 'funds' key")
    return data


def load_fund_configs(config_path: Path | str = Path("config/funds.yaml")) -> list[FundConfig]:
    """Load typed FundConfig records from config/funds.yaml."""
    raw = load_app_config(config_path)
    return [
        FundConfig(
            fund_id=str(item["fund_id"]),
            scheme_name=str(item["scheme_name"]),
            amfi_code=int(item["amfi_code"]),
            amfi_scheme_name=str(item.get("amfi_scheme_name", item["scheme_name"])),
            category=str(item["category"]),
            benchmark_name=str(item["benchmark_name"]),
            benchmark_id=str(item["benchmark_id"]),
        )
        for item in raw["funds"]
    ]


def _get_json_with_retries(
    url: str,
    *,
    params: dict[str, str] | None = None,
    session: requests.Session | None = None,
    timeout: float = 20.0,
    max_retries: int = 3,
    backoff_seconds: float = 1.0,
) -> Any:
    """Perform a GET request returning parsed JSON with exponential backoff retries."""
    if max_retries < 1:
        raise ValueError("max_retries must be >= 1")

    client = session or requests.Session()
    last_error: Exception | None = None

    for attempt in range(1, max_retries + 1):
        try:
            response = client.get(url, params=params, timeout=timeout)
            if response.status_code in _RETRYABLE_STATUS_CODES:
                raise requests.HTTPError(
                    f"Retryable HTTP {response.status_code} for {url}",
                    response=response,
                )
            response.raise_for_status()
            return response.json()
        except (requests.RequestException, ValueError) as exc:
            last_error = exc
            if attempt == max_retries:
                break
            sleep_for = backoff_seconds * (2 ** (attempt - 1))
            logger.warning(
                "Request failed (%s) on attempt %d/%d for %s; retrying in %.1fs",
                exc,
                attempt,
                max_retries,
                url,
                sleep_for,
            )
            time.sleep(sleep_for)

    raise RuntimeError(f"Failed GET {url} after {max_retries} attempts: {last_error}") from last_error


def search_schemes(
    query: str,
    *,
    session: requests.Session | None = None,
    base_url: str = MFAPI_BASE_URL,
    timeout: float = 15.0,
    max_retries: int = 3,
    backoff_seconds: float = 1.0,
) -> list[dict[str, Any]]:
    """Query mfapi.in scheme search endpoint and return candidate scheme dicts."""
    url = f"{base_url.rstrip('/')}/mf/search"
    payload = _get_json_with_retries(
        url,
        params={"q": query},
        session=session,
        timeout=timeout,
        max_retries=max_retries,
        backoff_seconds=backoff_seconds,
    )
    if not isinstance(payload, list):
        raise ValueError(f"Unexpected search payload type for query '{query}': {type(payload)}")
    return payload


def select_direct_growth_scheme(
    candidates: list[dict[str, Any]],
    expected_scheme_name: str,
) -> dict[str, Any]:
    """Select the Direct Plan - Growth scheme matching the expected scheme name."""
    filtered: list[dict[str, Any]] = []
    for item in candidates:
        name = str(item.get("schemeName", ""))
        lower = name.lower()
        if "direct" not in lower or "growth" not in lower:
            continue
        if any(tok in lower for tok in _EXCLUDED_PLAN_TOKENS):
            continue
        filtered.append(item)

    if not filtered:
        raise ValueError(
            f"No Direct Plan Growth candidate found for '{expected_scheme_name}'"
        )

    target_tokens = {
        tok
        for tok in expected_scheme_name.lower().replace("&", " ").split()
        if tok not in {"fund", "direct", "plan", "growth", "option"}
    }

    def _score(candidate: dict[str, Any]) -> tuple[int, int, str]:
        cand_name = str(candidate.get("schemeName", ""))
        cand_lower = cand_name.lower()
        cand_tokens = set(cand_lower.replace("&", " ").split())
        overlap = len(target_tokens & cand_tokens)
        starts_with_target = int(cand_lower.startswith(expected_scheme_name.lower()))
        # Prefer exact prefix match, then highest token overlap, then shortest disambiguating name
        return (starts_with_target, overlap, -len(cand_name), cand_name)

    return max(filtered, key=_score)


def fetch_nav_payload(
    amfi_code: int,
    *,
    session: requests.Session | None = None,
    base_url: str = MFAPI_BASE_URL,
    timeout: float = 20.0,
    max_retries: int = 3,
    backoff_seconds: float = 1.0,
) -> dict[str, Any]:
    """Fetch raw JSON NAV history for an AMFI scheme code from mfapi.in."""
    url = f"{base_url.rstrip('/')}/mf/{int(amfi_code)}"
    payload = _get_json_with_retries(
        url,
        session=session,
        timeout=timeout,
        max_retries=max_retries,
        backoff_seconds=backoff_seconds,
    )
    if not isinstance(payload, dict):
        raise ValueError(f"Unexpected NAV payload type for {amfi_code}: {type(payload)}")
    status = payload.get("status")
    data = payload.get("data")
    if status != "SUCCESS" or not isinstance(data, list) or not data:
        raise ValueError(
            f"Invalid or empty NAV response for AMFI code {amfi_code} (status={status!r})"
        )
    return payload


def parse_nav_dataframe(payload: dict[str, Any], fund_id: str) -> pd.DataFrame:
    """Parse raw mfapi.in NAV JSON into a clean ascending DataFrame [fund_id, date, nav]."""
    rows = payload.get("data", [])
    records: list[dict[str, Any]] = []
    dropped: list[tuple[str, str]] = []

    for row in rows:
        raw_date = row.get("date")
        raw_nav = row.get("nav")
        try:
            parsed_date = pd.to_datetime(raw_date, format="%d-%m-%Y", errors="raise")
            if pd.isna(parsed_date):
                raise ValueError("NaT date")
        except (TypeError, ValueError):
            dropped.append((str(raw_date), "invalid_date"))
            continue

        date_str = parsed_date.strftime("%Y-%m-%d")
        try:
            nav_val = float(raw_nav)
        except (TypeError, ValueError):
            dropped.append((date_str, "invalid_nav"))
            continue

        if not math.isfinite(nav_val) or nav_val <= 0:
            dropped.append((date_str, "non_positive_nav"))
            continue

        records.append({"fund_id": fund_id, "date": parsed_date.normalize(), "nav": nav_val})

    if not records:
        if dropped:
            summary = ", ".join(f"{d} ({r})" for d, r in dropped)
            logger.warning("Fund %s: dropped %d NAV row(s): %s", fund_id, len(dropped), summary)
        raise ValueError(f"Fund {fund_id}: zero valid NAV rows parsed")

    df = pd.DataFrame(records).sort_values("date", ascending=True, kind="mergesort")
    dup_mask = df.duplicated(subset=["date"], keep="last")
    if dup_mask.any():
        for dup_date in df.loc[dup_mask, "date"]:
            dropped.append((dup_date.strftime("%Y-%m-%d"), "duplicate_date"))
        df = df.loc[~dup_mask]

    if dropped:
        summary = ", ".join(f"{d} ({r})" for d, r in dropped)
        logger.warning("Fund %s: dropped %d NAV row(s): %s", fund_id, len(dropped), summary)

    return df.reset_index(drop=True)[["fund_id", "date", "nav"]]


def _is_cache_fresh(cache_path: Path, max_age_hours: float | None) -> bool:
    """Return True if cache_path exists and is within max_age_hours."""
    if not cache_path.exists():
        return False
    if max_age_hours is None:
        return True
    mtime = datetime.fromtimestamp(cache_path.stat().st_mtime, tz=timezone.utc)
    age = datetime.now(tz=timezone.utc) - mtime
    return age <= timedelta(hours=max_age_hours)


def get_nav_history(
    fund_id: str,
    amfi_code: int,
    *,
    cache_dir: Path | str = Path("data/clean/nav"),
    force_refresh: bool = False,
    max_age_hours: float | None = 24.0,
    session: requests.Session | None = None,
    base_url: str = MFAPI_BASE_URL,
    timeout: float = 20.0,
    max_retries: int = 3,
    backoff_seconds: float = 1.0,
) -> pd.DataFrame:
    """Load NAV history for one fund from disk cache or mfapi.in."""
    cache_root = Path(cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)
    cache_path = cache_root / f"{fund_id}.csv"

    if not force_refresh and _is_cache_fresh(cache_path, max_age_hours):
        cached = pd.read_csv(cache_path, parse_dates=["date"])
        cached["date"] = cached["date"].dt.normalize()
        cached["nav"] = cached["nav"].astype(float)
        cached = cached.sort_values("date").reset_index(drop=True)
        return cached[["fund_id", "date", "nav"]]

    payload = fetch_nav_payload(
        amfi_code,
        session=session,
        base_url=base_url,
        timeout=timeout,
        max_retries=max_retries,
        backoff_seconds=backoff_seconds,
    )
    df = parse_nav_dataframe(payload, fund_id=fund_id)

    to_save = df.copy()
    to_save["date"] = to_save["date"].dt.strftime("%Y-%m-%d")
    to_save.to_csv(cache_path, index=False)
    return df


def fetch_all_navs(
    config_path: Path | str = Path("config/funds.yaml"),
    *,
    cache_dir: Path | str = Path("data/clean/nav"),
    force_refresh: bool = False,
    max_age_hours: float | None = 24.0,
    session: requests.Session | None = None,
    timeout: float = 20.0,
    max_retries: int = 3,
    backoff_seconds: float = 1.0,
) -> dict[str, pd.DataFrame]:
    """Fetch and cache NAV histories for every configured fund."""
    app_cfg = load_app_config(config_path)
    base_url = str(app_cfg.get("mfapi_base_url", MFAPI_BASE_URL))
    funds = load_fund_configs(config_path)

    own_session = session is None
    client = session or requests.Session()
    try:
        result: dict[str, pd.DataFrame] = {}
        for fund in funds:
            result[fund.fund_id] = get_nav_history(
                fund.fund_id,
                fund.amfi_code,
                cache_dir=cache_dir,
                force_refresh=force_refresh,
                max_age_hours=max_age_hours,
                session=client,
                base_url=base_url,
                timeout=timeout,
                max_retries=max_retries,
                backoff_seconds=backoff_seconds,
            )
        return result
    finally:
        if own_session:
            client.close()


def analyze_nav_gaps(
    nav_df: pd.DataFrame,
    fund_id: str,
    *,
    amfi_code: int | None = None,
    gap_threshold_days: int = 7,
) -> dict[str, Any]:
    """Compute history span, observation count, and calendar-day gaps for a fund's NAVs."""
    if nav_df.empty:
        raise ValueError(f"Fund {fund_id}: NAV DataFrame is empty")

    ordered = nav_df.sort_values("date").reset_index(drop=True)
    dates = pd.to_datetime(ordered["date"]).dt.normalize()
    start_date = dates.iloc[0]
    end_date = dates.iloc[-1]
    history_years = round((end_date - start_date).days / 365.25, 2)

    diffs = dates.diff().dt.days.dropna()
    if diffs.empty:
        max_gap_days = 0
        flagged_gaps: list[dict[str, Any]] = []
    else:
        max_gap_days = int(diffs.max())
        flagged_mask = diffs > gap_threshold_days
        flagged_gaps = [
            {
                "from_date": dates.iloc[idx - 1].strftime("%Y-%m-%d"),
                "to_date": dates.iloc[idx].strftime("%Y-%m-%d"),
                "gap_days": int(diffs.loc[idx]),
            }
            for idx in diffs[flagged_mask].index
        ]

    return {
        "fund_id": fund_id,
        "amfi_code": amfi_code,
        "start_date": start_date.strftime("%Y-%m-%d"),
        "end_date": end_date.strftime("%Y-%m-%d"),
        "observations": int(len(ordered)),
        "history_years": history_years,
        "max_gap_days": max_gap_days,
        "gaps_over_threshold": len(flagged_gaps),
        "gap_details": flagged_gaps,
    }


def build_nav_report(
    nav_by_fund: dict[str, pd.DataFrame],
    funds: list[FundConfig] | None = None,
    *,
    gap_threshold_days: int = 7,
) -> pd.DataFrame:
    """Build a summary DataFrame of NAV history length and gaps across funds."""
    code_lookup = {f.fund_id: f.amfi_code for f in funds} if funds else {}
    rows = [
        analyze_nav_gaps(
            df,
            fund_id,
            amfi_code=code_lookup.get(fund_id),
            gap_threshold_days=gap_threshold_days,
        )
        for fund_id, df in nav_by_fund.items()
    ]
    return pd.DataFrame(rows)

