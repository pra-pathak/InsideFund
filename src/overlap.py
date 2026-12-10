"""Pairwise fund equity overlap calculations."""

from __future__ import annotations

import pandas as pd

from src.exposure import EQUITY_ASSET_TYPES


def _equity_weights_by_fund(holdings_df: pd.DataFrame) -> dict[str, pd.Series]:
    """Build per-fund Series of equity weights indexed by ISIN (domestic + foreign equity)."""
    eq = holdings_df[holdings_df["asset_type"].isin(EQUITY_ASSET_TYPES)].copy()
    eq["isin_clean"] = eq["isin"].fillna("").astype(str).str.strip()
    eq = eq[eq["isin_clean"] != ""]

    fund_vectors: dict[str, pd.Series] = {}
    for fund_id in holdings_df["fund_id"].astype(str).unique():
        sub = eq[eq["fund_id"].astype(str) == fund_id]
        if sub.empty:
            fund_vectors[fund_id] = pd.Series(dtype=float)
        else:
            fund_vectors[fund_id] = sub.groupby("isin_clean")["weight"].sum().astype(float)
    return fund_vectors


def compute_pairwise_overlap(
    holdings_df: pd.DataFrame,
    fund_a: str,
    fund_b: str,
) -> float:
    """Compute Overlap(A, B) = sum_s min(h_As, h_Bs) over domestic and foreign equity ISINs."""
    vectors = _equity_weights_by_fund(holdings_df)
    if fund_a not in vectors:
        raise ValueError(f"Unknown fund_id: {fund_a!r}")
    if fund_b not in vectors:
        raise ValueError(f"Unknown fund_id: {fund_b!r}")

    va = vectors[fund_a]
    vb = vectors[fund_b]
    common = va.index.intersection(vb.index)
    if common.empty:
        return 0.0
    return float(va.loc[common].combine(vb.loc[common], min).sum())


def compute_overlap_matrix(
    holdings_df: pd.DataFrame,
    fund_ids: list[str] | None = None,
) -> pd.DataFrame:
    """Compute symmetric N x N matrix of pairwise equity overlaps."""
    vectors = _equity_weights_by_fund(holdings_df)
    ids = list(fund_ids) if fund_ids is not None else list(vectors.keys())

    matrix = pd.DataFrame(0.0, index=ids, columns=ids, dtype=float)
    for i, fa in enumerate(ids):
        va = vectors.get(fa, pd.Series(dtype=float))
        for j in range(i, len(ids)):
            fb = ids[j]
            vb = vectors.get(fb, pd.Series(dtype=float))
            common = va.index.intersection(vb.index)
            val = float(va.loc[common].combine(vb.loc[common], min).sum()) if not common.empty else 0.0
            matrix.loc[fa, fb] = val
            matrix.loc[fb, fa] = val
    return matrix


def get_common_stocks(
    holdings_df: pd.DataFrame,
    fund_a: str,
    fund_b: str,
) -> pd.DataFrame:
    """Return equity stocks held by both fund_a and fund_b, sorted by overlap contribution."""
    eq = holdings_df[holdings_df["asset_type"].isin(EQUITY_ASSET_TYPES)].copy()
    eq["isin_clean"] = eq["isin"].fillna("").astype(str).str.strip()
    eq = eq[eq["isin_clean"] != ""]

    sub_a = (
        eq[eq["fund_id"].astype(str) == fund_a]
        .groupby("isin_clean", as_index=False)
        .agg(
            instrument_name=("instrument_name", "first"),
            industry=("industry", "first"),
            market_cap=("market_cap", "first") if "market_cap" in eq.columns else ("asset_type", "first"),
            weight_a=("weight", "sum"),
        )
    )
    sub_b = (
        eq[eq["fund_id"].astype(str) == fund_b]
        .groupby("isin_clean", as_index=False)
        .agg(weight_b=("weight", "sum"))
    )

    merged = sub_a.merge(sub_b, on="isin_clean", how="inner")
    if merged.empty:
        return pd.DataFrame(
            columns=["isin", "instrument_name", "industry", "market_cap", "weight_a", "weight_b", "overlap_weight"]
        )
    merged = merged.rename(columns={"isin_clean": "isin"})
    merged["overlap_weight"] = merged[["weight_a", "weight_b"]].min(axis=1)
    return merged.sort_values("overlap_weight", ascending=False).reset_index(drop=True)


def rank_similar_pairs(overlap_matrix: pd.DataFrame) -> pd.DataFrame:
    """Rank unique fund pairs (fund_a != fund_b) from highest to lowest overlap."""
    ids = list(overlap_matrix.index)
    rows = []
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            rows.append(
                {
                    "fund_a": ids[i],
                    "fund_b": ids[j],
                    "overlap": float(overlap_matrix.iloc[i, j]),
                }
            )
    if not rows:
        return pd.DataFrame(columns=["fund_a", "fund_b", "overlap"])
    return pd.DataFrame(rows).sort_values("overlap", ascending=False).reset_index(drop=True)

