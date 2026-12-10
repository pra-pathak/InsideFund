"""Ingestion of AMC holdings disclosures, AMFI market-cap list, and Nifty TRI CSVs."""

from __future__ import annotations

from datetime import date, datetime
import logging
from pathlib import Path
import re
from typing import Any

import openpyxl
import pandas as pd
import yaml

from src.nav import load_fund_configs
from src.validate import (
    ISIN_PATTERN,
    ValidationError,
    build_fund_validation_report,
    validate_holdings,
    validate_tri_dataframe,
)

logger = logging.getLogger(__name__)

CLEAN_HOLDINGS_COLUMNS = [
    "fund_id",
    "as_of_date",
    "isin",
    "instrument_name",
    "industry",
    "asset_type",
    "weight",
    "market_cap",
    "amfi_rank",
]

_SUBTOTAL_PREFIXES = ("sub total", "subtotal", "total", "derivatives total")
_SECTION_HEADER_PREFIXES = (
    "equity & equity related",
    "listed / awaiting listing",
    "listed/awaiting listing",
    "(a) listed",
    "(b) listed",
    "(b) units issued",
    "(b) reits",
    "(b) unlisted",
    "(c) unlisted",
    "unlisted",
    "foreign securities",
    "debt instruments",
    "securitized debt",
    "securitised debt",
    "term deposits",
    "deposits (",
    "money market instruments",
    "certificate of deposit",
    "commercial paper",
    "treasury bill",
    "units of real estate",
    "units of an alternative",
    "mutual fund units",
    "alternative investment",
    "reverse repo / treps",
    "triparty repo/ reverse repo",
    "other current assets",
    "others",
)
_EMPTY_MARKERS = {"", "-", "--", "nil", "n.a.", "na", "none"}


def load_ingestion_config(
    config_path: Path | str = Path("config/ingestion.yaml"),
) -> dict[str, Any]:
    """Load per-AMC ingestion layouts and source mappings from YAML."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Ingestion config not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Invalid ingestion config in {path}")
    return data


def _norm_text(val: Any) -> str:
    """Normalize arbitrary cell value to collapsed single-line whitespace."""
    if val is None:
        return ""
    return " ".join(str(val).split()).strip()


def _match_scheme_alias(candidate: str, aliases: list[str]) -> int:
    """Return match priority (higher is better, 0 means no match) for a scheme name."""
    cand_norm = _norm_text(candidate).lower()
    # Strip trailing parenthetical investment-objective text if present
    cand_base = re.sub(r"\s*\([^)]*\)\s*$", "", cand_norm).strip()
    for alias in aliases:
        alias_norm = _norm_text(alias).lower()
        if cand_norm == alias_norm or cand_base == alias_norm:
            return 3
        if cand_base.startswith(alias_norm) or cand_norm.startswith(alias_norm):
            return 2
        if re.search(rf"\b{re.escape(alias_norm)}\b", cand_norm):
            return 1
    return 0


def resolve_scheme_sheet(
    wb: openpyxl.Workbook,
    aliases: list[str],
    amc_cfg: dict[str, Any],
    *,
    fund_id: str,
) -> str:
    """Select the workbook sheet for a fund by scheme name, never by sheet position."""
    if amc_cfg.get("multi_scheme"):
        index_sheet = str(amc_cfg["index_sheet"])
        if index_sheet not in wb.sheetnames:
            raise ValidationError(
                f"Fund {fund_id}: index sheet {index_sheet!r} missing in workbook"
            )
        ws_idx = wb[index_sheet]
        sheet_col = int(amc_cfg["index_sheet_col"])
        name_col = int(amc_cfg["index_name_col"])

        best_score = 0
        best_sheet: str | None = None
        for row in ws_idx.iter_rows(values_only=True):
            if len(row) <= max(sheet_col, name_col):
                continue
            cand_sheet = _norm_text(row[sheet_col])
            cand_name = _norm_text(row[name_col])
            if not cand_sheet or not cand_name:
                continue
            score = _match_scheme_alias(cand_name, aliases)
            if score > best_score and cand_sheet in wb.sheetnames:
                best_score = score
                best_sheet = cand_sheet

        if best_sheet is None:
            raise ValidationError(
                f"Fund {fund_id}: scheme aliases {aliases} not found in Index sheet"
            )
        return best_sheet

    # Single-scheme workbook: verify scheme name inside sheet top rows
    for sheet_name in wb.sheetnames:
        ws = wb[sheet_name]
        for row in ws.iter_rows(min_row=1, max_row=10, values_only=True):
            row_text = " ".join(_norm_text(v) for v in row[:6] if v is not None)
            if _match_scheme_alias(row_text, aliases) > 0:
                return sheet_name

    raise ValidationError(
        f"Fund {fund_id}: scheme aliases {aliases} not matched in any sheet ({wb.sheetnames})"
    )


def _find_header_columns(
    ws: Any,
    max_rows: int = 15,
) -> tuple[int, dict[str, int]]:
    """Locate the table header row and map canonical column roles."""
    for r_idx, row in enumerate(
        ws.iter_rows(min_row=1, max_row=max_rows, values_only=True), start=1
    ):
        cols: dict[str, int] = {}
        for c_idx, val in enumerate(row):
            label = _norm_text(val).lower()
            if not label:
                continue
            if label == "isin":
                cols["isin"] = c_idx
            elif (
                "name of the instrument" in label
                or "company/issuer/instrument" in label
            ):
                cols["instrument_name"] = c_idx
            elif "industry" in label and "rating" in label:
                cols["industry"] = c_idx
            elif ("market" in label and "value" in label) or (
                "exposure/market" in label
            ):
                cols["market_value"] = c_idx
            elif "% to nav" in label or "% to aum" in label or "% to net" in label:
                cols["weight"] = c_idx

        if {"isin", "instrument_name", "weight"}.issubset(cols):
            return r_idx, cols

    raise ValidationError(f"Sheet {ws.title!r}: could not locate holdings header row")


def _extract_as_of_date(
    ws: Any,
    header_row: int,
    patterns: list[str],
    fund_id: str,
) -> pd.Timestamp:
    """Extract and normalize the portfolio as-of date from metadata rows above the header."""
    for row in ws.iter_rows(min_row=1, max_row=max(1, header_row - 1), values_only=True):
        for val in row:
            if isinstance(val, (datetime, date)):
                return pd.Timestamp(val).normalize()

        joined = " ".join(_norm_text(v) for v in row if v is not None)
        if not joined:
            continue
        for pat in patterns:
            match = re.search(pat, joined, flags=re.IGNORECASE)
            if not match:
                continue
            if match.lastindex and match.lastindex >= 1:
                raw_date = match.group(1).replace(",", ", ")
                parsed = pd.to_datetime(raw_date, errors="coerce")
                if not pd.isna(parsed):
                    return pd.Timestamp(parsed).normalize()

    raise ValidationError(f"Fund {fund_id}: unable to extract portfolio as-of date")


def _is_grand_total_row(row_texts: list[str], markers: list[str]) -> bool:
    """Return True if any non-empty leading text cell matches a grand total marker."""
    for txt in row_texts:
        low = txt.lower()
        if any(low == m or low.startswith(m) for m in markers):
            return True
    return False


def _is_subtotal_row(row_texts: list[str]) -> bool:
    """Return True if the row is a section subtotal or total row."""
    for txt in row_texts:
        low = txt.lower()
        if any(low == p or low.startswith(f"{p} ") for p in _SUBTOTAL_PREFIXES):
            return True
    return False


def _is_section_header_label(label: str) -> bool:
    """Return True if label matches a known AMC section or subsection header."""
    low = label.lower().strip()
    if not low:
        return False
    if low == "equity":
        return True
    return any(low.startswith(p) for p in _SECTION_HEADER_PREFIXES)


def _is_numeric(val: Any) -> bool:
    """Return True if val can be parsed as a finite float."""
    if val is None or isinstance(val, bool):
        return False
    if isinstance(val, (int, float)):
        return pd.notna(val)
    try:
        float(str(val).strip())
        return True
    except ValueError:
        return False


def detect_weight_scale(
    rows_with_cells: list[tuple[int, list[Any]]],
    cols: dict[str, int],
    grand_total_markers: list[str],
    fund_id: str,
) -> tuple[float, int | None, float | None]:
    """Detect whether weight column is percent (divide by 100) or decimal (divide by 1).

    Uses Grand Total weight, Excel cell number_format across all numeric rows, and
    the sum of detail weights — never a single data row.
    """
    isin_col = cols["isin"]
    name_col = cols["instrument_name"]
    w_col = cols["weight"]
    mv_col = cols.get("market_value")

    grand_total_idx: int | None = None
    grand_total_weight: float | None = None
    grand_total_mv: float | None = None
    percent_fmt_count = 0
    numeric_fmt_count = 0
    detail_sum = 0.0
    detail_count = 0

    for pos, (r_idx, cells) in enumerate(rows_with_cells):
        vals = [c.value for c in cells]
        row_texts = [_norm_text(v) for v in vals[:6] if _norm_text(v)]
        if not row_texts:
            continue

        if _is_grand_total_row(row_texts, grand_total_markers):
            grand_total_idx = pos
            w_val = vals[w_col] if w_col < len(vals) else None
            if _is_numeric(w_val):
                grand_total_weight = float(w_val)
            if mv_col is not None and mv_col < len(vals) and _is_numeric(vals[mv_col]):
                grand_total_mv = float(vals[mv_col])
            break

        if _is_subtotal_row(row_texts):
            continue

        isin_val = _norm_text(vals[isin_col]) if isin_col < len(vals) else ""
        name_val = _norm_text(vals[name_col]) if name_col < len(vals) else ""
        if not ISIN_PATTERN.match(isin_val) and _is_section_header_label(name_val or isin_val):
            continue

        if w_col < len(cells):
            cell = cells[w_col]
            if _is_numeric(cell.value):
                detail_sum += float(cell.value)
                detail_count += 1
                fmt = str(cell.number_format or "")
                if "%" in fmt:
                    percent_fmt_count += 1
                else:
                    numeric_fmt_count += 1

    if detail_count == 0 and grand_total_weight is None:
        raise ValidationError(f"Fund {fund_id}: no numeric weights found to infer scale")

    gt_scale: float | None = None
    if grand_total_weight is not None:
        if 50.0 <= abs(grand_total_weight) <= 150.0:
            gt_scale = 100.0
        elif 0.5 <= abs(grand_total_weight) <= 1.5:
            gt_scale = 1.0

    sum_scale: float | None = None
    if detail_count > 0:
        if 50.0 <= abs(detail_sum) <= 150.0:
            sum_scale = 100.0
        elif 0.5 <= abs(detail_sum) <= 1.5:
            sum_scale = 1.0

    if gt_scale is not None and sum_scale is not None and gt_scale != sum_scale:
        raise ValidationError(
            f"Fund {fund_id}: conflicting weight scale between Grand Total "
            f"({grand_total_weight}) and detail sum ({detail_sum})"
        )

    if gt_scale is not None:
        scale = gt_scale
    elif sum_scale is not None:
        scale = sum_scale
    elif percent_fmt_count > numeric_fmt_count:
        scale = 1.0
    else:
        raise ValidationError(
            f"Fund {fund_id}: ambiguous weight scale (gt={grand_total_weight}, sum={detail_sum})"
        )

    return scale, grand_total_idx, grand_total_mv


def classify_asset_type(
    main_section: str,
    sub_section: str,
    instrument_name: str,
    isin: str,
) -> str:
    """Classify a holding row into one of the seven PRD asset_type categories."""
    sec = f"{main_section} {sub_section}".lower()
    inst = instrument_name.lower()
    isin_clean = isin.strip().upper()

    if (
        "covered call" in inst
        or "$$" in inst
        or "future" in inst
        or "derivative" in sec
    ):
        return "derivative"

    if "reit" in sec or "invit" in sec or re.search(r"\b(reit|invit)\b", inst):
        return "reit_invit"

    if "foreign" in sec or (
        ISIN_PATTERN.match(isin_clean) and not isin_clean.startswith("IN")
    ):
        return "foreign_equity"

    if (
        any(
            tok in sec
            for tok in (
                "reverse repo",
                "treps",
                "triparty",
                "net current",
                "net receivable",
                "cash margin",
                "margin amount",
            )
        )
        or any(
            tok in inst
            for tok in (
                "treps",
                "triparty",
                "tri-party",
                "trp_",
                "net current",
                "net receivable",
                "cash margin",
                "margin amount",
            )
        )
    ):
        return "cash"

    if (
        "mutual fund" in sec
        or "alternative investment" in sec
        or isin_clean.startswith("INF")
    ):
        return "other"

    if (
        any(
            tok in sec
            for tok in (
                "debt",
                "government",
                "preference share",
                "certificate of deposit",
                "commercial paper",
                "treasury bill",
                "tbill",
                "securitized",
                "securitised",
                "term deposit",
            )
        )
        or isin_clean.startswith("IN00")
    ):
        return "debt"

    if "equity" in sec or "arbitrage" in sec:
        return "domestic_equity"

    return "other"


def parse_fund_holdings(
    fund_id: str,
    xlsx_path: Path | str,
    amc_cfg: dict[str, Any],
    aliases: list[str],
    small_weight_tokens: set[str],
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Parse one AMC holdings workbook into clean holdings rows and excluded-row logs."""
    path = Path(xlsx_path)
    if not path.exists():
        raise FileNotFoundError(f"Holdings file missing for {fund_id}: {path}")

    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        sheet_name = resolve_scheme_sheet(wb, aliases, amc_cfg, fund_id=fund_id)
        ws = wb[sheet_name]
        max_hdr_rows = int(amc_cfg.get("header_search_max_rows", 15))
        header_row, cols = _find_header_columns(ws, max_rows=max_hdr_rows)
        as_of_date = _extract_as_of_date(
            ws, header_row, amc_cfg.get("as_of_date_patterns", []), fund_id=fund_id
        )

        # Read rows after header once for scale detection and parsing
        body_rows: list[tuple[int, list[Any]]] = [
            (r_idx, list(row))
            for r_idx, row in enumerate(
                ws.iter_rows(min_row=header_row + 1, values_only=False),
                start=header_row + 1,
            )
        ]

        markers = [m.lower() for m in amc_cfg.get("grand_total_markers", [])]
        scale, grand_total_idx, grand_total_mv = detect_weight_scale(
            body_rows, cols, markers, fund_id=fund_id
        )

        isin_col = cols["isin"]
        name_col = cols["instrument_name"]
        ind_col = cols.get("industry")
        mv_col = cols.get("market_value")
        w_col = cols["weight"]

        holdings: list[dict[str, Any]] = []
        excluded: list[dict[str, Any]] = []
        main_section = ""
        sub_section = ""

        def _log_excl(r_idx: int, label: str, isin_val: str, raw_w: Any, reason: str) -> None:
            excluded.append(
                {
                    "fund_id": fund_id,
                    "row_number": r_idx,
                    "instrument_name": label,
                    "isin": isin_val,
                    "raw_weight": "" if raw_w is None else str(raw_w),
                    "reason": reason,
                }
            )

        for pos, (r_idx, cells) in enumerate(body_rows):
            vals = [c.value for c in cells]
            non_empty = [_norm_text(v) for v in vals if _norm_text(v)]
            if not non_empty:
                continue

            isin_raw = _norm_text(vals[isin_col]) if isin_col < len(vals) else ""
            name_raw = _norm_text(vals[name_col]) if name_col < len(vals) else ""
            ind_raw = (
                _norm_text(vals[ind_col])
                if ind_col is not None and ind_col < len(vals)
                else ""
            )
            mv_raw = vals[mv_col] if mv_col is not None and mv_col < len(vals) else None
            w_raw = vals[w_col] if w_col < len(vals) else None

            if grand_total_idx is not None and pos == grand_total_idx:
                _log_excl(
                    r_idx,
                    name_raw or isin_raw or non_empty[0],
                    isin_raw,
                    w_raw,
                    "grand_total_row",
                )
                continue

            if grand_total_idx is not None and pos > grand_total_idx:
                _log_excl(
                    r_idx,
                    name_raw or isin_raw or non_empty[0],
                    isin_raw,
                    w_raw,
                    "post_grand_total_disclosure",
                )
                continue

            leading_texts = [_norm_text(v) for v in vals[:6] if _norm_text(v)]
            if _is_subtotal_row(leading_texts):
                _log_excl(
                    r_idx,
                    name_raw or isin_raw or leading_texts[0],
                    isin_raw,
                    w_raw,
                    "subtotal_or_total_row",
                )
                continue

            w_str = _norm_text(w_raw).lower()
            mv_str = _norm_text(mv_raw).lower()
            is_small_token = _norm_text(w_raw) in small_weight_tokens
            has_numeric_w = _is_numeric(w_raw)
            has_numeric_mv = _is_numeric(mv_raw)

            if w_str == "nil" or mv_str == "nil":
                _log_excl(
                    r_idx,
                    name_raw or isin_raw or leading_texts[0],
                    isin_raw,
                    w_raw,
                    "nil_section_placeholder",
                )
                continue

            # Section header row: either no numeric values (without a valid ISIN), or known section label with inline subtotal
            has_valid_isin = bool(ISIN_PATTERN.match(isin_raw))
            section_label = name_raw or isin_raw or leading_texts[0]
            is_known_section = not has_valid_isin and _is_section_header_label(section_label)
            if is_known_section or (not has_valid_isin and not has_numeric_w and not is_small_token and not has_numeric_mv):
                label = section_label
                low_label = label.lower()
                if any(
                    k in low_label
                    for k in (
                        "equity & equity",
                        "foreign investments",
                        "foreign securities",
                        "debt instruments",
                        "money market",
                        "others",
                    )
                ):
                    main_section = label
                    sub_section = ""
                else:
                    sub_section = label
                reason = "section_header_with_subtotal" if (has_numeric_w or has_numeric_mv) else "section_header"
                _log_excl(r_idx, label, "", w_raw, reason)
                continue

            # Compute decimal weight
            if has_numeric_w:
                weight = float(w_raw) / scale
            elif is_small_token:
                if has_numeric_mv and grand_total_mv and grand_total_mv > 0:
                    weight = float(mv_raw) / float(grand_total_mv)
                else:
                    weight = 0.0
                logger.info(
                    "Fund %s row %d (%s): resolved small-weight token %r using market value -> %.8f",
                    fund_id,
                    r_idx,
                    name_raw,
                    _norm_text(w_raw),
                    weight,
                )
            else:
                _log_excl(
                    r_idx,
                    name_raw or isin_raw or leading_texts[0],
                    isin_raw,
                    w_raw,
                    "unparseable_weight",
                )
                continue

            instrument_name = name_raw or isin_raw or sub_section or main_section
            asset_type = classify_asset_type(
                main_section, sub_section, instrument_name, isin_raw
            )

            holdings.append(
                {
                    "fund_id": fund_id,
                    "as_of_date": as_of_date,
                    "isin": isin_raw.upper(),
                    "instrument_name": instrument_name,
                    "industry": ind_raw,
                    "asset_type": asset_type,
                    "weight": float(weight),
                }
            )
    finally:
        wb.close()

    if not holdings:
        raise ValidationError(f"Fund {fund_id}: parsed zero holding rows")

    for rec in excluded:
        logger.info(
            "Excluded row [%s R%s] %r: %s",
            rec["fund_id"],
            rec["row_number"],
            rec["instrument_name"],
            rec["reason"],
        )

    df = pd.DataFrame(holdings)
    df = aggregate_duplicate_isins(df)
    return df, excluded


def aggregate_duplicate_isins(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate duplicate non-blank ISIN rows within a fund while preserving cash/derivative rows."""
    if df.empty:
        return df

    blank_mask = df["isin"].fillna("").astype(str).str.strip() == ""
    blank_rows = df[blank_mask].copy()
    isin_rows = df[~blank_mask].copy()

    if isin_rows.empty:
        return df.reset_index(drop=True)

    # Check if any duplicate (fund_id, isin) has conflicting asset_type
    dup_groups = isin_rows[isin_rows.duplicated(subset=["fund_id", "isin"], keep=False)]
    if not dup_groups.empty:
        for (fid, isin), grp in dup_groups.groupby(["fund_id", "isin"]):
            if grp["asset_type"].nunique() > 1:
                raise ValidationError(
                    f"Fund {fid}: duplicate ISIN {isin} has conflicting asset_types "
                    f"{grp['asset_type'].unique().tolist()}"
                )
            logger.warning(
                "Fund %s: aggregating %d rows for duplicate ISIN %s",
                fid,
                len(grp),
                isin,
            )

    agg_isin = (
        isin_rows.groupby(["fund_id", "as_of_date", "isin", "asset_type"], as_index=False, sort=False)
        .agg(
            instrument_name=("instrument_name", "first"),
            industry=("industry", "first"),
            weight=("weight", "sum"),
        )
    )
    combined = pd.concat([agg_isin, blank_rows], ignore_index=True)
    return combined[
        ["fund_id", "as_of_date", "isin", "instrument_name", "industry", "asset_type", "weight"]
    ]


def load_amfi_marketcap(amfi_cfg: dict[str, Any]) -> pd.DataFrame:
    """Load AMFI market cap list and assign Large/Mid/Small Cap strictly from rank."""
    path = Path(amfi_cfg["path"])
    if not path.exists():
        raise FileNotFoundError(f"AMFI market cap file not found: {path}")

    df = pd.read_excel(
        path,
        sheet_name=amfi_cfg["sheet_name"],
        header=int(amfi_cfg["header_row"]) - 1,
    )
    isin_col = str(amfi_cfg["isin_column"])
    rank_col = str(amfi_cfg["rank_column"])
    comp_col = str(amfi_cfg["company_column"])

    out = pd.DataFrame(
        {
            "isin": df[isin_col].astype(str).str.strip().str.upper(),
            "amfi_company_name": df[comp_col].astype(str).str.strip(),
            "amfi_rank": pd.to_numeric(df[rank_col], errors="coerce"),
        }
    )
    out = out[out["isin"].str.match(ISIN_PATTERN, na=False)].copy()
    if out["amfi_rank"].isna().any():
        raise ValidationError("AMFI market cap file contains invalid numeric ranks")
    out["amfi_rank"] = out["amfi_rank"].astype(int)
    if out["isin"].duplicated().any():
        raise ValidationError("AMFI market cap file contains duplicate ISINs")

    def _bucket(rank: int) -> str:
        if rank <= 100:
            return "Large Cap"
        if rank <= 250:
            return "Mid Cap"
        return "Small Cap"

    out["market_cap"] = out["amfi_rank"].apply(_bucket)
    return out.reset_index(drop=True)


def join_market_cap(holdings_df: pd.DataFrame, amfi_df: pd.DataFrame) -> pd.DataFrame:
    """Join AMFI market cap onto holdings strictly by ISIN, never by company name."""
    amfi_lookup = amfi_df[["isin", "market_cap", "amfi_rank"]].drop_duplicates("isin")
    merged = holdings_df.merge(amfi_lookup, on="isin", how="left")

    def _resolve_mcap(row: pd.Series) -> str:
        atype = row["asset_type"]
        if atype == "foreign_equity":
            return "Foreign"
        if atype != "domestic_equity":
            return "Non-Equity"
        if pd.notna(row["market_cap"]) and str(row["market_cap"]).strip() != "":
            return str(row["market_cap"])
        return "Unclassified"

    merged["market_cap"] = merged.apply(_resolve_mcap, axis=1)
    merged["amfi_rank"] = merged.apply(
        lambda r: int(r["amfi_rank"])
        if r["asset_type"] == "domestic_equity" and pd.notna(r["amfi_rank"])
        else pd.NA,
        axis=1,
    )
    return merged[CLEAN_HOLDINGS_COLUMNS]


def ingest_tri_file(
    csv_path: Path | str,
    benchmark_id: str,
    tri_cfg: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Read and validate one benchmark TRI CSV, ensuring it is Total Returns (not price index)."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"TRI CSV missing for {benchmark_id}: {path}")

    raw = pd.read_csv(path)
    raw.columns = [str(c).strip() for c in raw.columns]

    date_col = str(tri_cfg["date_column"])
    val_col = str(tri_cfg["value_column"])
    if val_col not in raw.columns:
        raise ValidationError(
            f"Benchmark {benchmark_id}: required column {val_col!r} missing in {path.name} "
            f"(found columns: {list(raw.columns)}). Cannot verify Total Returns Index."
        )
    if date_col not in raw.columns:
        raise ValidationError(
            f"Benchmark {benchmark_id}: date column {date_col!r} missing in {path.name}"
        )

    parsed_dates = pd.Series(pd.NaT, index=raw.index, dtype="datetime64[ns]")
    raw_date_str = raw[date_col].astype(str).str.strip()
    for fmt in tri_cfg.get("date_formats", ["%d %b %Y"]):
        mask = parsed_dates.isna()
        if not mask.any():
            break
        parsed_dates.loc[mask] = pd.to_datetime(
            raw_date_str.loc[mask], format=fmt, errors="coerce"
        )

    clean = pd.DataFrame(
        {
            "benchmark_id": benchmark_id,
            "date": parsed_dates.dt.normalize(),
            "tri": pd.to_numeric(raw[val_col], errors="coerce"),
        }
    )
    clean = clean.sort_values("date").reset_index(drop=True)
    summary = validate_tri_dataframe(
        clean,
        benchmark_id,
        gap_threshold_days=int(tri_cfg.get("gap_threshold_days", 7)),
    )
    return clean, summary


def run_ingestion(
    *,
    funds_config_path: Path | str = Path("config/funds.yaml"),
    ingestion_config_path: Path | str = Path("config/ingestion.yaml"),
    clean_dir: Path | str = Path("data/clean"),
) -> dict[str, Any]:
    """Run full Phase 2 ingestion & validation pipeline and save clean outputs."""
    funds = load_fund_configs(funds_config_path)
    ing_cfg = load_ingestion_config(ingestion_config_path)
    amc_layouts = ing_cfg["amc_layouts"]
    fund_sources = ing_cfg["fund_sources"]
    small_tokens = set(ing_cfg.get("small_weight_tokens", []))

    all_holdings: list[pd.DataFrame] = []
    all_excluded: list[dict[str, Any]] = []

    for fund in funds:
        if fund.fund_id not in fund_sources:
            raise ValidationError(f"No ingestion mapping for fund_id={fund.fund_id!r}")
        src = fund_sources[fund.fund_id]
        amc_cfg = amc_layouts[src["amc"]]
        df_fund, excl = parse_fund_holdings(
            fund.fund_id,
            src["raw_file"],
            amc_cfg,
            list(src["scheme_name_aliases"]),
            small_tokens,
        )
        all_holdings.append(df_fund)
        all_excluded.extend(excl)

    holdings_df = pd.concat(all_holdings, ignore_index=True)
    amfi_df = load_amfi_marketcap(ing_cfg["amfi"])
    enriched_df = join_market_cap(holdings_df, amfi_df)

    expected_ids = [f.fund_id for f in funds]
    as_of_date = validate_holdings(enriched_df, expected_fund_ids=expected_ids)

    excluded_df = pd.DataFrame(
        all_excluded,
        columns=["fund_id", "row_number", "instrument_name", "isin", "raw_weight", "reason"],
    )

    # Ingest & validate all referenced TRI benchmarks
    tri_cfg = ing_cfg["tri"]
    tri_dir = Path(tri_cfg["dir"])
    benchmark_ids = sorted({f.benchmark_id for f in funds})
    tri_reports: list[dict[str, Any]] = []
    clean_root = Path(clean_dir)
    clean_tri_dir = clean_root / "tri"
    clean_root.mkdir(parents=True, exist_ok=True)
    clean_tri_dir.mkdir(parents=True, exist_ok=True)

    for bid in benchmark_ids:
        tri_df, tri_summary = ingest_tri_file(tri_dir / f"{bid}.csv", bid, tri_cfg)
        tri_reports.append(tri_summary)
        tri_out = tri_df.copy()
        tri_out["date"] = tri_out["date"].dt.strftime("%Y-%m-%d")
        tri_out.to_csv(clean_tri_dir / f"{bid}.csv", index=False)

    # Save clean holdings & excluded log
    out_holdings = enriched_df.copy()
    out_holdings["as_of_date"] = out_holdings["as_of_date"].dt.strftime("%Y-%m-%d")
    out_holdings.to_csv(clean_root / "holdings.csv", index=False)
    out_holdings.to_parquet(clean_root / "holdings.parquet", index=False)
    excluded_df.to_csv(clean_root / "excluded_rows.csv", index=False)

    fund_report = build_fund_validation_report(enriched_df, excluded_df)
    return {
        "as_of_date": as_of_date.strftime("%Y-%m-%d"),
        "holdings": enriched_df,
        "excluded": excluded_df,
        "fund_report": fund_report,
        "tri_reports": tri_reports,
    }
