"""Streamlit UI for InsideFund — Mutual Fund Look-Through Analyzer."""

from __future__ import annotations

import html
import importlib
import inspect
import json
import os
import sys
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.cashflows import (
    build_sip_transactions,
    evaluate_portfolio_cashflows,
    get_latest_common_nav_date,
)
from src.exposure import compute_exposure_breakdown
from src.insights import build_facts_json, generate_ai_insights
from src.overlap import compute_overlap_matrix, get_common_stocks, rank_similar_pairs
from src.performance import compute_fund_performance
from src.scenarios import (
    STRESS_ASSUMPTION,
    WHAT_IF_DISCLOSURE,
    compute_stress_test,
    compute_what_if_exclusion,
    search_stock_exposure,
)
from src.chat import answer_portfolio_question

# Guard against stale sys.modules if Streamlit hot-reloads app.py without a full server restart.
if not hasattr(sys.modules["src.scenarios"], "compute_portfolio_value_on_date"):
    _scen_mod = importlib.reload(sys.modules["src.scenarios"])
    compute_stress_test = _scen_mod.compute_stress_test
    compute_what_if_exclusion = _scen_mod.compute_what_if_exclusion
    search_stock_exposure = _scen_mod.search_stock_exposure
if "fallback_models" not in inspect.signature(generate_ai_insights).parameters:
    _ins_mod = importlib.reload(sys.modules["src.insights"])
    build_facts_json = _ins_mod.build_facts_json
    generate_ai_insights = _ins_mod.generate_ai_insights
if (
    "fallback_models" not in inspect.signature(answer_portfolio_question).parameters
    or "nav_by_fund" not in inspect.signature(answer_portfolio_question).parameters
):
    _chat_mod = importlib.reload(sys.modules["src.chat"])
    answer_portfolio_question = _chat_mod.answer_portfolio_question
from ui_helpers import (
    format_inr,
    format_inr_exact,
    format_pct,
    format_ratio,
    generate_rule_based_findings,
    load_workspace_data,
    parse_uploaded_transactions_bytes,
    prepare_exposure_export_csv,
)

st.set_page_config(
    page_title="InsideFund — Mutual Fund Look-Through",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="collapsed",
)

PAGES = [
    "Portfolio",
    "Exposure",
    "Overlap",
    "Risk and Returns",
    "What-If & Stress",
    "Portfolio Q&A",
    "Data and Method",
]

SHORT_LABELS = {
    "icici_lc": "ICICI Large Cap",
    "nippon_lc": "Nippon Large Cap",
    "ppfas_fc": "PPFAS Flexi Cap",
    "hdfc_fc": "HDFC Flexi Cap",
    "hdfc_mc": "HDFC Mid Cap",
    "nippon_mc": "Nippon Mid Cap",
    "nippon_sc": "Nippon Small Cap",
    "sbi_sc": "SBI Small Cap",
    "sbi_elss": "SBI ELSS",
    "hdfc_n50": "HDFC Nifty 50",
}

ASSET_TYPE_LABELS = {
    "domestic_equity": "Domestic Equity",
    "foreign_equity": "Foreign Equity",
    "reit_invit": "REITs / InvITs",
    "debt": "Debt & T-Bills",
    "cash": "Cash / TREPS",
    "derivative": "Derivatives",
    "other": "Other (MF Units)",
}

FINDING_TAGS = ["RETURN", "LEADERS", "CONCENTRATION", "MIX", "OVERLAP"]

PALETTE = ["#2563EB", "#0D9488", "#F59E0B", "#64748B", "#7C3AED", "#10B981"]


def _inject_custom_css() -> None:
    """Inject modern fintech typography, hero banner, open/closed control bar, KPI grid, and card styles."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        }
        .block-container {
            padding-top: 1.0rem;
            padding-bottom: 2.5rem;
            max-width: 1360px;
        }
        /* Vertical open/close sidebar controls styling */
        header[data-testid="stHeader"] {
            background: transparent;
        }
        button[data-testid="stExpandSidebarButton"] {
            background: #FFFFFF;
            border: 1px solid #CBD5E1;
            border-radius: 999px;
            padding: 0.25rem 0.75rem;
            box-shadow: 0 2px 6px rgba(15, 23, 42, 0.08);
            color: #0F172A;
            gap: 0.35rem;
        }
        button[data-testid="stExpandSidebarButton"]::after {
            content: "Portfolio Controls";
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 0.80rem;
            font-weight: 700;
            color: #0F172A;
        }
        section[data-testid="stSidebar"] {
            background-color: #FFFFFF;
            border-right: 1px solid #E2E8F0;
        }
        .sidebar-brand {
            background: linear-gradient(135deg, #EFF6FF 0%, #F0FDFA 100%);
            border: 1px solid #DBEAFE;
            border-radius: 12px;
            padding: 0.85rem 0.95rem;
            margin-bottom: 0.9rem;
        }
        .sidebar-brand-title {
            font-size: 1.02rem;
            font-weight: 800;
            color: #0F172A;
            margin: 0;
        }
        .sidebar-brand-sub {
            font-size: 0.77rem;
            color: #475569;
            margin: 0.2rem 0 0 0;
        }
        /* Hero banner */
        .hero-banner {
            background: linear-gradient(135deg, #0B132B 0%, #1E3A8A 55%, #0F766E 100%);
            border-radius: 16px;
            padding: 1.35rem 1.65rem;
            color: #FFFFFF;
            margin-bottom: 0.75rem;
            box-shadow: 0 10px 28px rgba(11, 19, 43, 0.14);
        }
        .hero-top {
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 0.75rem;
        }
        .hero-brand {
            display: flex;
            align-items: center;
            gap: 0.7rem;
        }
        .hero-logo {
            background: rgba(255, 255, 255, 0.16);
            border: 1px solid rgba(255, 255, 255, 0.28);
            border-radius: 11px;
            width: 40px;
            height: 40px;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            font-weight: 800;
            font-size: 1.05rem;
            letter-spacing: -0.02em;
            color: #FFFFFF;
        }
        .hero-title {
            font-size: 1.65rem;
            font-weight: 800;
            margin: 0;
            letter-spacing: -0.03em;
            color: #FFFFFF;
            line-height: 1.1;
        }
        .hero-tagline {
            font-size: 0.78rem;
            font-weight: 600;
            color: rgba(191, 219, 254, 0.95);
            letter-spacing: 0.03em;
            text-transform: uppercase;
            margin: 0.1rem 0 0 0;
        }
        .hero-sub {
            font-size: 0.92rem;
            color: rgba(241, 245, 249, 0.92);
            margin: 0.55rem 0 0.85rem 0;
        }
        .hero-pills {
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
        }
        .hero-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            background: rgba(255, 255, 255, 0.13);
            border: 1px solid rgba(255, 255, 255, 0.22);
            border-radius: 999px;
            padding: 0.24rem 0.75rem;
            font-size: 0.78rem;
            color: #F8FAFC;
        }
        .hero-pill strong {
            color: #FFFFFF;
            font-weight: 700;
        }
        .hero-pill.warn {
            background: rgba(245, 158, 11, 0.24);
            border-color: rgba(253, 230, 138, 0.48);
            color: #FEF3C7;
        }
        /* Open/Closed Control Bar styling */
        div[data-testid="stExpander"] {
            background-color: #FFFFFF;
            border: 1px solid #CBD5E1;
            border-radius: 12px;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
            margin-bottom: 0.75rem;
        }
        div[data-testid="stExpander"] summary {
            font-weight: 600;
            color: #0F172A;
        }
        /* Top segmented control pill styling */
        div[data-testid="stSegmentedControl"] {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 0.25rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
            margin-bottom: 0.5rem;
        }
        /* Uniform KPI cards */
        .kpi-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(185px, 1fr));
            gap: 0.85rem;
            margin: 0.25rem 0 1.15rem 0;
        }
        .kpi-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-top: 3px solid #2563EB;
            border-radius: 12px;
            padding: 0.95rem 1.05rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            min-height: 110px;
        }
        .kpi-card.teal { border-top-color: #0D9488; }
        .kpi-card.emerald { border-top-color: #10B981; }
        .kpi-card.amber { border-top-color: #F59E0B; }
        .kpi-card.slate { border-top-color: #64748B; }
        .kpi-label {
            font-size: 0.75rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.045em;
            color: #64748B;
            margin-bottom: 0.3rem;
        }
        .kpi-value {
            font-size: 1.52rem;
            font-weight: 800;
            font-variant-numeric: tabular-nums;
            color: #0F172A;
            line-height: 1.15;
            margin-bottom: 0.3rem;
        }
        .kpi-sub {
            font-size: 0.78rem;
            font-weight: 500;
            color: #475569;
        }
        .kpi-sub.pos {
            color: #047857;
            font-weight: 600;
        }
        .kpi-sub.neg {
            color: #B91C1C;
            font-weight: 600;
        }
        /* Finding cards & header badge */
        .findings-head {
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 0.5rem;
            margin-bottom: 0.65rem;
        }
        .findings-title {
            font-size: 1.15rem;
            font-weight: 700;
            color: #0F172A;
            margin: 0;
        }
        .source-badge {
            display: inline-flex;
            align-items: center;
            background: #F1F5F9;
            border: 1px solid #CBD5E1;
            border-radius: 999px;
            padding: 0.20rem 0.7rem;
            font-size: 0.75rem;
            font-weight: 600;
            color: #334155;
        }
        .source-badge.ai {
            background: #ECFDF5;
            border-color: #A7F3D0;
            color: #065F46;
        }
        .finding-row {
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 0.68rem 0.95rem;
            margin-bottom: 0.48rem;
            display: flex;
            align-items: flex-start;
            gap: 0.75rem;
            font-size: 0.91rem;
            line-height: 1.45;
            color: #1E293B;
        }
        .finding-tag {
            flex-shrink: 0;
            background: #DBEAFE;
            color: #1E40AF;
            font-size: 0.69rem;
            font-weight: 800;
            letter-spacing: 0.05em;
            border-radius: 6px;
            padding: 0.20rem 0.50rem;
            margin-top: 0.12rem;
            min-width: 104px;
            text-align: center;
        }
        /* Card containers */
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #FFFFFF;
            border-radius: 14px !important;
            border-color: #E2E8F0 !important;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_kpi_cards(cards: list[dict[str, str]]) -> None:
    """Render a responsive grid of uniform-height KPI cards."""
    parts = ['<div class="kpi-grid">']
    for c in cards:
        accent = html.escape(c.get("accent", ""))
        label = html.escape(c["label"])
        value = html.escape(c["value"])
        sub = html.escape(c.get("sub", ""))
        sub_cls = html.escape(c.get("sub_cls", ""))
        parts.append(
            f'<div class="kpi-card {accent}">'
            f'  <div class="kpi-label">{label}</div>'
            f'  <div class="kpi-value">{value}</div>'
            f'  <div class="kpi-sub {sub_cls}">{sub}</div>'
            f"</div>"
        )
    parts.append("</div>")
    st.markdown("\n".join(parts), unsafe_allow_html=True)


def _style_plotly(fig: go.Figure, *, height: int = 380) -> go.Figure:
    """Apply consistent transparent canvas, clean gridlines, and non-overlapping legend/title."""
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Plus Jakarta Sans, sans-serif", color="#0F172A", size=12),
        title=dict(font=dict(size=15, color="#0F172A"), y=0.97, yanchor="top"),
        margin=dict(l=14, r=18, t=72, b=20),
        height=height,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="left",
            x=0,
            title_text="",
        ),
    )
    fig.update_xaxes(showgrid=False, linecolor="#CBD5E1")
    fig.update_yaxes(gridcolor="#F1F5F9", zerolinecolor="#CBD5E1")
    return fig


def _get_gemini_api_key() -> str | None:
    """Read GEMINI_API_KEY from Streamlit secrets or environment without failing if absent."""
    try:
        key = st.secrets.get("GEMINI_API_KEY")
        if key:
            return str(key).strip()
    except Exception:
        pass
    env_key = os.environ.get("GEMINI_API_KEY")
    return env_key.strip() if env_key else None


@st.cache_data(show_spinner="Loading clean holdings, NAVs, and benchmark TRI...")
def get_cached_workspace_data() -> dict[str, Any]:
    """Load and cache workspace datasets from data/clean/ and config/funds.yaml."""
    return load_workspace_data()


@st.cache_data(show_spinner=False)
def get_cached_overlap_matrix(
    _holdings_df: pd.DataFrame,
    fund_ids: tuple[str, ...],
) -> pd.DataFrame:
    """Compute and cache the 10x10 pairwise equity overlap matrix."""
    return compute_overlap_matrix(_holdings_df, list(fund_ids))


@st.cache_data(show_spinner=False)
def get_cached_sip_portfolio(
    sip_items: tuple[tuple[str, float], ...],
    sip_months: int,
    holdings_as_of: str,
    _nav_by_fund: dict[str, pd.DataFrame],
    _tri_by_bench: dict[str, pd.DataFrame],
    _fund_to_bench: dict[str, str],
) -> tuple[dict[str, Any], pd.Timestamp]:
    """Build SIP transactions, evaluate cash flows & XIRR, and cache by SIP inputs."""
    sip_map = dict(sip_items)
    txns_df, val_dt = build_sip_transactions(
        _nav_by_fund,
        sip_amounts=sip_map,
        months=sip_months,
    )
    port_res = evaluate_portfolio_cashflows(
        txns_df,
        _nav_by_fund,
        _tri_by_bench,
        _fund_to_bench,
        valuation_date=val_dt,
    )
    return port_res, val_dt


@st.cache_data(show_spinner=False)
def get_cached_csv_portfolio(
    csv_bytes: bytes,
    _txns_df: pd.DataFrame,
    _nav_by_fund: dict[str, pd.DataFrame],
    _tri_by_bench: dict[str, pd.DataFrame],
    _fund_to_bench: dict[str, str],
) -> tuple[dict[str, Any], pd.Timestamp]:
    """Evaluate uploaded transaction CSV cash flows and cache by raw CSV bytes."""
    active_ids = sorted(_txns_df["fund_id"].unique().tolist())
    active_navs = {fid: _nav_by_fund[fid] for fid in active_ids}
    active_f2b = {fid: _fund_to_bench[fid] for fid in active_ids}
    val_dt = get_latest_common_nav_date(active_navs)
    port_res = evaluate_portfolio_cashflows(
        _txns_df,
        active_navs,
        _tri_by_bench,
        active_f2b,
        valuation_date=val_dt,
    )
    return port_res, val_dt


@st.cache_data(show_spinner=False)
def get_cached_exposure_breakdown(
    weights_items: tuple[tuple[str, float], ...],
    total_portfolio_value: float,
    holdings_as_of: str,
    _holdings_df: pd.DataFrame,
) -> dict[str, Any]:
    """Compute and cache look-through stock/sector/market-cap/asset exposures."""
    return compute_exposure_breakdown(
        _holdings_df,
        dict(weights_items),
        total_portfolio_value=total_portfolio_value,
    )


@st.cache_data(show_spinner="Computing fund vs benchmark risk & return metrics...")
def get_cached_performance_all(
    fund_ids: tuple[str, ...],
    _fund_to_bench: dict[str, str],
    _nav_by_fund: dict[str, pd.DataFrame],
    _tri_by_bench: dict[str, pd.DataFrame],
    rf: float | None,
    risk_window_years: int,
    end_date_iso: str,
) -> dict[str, dict[str, Any]]:
    """Compute and cache performance & risk metrics across all funds."""
    end_dt = pd.Timestamp(end_date_iso)
    return {
        fid: compute_fund_performance(
            fid,
            _nav_by_fund[fid],
            _tri_by_bench[_fund_to_bench[fid]],
            rf=rf,
            risk_window_years=risk_window_years,
            end_date=end_dt,
        )
        for fid in fund_ids
    }


def get_cached_ai_insights(
    facts_json_str: str,
    template_findings: tuple[str, ...],
    model_name: str,
    fallback_models: tuple[str, ...],
    has_key: bool,
) -> dict[str, Any]:
    """Generate and session-cache 5 grounded insights (never pinning transient API failures)."""
    cache_key = (facts_json_str, model_name, fallback_models, has_key)
    cache_store = st.session_state.setdefault("_ai_insights_cache", {})
    if cache_key in cache_store:
        return cache_store[cache_key]

    facts = json.loads(facts_json_str)
    api_key = _get_gemini_api_key() if has_key else None
    res = generate_ai_insights(
        facts,
        list(template_findings),
        api_key=api_key,
        model_name=model_name,
        fallback_models=fallback_models,
    )
    if res.get("source") == "gemini" or not has_key:
        cache_store[cache_key] = res
    return res


def _render_hero_banner(
    holdings_as_of: str,
    valuation_date: str,
    mode_label: str,
    rf_decimal: float | None,
) -> None:
    """Render the InsideFund hero banner with separate holdings & valuation date badges."""
    rf_text = format_pct(rf_decimal, na_label="Not set")
    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-top">
                <div class="hero-brand">
                    <span class="hero-logo">IF</span>
                    <div>
                        <p class="hero-title">InsideFund</p>
                        <p class="hero-tagline">Mutual Fund Look-Through &amp; Overlap Analyzer</p>
                    </div>
                </div>
                <span class="hero-pill">10 Direct-Growth Funds &bull; Nifty TRI Benchmarks</span>
            </div>
            <p class="hero-sub">
                See what stocks you truly own underneath your schemes, how your SIP performed against category benchmarks, and where funds double up.
            </p>
            <div class="hero-pills">
                <span class="hero-pill"><strong>Holdings As-Of:</strong> {html.escape(holdings_as_of)}</span>
                <span class="hero-pill"><strong>NAV Valuation:</strong> {html.escape(valuation_date)}</span>
                <span class="hero-pill"><strong>Mode:</strong> {html.escape(mode_label)}</span>
                <span class="hero-pill"><strong>91D T-Bill:</strong> {html.escape(rf_text)}</span>
                <span class="hero-pill warn">Not investment advice</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_controls_drawer(data: dict[str, Any]) -> dict[str, Any]:
    """Render Portfolio Controls inside the collapsible vertical left sidebar."""
    funds = data["funds"]
    app_cfg = data["app_config"]
    defaults = app_cfg.get("defaults", {})
    default_sip = float(defaults.get("sip_amount_inr", 10000))
    default_months = int(defaults.get("sip_months", 36))

    for f in funds:
        key = f"sip_{f.fund_id}"
        if key not in st.session_state:
            st.session_state[key] = default_sip

    cfg_rf = app_cfg.get("risk_free_rate")
    if "rf_pct_input" not in st.session_state:
        st.session_state["rf_pct_input"] = (
            float(cfg_rf) * 100.0 if cfg_rf is not None else None
        )

    sip_amounts: dict[str, float] = {}
    uploaded_txns_df: pd.DataFrame | None = None
    uploaded_bytes: bytes = b""
    upload_error: str | None = None

    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
                <p class="sidebar-brand-title">Portfolio Controls</p>
                <p class="sidebar-brand-sub">Edit monthly SIPs, upload a buy/sell CSV, or set the 91D T-bill yield. Collapse anytime with &laquo;.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("**1. Cash-Flow Source**")
        input_mode = st.radio(
            "Cash-Flow Source",
            ["Monthly SIP (Default 36M)", "Upload Transactions CSV"],
            key="cashflow_mode_radio",
            label_visibility="collapsed",
        )

        if input_mode == "Monthly SIP (Default 36M)":
            if st.button(
                f"Reset all to ₹{int(default_sip):,}/mo",
                width="stretch",
            ):
                for f in funds:
                    st.session_state[f"sip_{f.fund_id}"] = default_sip
                st.rerun()

            with st.expander("Edit monthly SIP per fund (₹)", expanded=True):
                for f in funds:
                    sip_amounts[f.fund_id] = float(
                        st.number_input(
                            SHORT_LABELS.get(f.fund_id, f.scheme_name),
                            min_value=0.0,
                            step=1000.0,
                            key=f"sip_{f.fund_id}",
                            help=f.scheme_name,
                        )
                    )
        else:
            sample_csv = (
                "fund_id,date,amount,type\n"
                "icici_lc,2024-01-01,10000,buy\n"
                "hdfc_fc,2024-01-01,10000,buy\n"
                "icici_lc,2025-06-02,2000,sell\n"
            ).encode("utf-8")
            st.download_button(
                "Download sample CSV template",
                data=sample_csv,
                file_name="sample_transactions.csv",
                mime="text/csv",
                width="stretch",
            )
            uploaded = st.file_uploader(
                "Upload CSV (fund_id, date, amount, type)",
                type=["csv"],
            )
            if uploaded is None:
                upload_error = "Upload a transaction CSV in Portfolio Controls (left bar), or switch back to Monthly SIP."
            else:
                try:
                    uploaded_bytes = uploaded.getvalue()
                    uploaded_txns_df = parse_uploaded_transactions_bytes(
                        uploaded_bytes,
                        valid_fund_ids={f.fund_id for f in funds},
                    )
                except ValueError as exc:
                    upload_error = str(exc)

        st.divider()
        st.markdown("**2. Risk-Free Rate**")
        rf_pct = st.number_input(
            "91-day T-bill yield (% p.a.)",
            min_value=0.0,
            max_value=20.0,
            step=0.05,
            format="%.2f",
            placeholder="e.g. 5.60",
            key="rf_pct_input",
            help="Required for Sharpe, Sortino, and Alpha on Risk and Returns.",
        )
        st.caption("Leave blank if unset; enter % p.a. to enable Sharpe, Sortino & Alpha.")

    rf_decimal = (float(rf_pct) / 100.0) if rf_pct is not None else None

    return {
        "input_mode": input_mode,
        "sip_amounts": sip_amounts,
        "sip_months": default_months,
        "uploaded_txns_df": uploaded_txns_df,
        "uploaded_bytes": uploaded_bytes,
        "upload_error": upload_error,
        "rf_decimal": rf_decimal,
    }


def _render_top_nav() -> str:
    """Render the clean full-width pill navigation bar."""
    selected = st.segmented_control(
        "Section",
        PAGES,
        default="Portfolio",
        selection_mode="single",
        key="top_nav_page",
        label_visibility="collapsed",
        width="stretch",
    )
    return str(selected or "Portfolio")


def _render_portfolio_page(
    port_res: dict[str, Any],
    insights_res: dict[str, Any],
    fund_map: dict[str, Any],
) -> None:
    gain_pct = (
        port_res["gain"] / port_res["net_invested"]
        if port_res["net_invested"] > 0
        else None
    )
    p_xirr = port_res["portfolio_xirr"]
    b_xirr = port_res["blended_benchmark_xirr"]
    spread_pp = (
        (p_xirr - b_xirr) * 100.0
        if p_xirr is not None and b_xirr is not None
        else None
    )

    _render_kpi_cards(
        [
            {
                "label": "Net Invested",
                "value": format_inr(port_res["net_invested"]),
                "sub": format_inr_exact(port_res["net_invested"]),
                "accent": "slate",
            },
            {
                "label": "Current Value",
                "value": format_inr(port_res["current_value"]),
                "sub": format_inr_exact(port_res["current_value"]),
                "accent": "",
            },
            {
                "label": "Net Gain",
                "value": format_inr(port_res["gain"]),
                "sub": f"{'+' if (gain_pct or 0) >= 0 else ''}{format_pct(gain_pct, na_label='—')} absolute return",
                "sub_cls": "pos" if (port_res["gain"] or 0) >= 0 else "neg",
                "accent": "emerald" if (port_res["gain"] or 0) >= 0 else "amber",
            },
            {
                "label": "Portfolio XIRR",
                "value": format_pct(p_xirr, na_label="N/A"),
                "sub": (
                    f"{'+' if (spread_pp or 0) >= 0 else ''}{spread_pp:.2f} pp vs benchmark"
                    if spread_pp is not None
                    else "Annualized cash-flow IRR"
                ),
                "sub_cls": "pos" if (spread_pp or 0) >= 0 else "neg",
                "accent": "",
            },
            {
                "label": "Benchmark XIRR",
                "value": format_pct(b_xirr, na_label="N/A"),
                "sub": "Blended category TRI",
                "accent": "teal",
            },
        ]
    )

    with st.container(border=True):
        if insights_res.get("source") == "gemini":
            badge_html = (
                f'<span class="source-badge ai">'
                f"Gemini AI ({html.escape(str(insights_res.get('model', 'gemini-3.5-flash-lite')))}) &bull; Verified"
                f"</span>"
            )
        else:
            badge_html = '<span class="source-badge">Rule-based summary &bull; Add GEMINI_API_KEY for AI prose</span>'

        st.markdown(
            f'<div class="findings-head">'
            f'  <p class="findings-title">Key Portfolio Findings</p>'
            f"  {badge_html}"
            f"</div>",
            unsafe_allow_html=True,
        )

        for idx, line in enumerate(insights_res.get("findings", [])):
            tag = FINDING_TAGS[idx] if idx < len(FINDING_TAGS) else f"#{idx + 1}"
            st.markdown(
                f'<div class="finding-row"><span class="finding-tag">{tag}</span>'
                f"<span>{html.escape(line)}</span></div>",
                unsafe_allow_html=True,
            )
        with st.expander("Inspect computed facts JSON"):
            st.json(insights_res.get("facts", {}))

    summary = port_res["fund_summary"].copy()
    summary["short_name"] = summary["fund_id"].map(lambda fid: SHORT_LABELS.get(fid, fid))
    summary["scheme"] = summary["fund_id"].map(lambda fid: fund_map[fid].scheme_name)
    summary["category"] = summary["fund_id"].map(lambda fid: fund_map[fid].category)
    summary["benchmark"] = summary["fund_id"].map(lambda fid: f"{fund_map[fid].benchmark_name} TRI")

    col_left, col_right = st.columns(2)
    with col_left:
        with st.container(border=True):
            val_melt = summary.melt(
                id_vars=["short_name", "scheme"],
                value_vars=["net_invested", "current_value"],
                var_name="Series",
                value_name="Amount (INR)",
            )
            val_melt["Series"] = val_melt["Series"].replace(
                {"net_invested": "Net Invested", "current_value": "Current Value"}
            )
            val_melt["Value (₹ Lakh)"] = val_melt["Amount (INR)"] / 1e5
            fig_val = px.bar(
                val_melt,
                y="short_name",
                x="Value (₹ Lakh)",
                color="Series",
                barmode="group",
                orientation="h",
                hover_data={"scheme": True, "Value (₹ Lakh)": ":.2f", "short_name": False},
                title="Invested vs Current Value (₹ Lakh)",
                color_discrete_sequence=["#94A3B8", "#2563EB"],
            )
            fig_val.update_traces(marker_cornerradius=5)
            fig_val.update_layout(yaxis_title="", xaxis_title="₹ Lakh")
            fig_val.update_yaxes(autorange="reversed", dtick=1)
            st.plotly_chart(_style_plotly(fig_val, height=430))

    with col_right:
        with st.container(border=True):
            xirr_melt = summary.melt(
                id_vars=["short_name", "scheme"],
                value_vars=["xirr", "bench_xirr"],
                var_name="Series",
                value_name="XIRR",
            )
            xirr_melt["Series"] = xirr_melt["Series"].replace(
                {"xirr": "Fund XIRR", "bench_xirr": "Benchmark TRI XIRR"}
            )
            xirr_melt["XIRR (%)"] = xirr_melt["XIRR"] * 100.0
            fig_xirr = px.bar(
                xirr_melt,
                y="short_name",
                x="XIRR (%)",
                color="Series",
                barmode="group",
                orientation="h",
                hover_data={"scheme": True, "XIRR (%)": ":.2f", "short_name": False},
                title="Fund XIRR vs Category Benchmark XIRR (%)",
                color_discrete_sequence=["#2563EB", "#0D9488"],
            )
            fig_xirr.update_traces(marker_cornerradius=5)
            fig_xirr.update_layout(yaxis_title="", xaxis_title="XIRR (%)")
            fig_xirr.update_yaxes(autorange="reversed", dtick=1)
            st.plotly_chart(_style_plotly(fig_xirr, height=430))

    with st.container(border=True):
        st.subheader("Fund-Level Summary")
        display_df = pd.DataFrame(
            {
                "Fund": summary["scheme"],
                "Category": summary["category"],
                "Benchmark": summary["benchmark"],
                "Net Invested": summary["net_invested"].map(format_inr_exact),
                "Current Value": summary["current_value"].map(format_inr_exact),
                "Weight": summary["fund_weight"].map(lambda x: format_pct(x, na_label="0.00%")),
                "Fund XIRR": summary["xirr"].map(lambda x: format_pct(x, na_label="N/A")),
                "Bench XIRR": summary["bench_xirr"].map(lambda x: format_pct(x, na_label="N/A")),
            }
        )
        st.dataframe(display_df, hide_index=True)


def _render_stock_search_panel(
    holdings_df: pd.DataFrame,
    port_res: dict[str, Any],
    exposure_res: dict[str, Any],
    fund_names: dict[str, str],
    *,
    key_prefix: str,
) -> None:
    """Render Stock Search showing rupee exposure, portfolio %, and holding funds."""
    with st.container(border=True):
        st.subheader("Stock Lookup: Exposure & Holding Funds")
        eq_exp = exposure_res["equity_exposure"]
        default_pick = str(eq_exp.iloc[0]["instrument_name"]) if not eq_exp.empty else ""
        top_picks = eq_exp["instrument_name"].astype(str).head(50).tolist() if not eq_exp.empty else []

        c1, c2 = st.columns([2, 3])
        with c1:
            quick_pick = st.selectbox(
                "Quick-select top stock",
                [""] + top_picks,
                index=1 if top_picks else 0,
                format_func=lambda v: "Type custom search on right →" if v == "" else v,
                key=f"{key_prefix}_stock_pick",
            )
        with c2:
            custom_q = st.text_input(
                "Or search by stock name / ISIN",
                value="",
                placeholder="e.g. HDFC Bank, Infosys, INE040A01034",
                key=f"{key_prefix}_stock_query",
            )

        effective_query = custom_q.strip() if custom_q.strip() else quick_pick.strip()
        if not effective_query:
            st.info("Enter a stock name or ISIN (or pick one from the dropdown) to inspect exposure and holding funds.")
            return

        res = search_stock_exposure(
            holdings_df,
            port_res["fund_weights"],
            port_res["current_value"],
            effective_query,
            fund_names=fund_names,
        )
        if res["match_count"] == 0:
            st.warning(f"No held instruments matched '{effective_query}'.")
            return

        bd = res["fund_breakdown"]
        holding_fund_cnt = int(bd["fund_id"].nunique()) if not bd.empty else 0
        _render_kpi_cards(
            [
                {
                    "label": "Total Rupee Exposure",
                    "value": format_inr_exact(res["total_value_inr"]),
                    "sub": format_inr(res["total_value_inr"]),
                    "accent": "",
                },
                {
                    "label": "% of Portfolio",
                    "value": format_pct(res["total_exposure"]),
                    "sub": f"Across {res['match_count']} matched instrument(s)",
                    "accent": "teal",
                },
                {
                    "label": "Holding Funds",
                    "value": f"{holding_fund_cnt}",
                    "sub": f"Out of {sum(1 for w in port_res['fund_weights'].values() if w > 0)} active funds",
                    "accent": "emerald",
                },
            ]
        )

        matches_disp = pd.DataFrame(
            {
                "ISIN": res["stock_matches"]["isin"].replace("", "—"),
                "Instrument": res["stock_matches"]["instrument_name"],
                "Industry": res["stock_matches"]["industry"].replace("", "—"),
                "Market Cap": res["stock_matches"]["market_cap"],
                "Rupee Exposure": res["stock_matches"]["value_inr"].map(format_inr_exact),
                "% of Portfolio": res["stock_matches"]["exposure"].map(format_pct),
                "# Funds": res["stock_matches"]["contributing_fund_count"],
            }
        )
        st.dataframe(matches_disp, hide_index=True)

        st.markdown("**Fund-Level Breakdown for Matched Stock(s)**")
        bd_disp = pd.DataFrame(
            {
                "ISIN": bd["isin"].replace("", "—"),
                "Instrument": bd["instrument_name"],
                "Fund": bd["scheme_name"],
                "Fund Portfolio Weight": bd["fund_weight_in_portfolio"].map(format_pct),
                "Stock Weight in Fund": bd["weight_in_fund"].map(format_pct),
                "Portfolio Exposure (%)": bd["portfolio_exposure"].map(format_pct),
                "Rupee Exposure (₹)": bd["value_inr"].map(format_inr_exact),
            }
        )
        st.dataframe(bd_disp, hide_index=True)


def _render_exposure_page(
    holdings_df: pd.DataFrame,
    port_res: dict[str, Any],
    exposure_res: dict[str, Any],
    fund_names: dict[str, str],
) -> None:
    all_exp = exposure_res["all_holdings_exposure"]
    eq_exp = exposure_res["equity_exposure"]
    non_eq_weight = exposure_res["total_exposure"] - exposure_res["total_equity_weight"]
    top_stock = eq_exp.iloc[0]["instrument_name"] if not eq_exp.empty else "—"
    top_stock_w = format_pct(eq_exp.iloc[0]["exposure"]) if not eq_exp.empty else "—"

    _render_kpi_cards(
        [
            {
                "label": "Total Equity",
                "value": format_pct(exposure_res["total_equity_weight"]),
                "sub": "Domestic + Foreign equity",
                "accent": "",
            },
            {
                "label": "Non-Equity & Cash",
                "value": format_pct(non_eq_weight),
                "sub": "Cash, TREPS, Debt, REITs",
                "accent": "slate",
            },
            {
                "label": "Top-10 Concentration",
                "value": format_pct(exposure_res["top_10_concentration"]),
                "sub": f"{format_pct(exposure_res['top_10_equity_concentration'])} of equity sleeve",
                "accent": "amber",
            },
            {
                "label": "Effective Stocks",
                "value": format_ratio(exposure_res["effective_stocks"], decimals=1),
                "sub": f"Out of {len(eq_exp)} unique stocks",
                "accent": "teal",
            },
            {
                "label": "Largest Holding",
                "value": top_stock_w,
                "sub": str(top_stock)[:28],
                "accent": "emerald",
            },
        ]
    )

    col1, col2 = st.columns([3, 2])
    with col1:
        with st.container(border=True):
            sec_df = exposure_res["sector_exposure"].head(12).copy()
            sec_df["Weight (%)"] = sec_df["exposure"] * 100.0
            sec_sorted = sec_df.sort_values("Weight (%)")
            max_sec = float(sec_sorted["Weight (%)"].max()) if not sec_sorted.empty else 25.0
            fig_sec = px.bar(
                sec_sorted,
                x="Weight (%)",
                y="industry",
                orientation="h",
                color="Weight (%)",
                color_continuous_scale=["#93C5FD", "#1D4ED8"],
                text=sec_sorted["Weight (%)"].map(lambda v: f"{v:.1f}%"),
                title="Top 12 Equity Sectors (% of Portfolio)",
            )
            fig_sec.update_traces(textposition="outside", cliponaxis=False, marker_cornerradius=6)
            fig_sec.update_layout(
                yaxis_title="",
                xaxis_title="Portfolio Weight (%)",
                xaxis_range=[0, max_sec * 1.18],
                coloraxis_showscale=False,
            )
            fig_sec.update_yaxes(dtick=1)
            st.plotly_chart(_style_plotly(fig_sec, height=495))

    with col2:
        with st.container(border=True):
            mcap_df = exposure_res["market_cap_exposure"].copy()
            mcap_df["Weight (%)"] = mcap_df["exposure"] * 100.0
            fig_mcap = px.pie(
                mcap_df,
                names="market_cap",
                values="Weight (%)",
                hole=0.55,
                title="Market Cap Allocation (%)",
                color_discrete_sequence=PALETTE,
            )
            fig_mcap.update_traces(
                textposition="inside",
                textinfo="percent",
                hovertemplate="%{label}: %{value:.2f}%<extra></extra>",
            )
            styled_mcap = _style_plotly(fig_mcap, height=238)
            styled_mcap.update_layout(
                showlegend=True,
                legend=dict(
                    orientation="v",
                    yanchor="middle",
                    y=0.5,
                    xanchor="left",
                    x=1.02,
                    title_text="",
                ),
                margin=dict(l=8, r=120, t=56, b=12),
            )
            st.plotly_chart(styled_mcap)

        with st.container(border=True):
            asset_df = exposure_res["asset_type_exposure"].copy()
            asset_df["Asset Label"] = asset_df["asset_type"].map(
                lambda k: ASSET_TYPE_LABELS.get(str(k), str(k))
            )
            asset_df["Weight (%)"] = asset_df["exposure"] * 100.0
            asset_sorted = asset_df.sort_values("Weight (%)")
            max_asset = float(asset_sorted["Weight (%)"].max()) if not asset_sorted.empty else 100.0
            fig_asset = px.bar(
                asset_sorted,
                x="Weight (%)",
                y="Asset Label",
                orientation="h",
                text=asset_sorted["Weight (%)"].map(
                    lambda v: "0.0%" if abs(v) < 0.05 else f"{v:.1f}%"
                ),
                title="Asset Type Breakdown (%)",
                color_discrete_sequence=["#0D9488"],
            )
            fig_asset.update_traces(textposition="outside", cliponaxis=False, marker_cornerradius=5)
            fig_asset.update_layout(
                yaxis_title="",
                xaxis_title="Portfolio Weight (%)",
                xaxis_range=[0, max_asset * 1.18],
            )
            fig_asset.update_yaxes(dtick=1)
            st.plotly_chart(_style_plotly(fig_asset, height=238))

    _render_stock_search_panel(
        holdings_df,
        port_res,
        exposure_res,
        fund_names,
        key_prefix="exp_page",
    )

    with st.container(border=True):
        st.subheader("Look-Through Holdings Table")
        fcol1, fcol2, fcol3, fcol4 = st.columns([2, 2, 3, 2])
        asset_options = ["All"] + sorted(all_exp["asset_type"].unique().tolist())
        mcap_options = ["All"] + sorted(all_exp["market_cap"].unique().tolist())
        with fcol1:
            sel_asset = st.selectbox(
                "Asset Type",
                asset_options,
                index=0,
                format_func=lambda k: "All" if k == "All" else ASSET_TYPE_LABELS.get(k, k),
            )
        with fcol2:
            sel_mcap = st.selectbox("Market Cap", mcap_options, index=0)
        with fcol3:
            search_q = st.text_input("Search stock / ISIN / sector", "")
        with fcol4:
            st.write("")
            st.download_button(
                "Export Exposure CSV",
                data=prepare_exposure_export_csv(all_exp),
                file_name="insidefund_exposure.csv",
                mime="text/csv",
                width="stretch",
            )

        filtered = all_exp.copy()
        if sel_asset != "All":
            filtered = filtered[filtered["asset_type"] == sel_asset]
        if sel_mcap != "All":
            filtered = filtered[filtered["market_cap"] == sel_mcap]
        if search_q.strip():
            q = search_q.strip().lower()
            mask = (
                filtered["instrument_name"].str.lower().str.contains(q, na=False)
                | filtered["isin"].str.lower().str.contains(q, na=False)
                | filtered["industry"].str.lower().str.contains(q, na=False)
            )
            filtered = filtered[mask]

        disp = pd.DataFrame(
            {
                "ISIN": filtered["isin"].replace("", "—"),
                "Instrument": filtered["instrument_name"],
                "Industry": filtered["industry"].replace("", "—"),
                "Asset Type": filtered["asset_type"].map(lambda k: ASSET_TYPE_LABELS.get(k, k)),
                "Market Cap": filtered["market_cap"],
                "Value (₹)": filtered["value_inr"].map(format_inr_exact),
                "Exposure": filtered["exposure"].map(lambda x: format_pct(x, decimals=2)),
                "# Funds": filtered["contributing_fund_count"],
                "Contributing Funds": filtered["contributing_funds"],
            }
        )
        st.dataframe(disp, hide_index=True)


def _render_overlap_page(
    holdings_df: pd.DataFrame,
    overlap_matrix: pd.DataFrame,
    fund_map: dict[str, Any],
) -> None:
    ranked = rank_similar_pairs(overlap_matrix)

    cards: list[dict[str, str]] = []
    if not ranked.empty:
        top = ranked.iloc[0]
        low = ranked.iloc[-1]
        cards = [
            {
                "label": "Highest Overlap Pair",
                "value": format_pct(top["overlap"]),
                "sub": f"{SHORT_LABELS.get(top['fund_a'], top['fund_a'])} vs {SHORT_LABELS.get(top['fund_b'], top['fund_b'])}",
                "accent": "amber",
            },
            {
                "label": "Average Pairwise Overlap",
                "value": format_pct(float(ranked["overlap"].mean())),
                "sub": f"Across all {len(ranked)} unique fund pairs",
                "accent": "",
            },
            {
                "label": "Lowest Overlap Pair",
                "value": format_pct(low["overlap"]),
                "sub": f"{SHORT_LABELS.get(low['fund_a'], low['fund_a'])} vs {SHORT_LABELS.get(low['fund_b'], low['fund_b'])}",
                "accent": "emerald",
            },
        ]
    _render_kpi_cards(cards)

    with st.container(border=True):
        fund_ids = list(overlap_matrix.index)
        axis_labels = [SHORT_LABELS.get(fid, fid) for fid in fund_ids]
        z_pct = overlap_matrix.to_numpy(dtype=float) * 100.0
        fig_hm = go.Figure(
            data=go.Heatmap(
                z=z_pct,
                x=axis_labels,
                y=axis_labels,
                text=[[f"{v:.1f}%" for v in row] for row in z_pct],
                texttemplate="%{text}",
                colorscale="Blues",
                zmin=0,
                zmax=100,
                hovertemplate="%{y} vs %{x}<br>Overlap: %{z:.2f}%<extra></extra>",
            )
        )
        fig_hm.update_layout(
            title="10×10 Pairwise Equity Overlap (% — click any cell or select below)",
            xaxis_tickangle=-25,
        )
        selection = st.plotly_chart(_style_plotly(fig_hm, height=500), on_select="rerun", key="overlap_hm")
        st.caption(
            "Diagonal cells show each fund's total equity weight (100% minus cash, debt, REITs/InvITs, and derivatives)."
        )

    default_a = ranked.iloc[0]["fund_a"] if not ranked.empty else fund_ids[0]
    default_b = ranked.iloc[0]["fund_b"] if not ranked.empty else fund_ids[1]

    label_to_id = {SHORT_LABELS.get(fid, fid): fid for fid in fund_ids}
    points = getattr(getattr(selection, "selection", None), "points", None)
    if points:
        pt = points[0]
        cand_a = label_to_id.get(str(pt.get("y", "")), "")
        cand_b = label_to_id.get(str(pt.get("x", "")), "")
        if cand_a in fund_ids and cand_b in fund_ids:
            default_a = cand_a
            default_b = cand_b

    col_left, col_right = st.columns([1, 2])
    with col_left:
        with st.container(border=True):
            st.subheader("Most Similar Pairs")
            ranked_disp = pd.DataFrame(
                {
                    "Fund A": ranked["fund_a"].map(lambda x: SHORT_LABELS.get(x, x)),
                    "Fund B": ranked["fund_b"].map(lambda x: SHORT_LABELS.get(x, x)),
                    "Overlap": ranked["overlap"].map(format_pct),
                }
            )
            st.dataframe(ranked_disp.head(15), hide_index=True)

    with col_right:
        with st.container(border=True):
            st.subheader("Common Stocks Drilldown")
            sc1, sc2 = st.columns(2)
            with sc1:
                fund_a = st.selectbox(
                    "Fund A",
                    fund_ids,
                    index=fund_ids.index(default_a),
                    format_func=lambda fid: fund_map[fid].scheme_name,
                )
            with sc2:
                fund_b = st.selectbox(
                    "Fund B",
                    fund_ids,
                    index=fund_ids.index(default_b),
                    format_func=lambda fid: fund_map[fid].scheme_name,
                )

            common = get_common_stocks(holdings_df, fund_a, fund_b)
            pair_ov = float(overlap_matrix.loc[fund_a, fund_b])
            st.caption(
                f"**{fund_map[fund_a].scheme_name}** vs **{fund_map[fund_b].scheme_name}** — "
                f"Common equity stocks: **{len(common)}** | Total Overlap: **{pair_ov * 100:.2f}%**"
            )
            if common.empty:
                st.info("No common equity holdings between this pair.")
            else:
                common_disp = pd.DataFrame(
                    {
                        "ISIN": common["isin"],
                        "Stock": common["instrument_name"],
                        "Industry": common["industry"],
                        "Market Cap": common["market_cap"],
                        f"{SHORT_LABELS.get(fund_a, fund_a)}": common["weight_a"].map(format_pct),
                        f"{SHORT_LABELS.get(fund_b, fund_b)}": common["weight_b"].map(format_pct),
                        "Overlap min()": common["overlap_weight"].map(format_pct),
                    }
                )
                st.dataframe(common_disp, hide_index=True)


def _render_risk_returns_page(
    perf_by_fund: dict[str, dict[str, Any]],
    rf_decimal: float | None,
    fund_map: dict[str, Any],
) -> None:
    if rf_decimal is None:
        st.info(
            "91-day T-bill yield is not set. Open the vertical Portfolio Controls bar (top-left) to enter it and compute Sharpe, Sortino, and Alpha."
        )

    rows: list[dict[str, Any]] = []
    for fid, res in perf_by_fund.items():
        risk = res["risk"]
        f_cfg = fund_map[fid]
        rows.append(
            {
                "fund_id": fid,
                "short_name": SHORT_LABELS.get(fid, fid),
                "Scheme": f_cfg.scheme_name,
                "Benchmark": f"{f_cfg.benchmark_name} TRI",
                "1Y Fund": res["cagr"]["1y"]["fund"],
                "1Y Bench": res["cagr"]["1y"]["bench"],
                "3Y Fund": res["cagr"]["3y"]["fund"],
                "3Y Bench": res["cagr"]["3y"]["bench"],
                "5Y Fund": res["cagr"]["5y"]["fund"],
                "5Y Bench": res["cagr"]["5y"]["bench"],
                "Volatility (3Y)": risk["volatility_fund"],
                "Sharpe (3Y)": risk["sharpe_fund"],
                "Sortino (3Y)": risk["sortino_fund"],
                "Beta (3Y)": risk["beta"],
                "Alpha (3Y)": risk["alpha"],
                "Tracking Error (3Y)": risk["tracking_error"],
                "Max Drawdown (3Y)": risk["max_drawdown_fund"],
                "Bench Max DD (3Y)": risk["max_drawdown_bench"],
                "risk_window": f"{risk['start_date']} to {risk['end_date']}"
                if risk["sufficient_data"]
                else "Not enough data",
            }
        )
    perf_df = pd.DataFrame(rows)

    valid_3y = perf_df.dropna(subset=["3Y Fund", "3Y Bench"])
    beating_3y = int((valid_3y["3Y Fund"] > valid_3y["3Y Bench"]).sum())

    raw_win = perf_df["risk_window"].iloc[0]
    short_win = (
        f"{raw_win.split(' to ')[0][:7]} → {raw_win.split(' to ')[1][:7]}"
        if " to " in raw_win
        else raw_win
    )
    cards: list[dict[str, str]] = [
        {
            "label": "3Y Risk Window",
            "value": short_win,
            "sub": f"Common dates: {raw_win}",
            "accent": "slate",
        },
        {
            "label": "Beating 3Y Benchmark",
            "value": f"{beating_3y} / {len(perf_df)}",
            "sub": "Funds outperforming TRI",
            "sub_cls": "pos" if beating_3y >= len(perf_df) / 2 else "",
            "accent": "",
        },
    ]
    if not valid_3y.empty:
        top3y = valid_3y.sort_values("3Y Fund", ascending=False).iloc[0]
        low_vol = perf_df.dropna(subset=["Volatility (3Y)"]).sort_values("Volatility (3Y)").iloc[0]
        cards.append(
            {
                "label": "Highest 3Y CAGR",
                "value": format_pct(top3y["3Y Fund"]),
                "sub": str(top3y["short_name"]),
                "sub_cls": "pos",
                "accent": "emerald",
            }
        )
        cards.append(
            {
                "label": "Lowest 3Y Volatility",
                "value": format_pct(low_vol["Volatility (3Y)"]),
                "sub": str(low_vol["short_name"]),
                "accent": "teal",
            }
        )
    _render_kpi_cards(cards)

    col1, col2 = st.columns(2)
    with col1:
        with st.container(border=True):
            horizon = st.radio("CAGR Horizon", ["1Y", "3Y", "5Y"], horizontal=True, index=1)
            f_col = f"{horizon} Fund"
            b_col = f"{horizon} Bench"
            cagr_melt = perf_df[["short_name", "Scheme", f_col, b_col]].melt(
                id_vars=["short_name", "Scheme"], var_name="Series", value_name="CAGR"
            )
            cagr_melt["CAGR (%)"] = cagr_melt["CAGR"] * 100.0
            fig_cagr = px.bar(
                cagr_melt,
                y="short_name",
                x="CAGR (%)",
                color="Series",
                barmode="group",
                orientation="h",
                hover_data={"Scheme": True, "CAGR (%)": ":.2f", "short_name": False},
                title=f"{horizon} CAGR: Fund vs Category Benchmark TRI (%)",
                color_discrete_sequence=["#2563EB", "#0D9488"],
            )
            fig_cagr.update_traces(marker_cornerradius=5)
            fig_cagr.update_layout(yaxis_title="", xaxis_title="Annualized CAGR (%)")
            fig_cagr.update_yaxes(autorange="reversed", dtick=1)
            st.plotly_chart(_style_plotly(fig_cagr, height=430))

    with col2:
        with st.container(border=True):
            fund_ids = list(perf_by_fund.keys())
            sel_fid = st.selectbox(
                "Rolling 1-Year Return Comparison",
                fund_ids,
                format_func=lambda fid: f"{fund_map[fid].scheme_name} vs {fund_map[fid].benchmark_name} TRI",
            )
            roll_df = perf_by_fund[sel_fid]["rolling_1y_df"]
            roll_sum = perf_by_fund[sel_fid]["rolling_1y_summary"]
            if roll_df.empty:
                st.warning("Not enough data for rolling 1-year returns.")
            else:
                roll_melt = roll_df.melt(
                    id_vars=["date"],
                    value_vars=["fund_rolling_1y", "bench_rolling_1y"],
                    var_name="Series",
                    value_name="Return",
                )
                roll_melt["Series"] = roll_melt["Series"].replace(
                    {
                        "fund_rolling_1y": SHORT_LABELS.get(sel_fid, sel_fid),
                        "bench_rolling_1y": f"{fund_map[sel_fid].benchmark_name} TRI",
                    }
                )
                roll_melt["1Y Rolling Return (%)"] = roll_melt["Return"] * 100.0
                fig_roll = px.line(
                    roll_melt,
                    x="date",
                    y="1Y Rolling Return (%)",
                    color="Series",
                    title=(
                        f"Rolling 1-Year Return (Beat benchmark "
                        f"{roll_sum['pct_outperforming_bench'] * 100:.1f}% of days)"
                    ),
                    color_discrete_sequence=["#2563EB", "#F59E0B"],
                )
                fig_roll.update_layout(xaxis_title="", hovermode="x unified")
                st.plotly_chart(_style_plotly(fig_roll, height=430))

    with st.container(border=True):
        st.subheader("Full Fund Performance & Risk Table")
        rf_na = "Set T-bill yield" if rf_decimal is None else "Not enough data"
        disp = pd.DataFrame(
            {
                "Scheme": perf_df["Scheme"],
                "Benchmark": perf_df["Benchmark"],
                "1Y Fund": perf_df["1Y Fund"].map(format_pct),
                "1Y Bench": perf_df["1Y Bench"].map(format_pct),
                "3Y Fund": perf_df["3Y Fund"].map(format_pct),
                "3Y Bench": perf_df["3Y Bench"].map(format_pct),
                "5Y Fund": perf_df["5Y Fund"].map(format_pct),
                "5Y Bench": perf_df["5Y Bench"].map(format_pct),
                "Vol (3Y)": perf_df["Volatility (3Y)"].map(format_pct),
                "Sharpe": perf_df["Sharpe (3Y)"].map(lambda x: format_ratio(x, na_label=rf_na)),
                "Sortino": perf_df["Sortino (3Y)"].map(lambda x: format_ratio(x, na_label=rf_na)),
                "Beta": perf_df["Beta (3Y)"].map(format_ratio),
                "Alpha": perf_df["Alpha (3Y)"].map(lambda x: format_pct(x, na_label=rf_na)),
                "Track Err": perf_df["Tracking Error (3Y)"].map(format_pct),
                "Max DD": perf_df["Max Drawdown (3Y)"].map(format_pct),
                "Bench Max DD": perf_df["Bench Max DD (3Y)"].map(format_pct),
            }
        )
        st.dataframe(disp, hide_index=True)


def _render_data_method_page(
    data: dict[str, Any],
    valuation_date: str,
    rf_decimal: float | None,
) -> None:
    _render_kpi_cards(
        [
            {"label": "Holdings As-Of Date", "value": data["holdings_as_of"], "sub": "AMC monthly disclosures", "accent": ""},
            {"label": "Portfolio Valuation Date", "value": valuation_date, "sub": "Latest common NAV date", "accent": "teal"},
            {"label": "AMFI Market Cap List", "value": data.get("amfi_as_of", "2026-06-30"), "sub": "ISIN-only rank join", "accent": "slate"},
            {"label": "91-Day T-Bill Yield", "value": format_pct(rf_decimal, na_label="Not set"), "sub": "Editable in Controls", "accent": "amber"},
        ]
    )

    with st.container(border=True):
        st.subheader("Key Disclosures & Methodology")
        st.markdown(
            """
- **Not investment advice:** InsideFund provides historical and portfolio look-through analytics for educational review only and makes no buy, sell, or hold recommendations.
- **CAGR-based risk ratios:** Alpha, Sharpe, and Sortino in this app are **CAGR-based** (`CAGR - rf` in the numerator, and `CAGR_f - [rf + beta * (CAGR_b - rf)]` for Alpha), and Sortino computes daily downside deviation over all days in the 3-year window. Results may differ from platforms using arithmetic or monthly excess returns.
- **Category benchmarks vs official scheme benchmarks:** Category Nifty TRI benchmarks (`Nifty 50`, `Nifty 100`, `Nifty Midcap 150`, `Nifty Smallcap 250`, `Nifty 500`) are a common category yardstick and may differ from an individual scheme's official Tier-1 benchmark (e.g., BSE indices).
- **Portfolio benchmark XIRR:** Computed on a **blended** basis where each fund's identical cash flows go into its own assigned TRI benchmark on the exact same trade dates.
- **Direct-Growth vs Scheme-level holdings:** Daily NAVs come from AMFI Direct Plan – Growth schemes (`api.mfapi.in`). AMC monthly portfolio disclosures are published at the overall scheme level (identical across Direct and Regular plans).
- **Date alignment & day counts:** Weekend month-end NAV rows are kept in the raw cache; all return and risk metrics (CAGR, max drawdown, rolling 1-year returns, volatility, beta, tracking error) inner-join fund NAV and benchmark TRI on common trading dates first. CAGR uses `365.25` days/year; XIRR uses `365` days/year.
- **Market cap classification:** Joined strictly on **ISIN** against AMFI's latest list (rank `1–100` Large Cap, `101–250` Mid Cap, `251+` Small Cap). Unmatched domestic equities remain `"Unclassified"` and foreign equities `"Foreign"`; no name-based guessing is performed.
- **Look-through & overlap scope:** Pairwise overlap and effective number of stocks (`1 / sum(p_s^2)`) cover equity ISINs (`domestic_equity` + `foreign_equity`) and exclude debt, cash, REITs/InvITs, derivatives, and other units.
            """
        )

    with st.container(border=True):
        st.subheader("Benchmark TRI Verification")
        st.dataframe(pd.DataFrame(data["tri_reports"]), hide_index=True)

    with st.container(border=True):
        st.subheader("Holdings Ingestion & Validation Report")
        val_rows = []
        for f in data["validation_report"]:
            atypes = ", ".join(f"{k}: {v * 100:.2f}%" for k, v in f["weight_by_asset_type"].items())
            excl = ", ".join(f"{k}: {v}" for k, v in f["excluded_by_reason"].items())
            unclass = ", ".join(
                f"{u['instrument_name']} ({u['isin']}, {u['weight'] * 100:.2f}%)"
                for u in f["unclassified_isins"]
            )
            val_rows.append(
                {
                    "fund_id": f["fund_id"],
                    "As-Of Date": f["as_of_date"],
                    "Clean Rows": f["row_count"],
                    "Total Weight": f"{f['total_weight'] * 100:.2f}%",
                    "Weight by Asset Type": atypes,
                    "Excluded Rows": f["excluded_row_count"],
                    "Exclusion Reasons": excl,
                    "Unclassified Count": f["unclassified_count"],
                    "Unclassified Weight": f"{f['unclassified_weight'] * 100:.2f}%",
                    "Unclassified Details": unclass or "—",
                }
            )
        st.dataframe(pd.DataFrame(val_rows), hide_index=True)

        with st.expander("View Complete Excluded Rows Log"):
            st.dataframe(data["excluded_df"], hide_index=True)


def _render_what_if_and_stress_page(
    holdings_df: pd.DataFrame,
    port_res: dict[str, Any],
    exposure_res: dict[str, Any],
    fund_map: dict[str, Any],
    fund_names: dict[str, str],
) -> None:
    """Render What-If Exclusion, Stress Test, and Stock Search tabs."""
    tab_wi, tab_stress, tab_search = st.tabs(
        ["1. What-If: Exclude Funds", "2. Stress Test (Stock / Sector)", "3. Stock Search"]
    )

    fund_values = {
        fid: float(r["current_value"])
        for fid, r in port_res["per_fund"].items()
    }
    active_ids = [fid for fid, val in fund_values.items() if val > 0.0]

    with tab_wi:
        st.info(WHAT_IF_DISCLOSURE)
        excluded_ids = st.multiselect(
            "Select fund(s) to exclude from the portfolio",
            options=active_ids,
            default=[],
            format_func=lambda fid: fund_map[fid].scheme_name,
            key="what_if_excluded_funds",
        )

        try:
            wi_res = compute_what_if_exclusion(
                holdings_df,
                fund_values,
                excluded_ids,
                all_fund_ids=active_ids,
            )
        except ValueError as exc:
            st.warning(str(exc))
        else:
            b = wi_res["before"]
            a = wi_res["after"]
            eff_delta = a["effective_stocks"] - b["effective_stocks"]
            top10_delta_pp = (a["top_10_concentration"] - b["top_10_concentration"]) * 100.0
            avg_ov_delta_pp = (a["avg_overlap"] - b["avg_overlap"]) * 100.0
            max_ov_delta_pp = (a["max_overlap"] - b["max_overlap"]) * 100.0

            _render_kpi_cards(
                [
                    {
                        "label": "Remaining Value",
                        "value": format_inr(a["portfolio_value"]),
                        "sub": f"Before: {format_inr(b['portfolio_value'])} ({a['fund_count']}/{b['fund_count']} funds)",
                        "accent": "slate",
                    },
                    {
                        "label": "Effective Stocks (After)",
                        "value": format_ratio(a["effective_stocks"], decimals=1),
                        "sub": f"Before: {b['effective_stocks']:.1f} ({eff_delta:+.1f} stocks)",
                        "sub_cls": "pos" if eff_delta >= 0 else "neg",
                        "accent": "teal",
                    },
                    {
                        "label": "Top-10 Concentration",
                        "value": format_pct(a["top_10_concentration"]),
                        "sub": f"Before: {format_pct(b['top_10_concentration'])} ({top10_delta_pp:+.2f} pp)",
                        "accent": "amber",
                    },
                    {
                        "label": "Avg Pairwise Overlap",
                        "value": format_pct(a["avg_overlap"]),
                        "sub": f"Before: {format_pct(b['avg_overlap'])} ({avg_ov_delta_pp:+.2f} pp)",
                        "sub_cls": "pos" if avg_ov_delta_pp <= 0 else "neg",
                        "accent": "",
                    },
                    {
                        "label": "Highest Pair Overlap",
                        "value": format_pct(a["max_overlap"]),
                        "sub": f"Before: {format_pct(b['max_overlap'])} ({max_ov_delta_pp:+.2f} pp)",
                        "accent": "emerald",
                    },
                ]
            )

            col_w, col_s = st.columns([1, 1])
            with col_w:
                with st.container(border=True):
                    st.subheader("Fund Weights: Before vs After")
                    wdf = wi_res["weights_comparison"].copy()
                    w_disp = pd.DataFrame(
                        {
                            "Scheme": wdf["fund_id"].map(lambda fid: SHORT_LABELS.get(fid, fid)),
                            "Status": wdf["status"],
                            "Before Weight": wdf["weight_before"].map(format_pct),
                            "After Weight": wdf["weight_after"].map(format_pct),
                            "Change (pp)": wdf["weight_change"].map(lambda x: f"{x * 100:+.2f} pp"),
                        }
                    )
                    st.dataframe(w_disp, hide_index=True)

            with col_s:
                with st.container(border=True):
                    sec_cmp = wi_res["sector_comparison"].head(10).copy()
                    sec_melt = sec_cmp.melt(
                        id_vars=["industry"],
                        value_vars=["exposure_before", "exposure_after"],
                        var_name="State",
                        value_name="Exposure",
                    )
                    sec_melt["State"] = sec_melt["State"].replace(
                        {"exposure_before": "Before", "exposure_after": "After"}
                    )
                    sec_melt["Weight (%)"] = sec_melt["Exposure"] * 100.0
                    fig_wi_sec = px.bar(
                        sec_melt,
                        y="industry",
                        x="Weight (%)",
                        color="State",
                        barmode="group",
                        orientation="h",
                        title="Top 10 Equity Sectors: Before vs After (%)",
                        color_discrete_sequence=["#94A3B8", "#2563EB"],
                    )
                    fig_wi_sec.update_traces(marker_cornerradius=4)
                    fig_wi_sec.update_layout(yaxis_title="", xaxis_title="Portfolio Weight (%)")
                    fig_wi_sec.update_yaxes(autorange="reversed", dtick=1)
                    st.plotly_chart(_style_plotly(fig_wi_sec, height=400))

            with st.container(border=True):
                st.subheader("Full Sector Mix Comparison (Before vs After)")
                sec_full = wi_res["sector_comparison"]
                sec_disp = pd.DataFrame(
                    {
                        "Sector": sec_full["industry"],
                        "Before Weight": sec_full["exposure_before"].map(format_pct),
                        "After Weight": sec_full["exposure_after"].map(format_pct),
                        "Change (pp)": sec_full["exposure_change"].map(lambda x: f"{x * 100:+.2f} pp"),
                        "After Value (₹)": sec_full["value_after"].map(format_inr_exact),
                    }
                )
                st.dataframe(sec_disp, hide_index=True)

    with tab_stress:
        st.info(f"**Assumption:** {STRESS_ASSUMPTION}")
        sc1, sc2, sc3 = st.columns([1, 2, 1])
        with sc1:
            target_type = st.radio(
                "Stress Target Type",
                ["Sector", "Stock"],
                horizontal=True,
                key="stress_target_type",
            )
        with sc2:
            if target_type == "Sector":
                sector_opts = exposure_res["sector_exposure"]["industry"].astype(str).tolist()
                target_val = st.selectbox("Choose Sector", sector_opts, key="stress_sector_pick")
            else:
                eq_df = exposure_res["equity_exposure"]
                stock_options = eq_df["isin"].astype(str).tolist()
                stock_labels = {
                    str(r["isin"]): f"{r['instrument_name']} ({r['isin']} — {r['exposure'] * 100:.2f}%)"
                    for _, r in eq_df.iterrows()
                }
                target_val = st.selectbox(
                    "Choose Equity Stock",
                    stock_options,
                    format_func=lambda k: stock_labels.get(k, k),
                    key="stress_stock_pick",
                )
        with sc3:
            fall_pct_input = st.slider(
                "Hypothetical Fall (%)",
                min_value=1,
                max_value=100,
                value=20,
                step=1,
                key="stress_fall_pct",
            )

        if target_val:
            st_res = compute_stress_test(
                holdings_df,
                port_res["fund_weights"],
                port_res["current_value"],
                target_type=target_type.lower(),
                target_value=target_val,
                fall_pct=float(fall_pct_input) / 100.0,
            )
            _render_kpi_cards(
                [
                    {
                        "label": "Selected Exposure",
                        "value": format_pct(st_res["target_exposure"]),
                        "sub": f"{st_res['target_label']} ({format_inr(st_res['target_value_inr'])})",
                        "accent": "slate",
                    },
                    {
                        "label": "Estimated Rupee Impact",
                        "value": format_inr_exact(st_res["rupee_impact"]),
                        "sub": f"{format_inr(st_res['rupee_impact'])} at -{fall_pct_input}% shock",
                        "sub_cls": "neg",
                        "accent": "amber",
                    },
                    {
                        "label": "Portfolio Impact",
                        "value": format_pct(st_res["portfolio_impact_pct"]),
                        "sub": "Assuming nothing else moves",
                        "sub_cls": "neg",
                        "accent": "",
                    },
                    {
                        "label": "Post-Stress Value",
                        "value": format_inr(st_res["post_stress_portfolio_value"]),
                        "sub": f"Down from {format_inr(st_res['pre_stress_portfolio_value'])}",
                        "accent": "teal",
                    },
                ]
            )

            fc = st_res["fund_contributions"]
            with st.container(border=True):
                st.subheader("Fund-Level Contribution to Stress Impact")
                fc_disp = pd.DataFrame(
                    {
                        "Fund": fc["fund_id"].map(lambda fid: fund_names.get(fid, fid)),
                        "Exposure to Target": fc["portfolio_contrib"].map(format_pct),
                        "Target Value (₹)": fc["target_value_inr"].map(format_inr_exact),
                        "Estimated Rupee Impact (₹)": fc["stressed_rupee_impact"].map(format_inr_exact),
                    }
                )
                st.dataframe(fc_disp, hide_index=True)

            if target_type == "Sector":
                with st.container(border=True):
                    st.subheader(f"Top Affected Stocks in {st_res['target_label']}")
                    ah = st_res["affected_holdings"]
                    ah_disp = pd.DataFrame(
                        {
                            "ISIN": ah["isin"].replace("", "—"),
                            "Stock": ah["instrument_name"],
                            "Portfolio Weight": ah["exposure"].map(format_pct),
                            "Current Value (₹)": ah["value_inr"].map(format_inr_exact),
                            "Estimated Impact (₹)": ah["stressed_rupee_impact"].map(format_inr_exact),
                        }
                    )
                    st.dataframe(ah_disp, hide_index=True)

    with tab_search:
        _render_stock_search_panel(
            holdings_df,
            port_res,
            exposure_res,
            fund_names,
            key_prefix="tools_page",
        )


def _render_portfolio_qa_page(
    holdings_df: pd.DataFrame,
    port_res: dict[str, Any],
    exposure_res: dict[str, Any],
    overlap_matrix: pd.DataFrame,
    perf_by_fund: dict[str, dict[str, Any]],
    nav_by_fund: dict[str, pd.DataFrame],
    facts: dict[str, Any],
    fund_names: dict[str, str],
    fund_benchmarks: dict[str, str],
    model_name: str,
    fallback_models: tuple[str, ...],
) -> None:
    """Render the interactive fact-grounded Portfolio Q&A chat panel."""
    if "portfolio_chat_history" not in st.session_state:
        st.session_state["portfolio_chat_history"] = []

    with st.container(border=True):
        c_title, c_clear = st.columns([5, 1])
        with c_title:
            st.subheader("Ask InsideFund (Fact-Grounded Portfolio Q&A)")
            st.caption(
                "Ask about any stock, sector, fund overlap, SIP/CAGR return, what-if exclusion, or stress shock. "
                "Every number is computed in Python and verified before display—no invented numbers and no buy/sell advice."
            )
        with c_clear:
            if st.button("Clear chat", width="stretch", key="qa_clear_btn"):
                st.session_state["portfolio_chat_history"] = []
                st.rerun()

        sample_prompts = [
            "What is my HDFC Bank exposure?",
            "What happens if Banks fall 20%?",
            "What is the overlap between ICICI Large Cap and HDFC Nifty 50?",
            "What if I exclude HDFC Nifty 50?",
            "Which fund had the highest 3Y CAGR?",
        ]
        st.caption("Try a sample question:")
        chip_cols = st.columns(len(sample_prompts))
        queued_prompt: str | None = None
        for idx, sp in enumerate(sample_prompts):
            with chip_cols[idx]:
                if st.button(sp, key=f"qa_chip_{idx}", width="stretch"):
                    queued_prompt = sp

    for msg in st.session_state["portfolio_chat_history"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                src = msg.get("source", "rule_based")
                reason = msg.get("reason", "")
                used_m = msg.get("model", model_name)
                badge = (
                    f"Source: Gemini AI ({used_m}) • Verified"
                    if src == "gemini"
                    else f"Source: Deterministic Python facts ({reason or 'rule_based'})"
                )
                st.caption(badge)
                if msg.get("context"):
                    with st.expander("Inspect computed context JSON"):
                        st.json(msg["context"])

    typed_prompt = st.chat_input("Ask a question about your portfolio...")
    user_prompt = typed_prompt or queued_prompt
    if user_prompt:
        st.session_state["portfolio_chat_history"].append(
            {"role": "user", "content": user_prompt}
        )
        with st.chat_message("user"):
            st.markdown(user_prompt)

        reply = answer_portfolio_question(
            user_prompt,
            holdings_df=holdings_df,
            port_res=port_res,
            exposure_res=exposure_res,
            overlap_matrix=overlap_matrix,
            perf_by_fund=perf_by_fund,
            facts=facts,
            fund_names=fund_names,
            fund_benchmarks=fund_benchmarks,
            nav_by_fund=nav_by_fund,
            api_key=_get_gemini_api_key(),
            model_name=model_name,
            fallback_models=fallback_models,
        )
        st.session_state["portfolio_chat_history"].append(
            {
                "role": "assistant",
                "content": reply["answer"],
                "source": reply["source"],
                "model": reply.get("model", model_name),
                "reason": reply.get("reason", ""),
                "context": reply.get("context", {}),
            }
        )
        st.rerun()


def main() -> None:
    """Run the InsideFund Streamlit application."""
    _inject_custom_css()

    try:
        data = get_cached_workspace_data()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    funds = data["funds"]
    fund_map = {f.fund_id: f for f in funds}
    fund_names = {f.fund_id: f.scheme_name for f in funds}
    fund_to_bench = {f.fund_id: f.benchmark_id for f in funds}

    # Pre-render controls drawer right after hero banner (using last known valuation label or computed below)
    # To show live valuation_date in the hero banner, compute/read controls first then render hero -> drawer -> nav
    # We keep hero at the very top by using a placeholder container!
    hero_slot = st.container()
    ctrl_state = _render_controls_drawer(data)
    page = _render_top_nav()

    if ctrl_state["upload_error"]:
        with hero_slot:
            _render_hero_banner(
                data["holdings_as_of"],
                "—",
                ctrl_state["input_mode"],
                ctrl_state["rf_decimal"],
            )
        st.warning(ctrl_state["upload_error"])
        st.stop()

    try:
        if ctrl_state["input_mode"] == "Monthly SIP (Default 36M)":
            port_res, val_dt = get_cached_sip_portfolio(
                tuple(sorted(ctrl_state["sip_amounts"].items())),
                ctrl_state["sip_months"],
                data["holdings_as_of"],
                data["nav_by_fund"],
                data["tri_by_bench"],
                fund_to_bench,
            )
            mode_label = f"{ctrl_state['sip_months']}M Monthly SIP"
        else:
            txns_df = ctrl_state["uploaded_txns_df"]
            port_res, val_dt = get_cached_csv_portfolio(
                ctrl_state["uploaded_bytes"],
                txns_df,
                data["nav_by_fund"],
                data["tri_by_bench"],
                fund_to_bench,
            )
            mode_label = f"Uploaded CSV ({len(txns_df)} transactions)"
    except ValueError as exc:
        with hero_slot:
            _render_hero_banner(
                data["holdings_as_of"],
                "—",
                ctrl_state["input_mode"],
                ctrl_state["rf_decimal"],
            )
        st.error(f"Cash-flow calculation error: {exc}")
        st.stop()

    val_date_str = val_dt.strftime("%Y-%m-%d")
    with hero_slot:
        _render_hero_banner(
            data["holdings_as_of"],
            val_date_str,
            mode_label,
            ctrl_state["rf_decimal"],
        )

    if port_res["current_value"] <= 0:
        st.warning("Current portfolio value is ₹0.00. Open Portfolio Controls (top-left) to enter a positive SIP or upload buy transactions.")
        st.stop()

    fund_ids_tuple = tuple(f.fund_id for f in funds)
    fund_benchmarks = {f.fund_id: f"{f.benchmark_name} TRI" for f in funds}
    llm_cfg = data["app_config"].get("llm", {})
    model_name = str(llm_cfg.get("model", "gemini-3.5-flash-lite"))
    fallback_models = tuple(
        str(m) for m in llm_cfg.get("fallback_models", ["gemini-3.5-flash", "gemini-3.7-flash"])
    )

    exposure_res: dict[str, Any] | None = None
    if page in ("Portfolio", "Exposure", "What-If & Stress", "Portfolio Q&A"):
        exposure_res = get_cached_exposure_breakdown(
            tuple(sorted(port_res["fund_weights"].items())),
            float(port_res["current_value"]),
            data["holdings_as_of"],
            data["holdings_df"],
        )

    overlap_matrix: pd.DataFrame | None = None
    if page in ("Portfolio", "Overlap", "Portfolio Q&A"):
        overlap_matrix = get_cached_overlap_matrix(data["holdings_df"], fund_ids_tuple)

    perf_by_fund: dict[str, dict[str, Any]] | None = None
    if page in ("Portfolio", "Risk and Returns", "Portfolio Q&A"):
        risk_yrs = int(data["app_config"].get("defaults", {}).get("risk_window_years", 3))
        perf_by_fund = get_cached_performance_all(
            fund_ids_tuple,
            fund_to_bench,
            data["nav_by_fund"],
            data["tri_by_bench"],
            ctrl_state["rf_decimal"],
            risk_yrs,
            val_date_str,
        )

    if page in ("Portfolio", "Portfolio Q&A"):
        facts = build_facts_json(
            port_res,
            exposure_res,
            overlap_matrix,
            perf_by_fund,
            fund_names,
            holdings_as_of=data["holdings_as_of"],
            valuation_date=val_date_str,
            rf_decimal=ctrl_state["rf_decimal"],
            sip_months=ctrl_state["sip_months"],
            fund_benchmarks=fund_benchmarks,
        )

    if page == "Portfolio":
        template_findings = generate_rule_based_findings(
            port_res, exposure_res, overlap_matrix, fund_names
        )
        insights_res = get_cached_ai_insights(
            json.dumps(facts, sort_keys=True),
            tuple(template_findings),
            model_name,
            fallback_models,
            _get_gemini_api_key() is not None,
        )
        _render_portfolio_page(port_res, insights_res, fund_map)
    elif page == "Exposure":
        _render_exposure_page(data["holdings_df"], port_res, exposure_res, fund_names)
    elif page == "Overlap":
        _render_overlap_page(data["holdings_df"], overlap_matrix, fund_map)
    elif page == "Risk and Returns":
        _render_risk_returns_page(perf_by_fund, ctrl_state["rf_decimal"], fund_map)
    elif page == "What-If & Stress":
        _render_what_if_and_stress_page(
            data["holdings_df"], port_res, exposure_res, fund_map, fund_names
        )
    elif page == "Portfolio Q&A":
        _render_portfolio_qa_page(
            data["holdings_df"],
            port_res,
            exposure_res,
            overlap_matrix,
            perf_by_fund,
            data["nav_by_fund"],
            facts,
            fund_names,
            fund_benchmarks,
            model_name,
            fallback_models,
        )
    elif page == "Data and Method":
        _render_data_method_page(data, val_date_str, ctrl_state["rf_decimal"])


if __name__ == "__main__":
    main()
