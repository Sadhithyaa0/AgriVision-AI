"""Visual system and shared presentation helpers for AgriVision AI."""

from __future__ import annotations

import streamlit as st


def apply_theme() -> None:
    """Apply a responsive, forest-green and warm-ivory Streamlit theme."""
    st.markdown(
        """
        <style>
        :root { --forest:#183d32; --forest-deep:#102c24; --sage:#dce9df; --sage-dark:#789583; --ivory:#f6f5ef; --ink:#21332b; --muted:#6c7a72; --line:#e5e9e2; --surface:#fff; }
        html, body, [class*="stApp"] { font-family:Inter,ui-sans-serif,system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; color:var(--ink); }
        [data-testid="stAppViewContainer"] { background:var(--ivory); }
        [data-testid="stHeader"] { background:transparent; }
        [data-testid="stMainBlockContainer"] { max-width:1240px; padding:2rem 2.5rem 4rem; }
        h1,h2,h3 { color:var(--forest-deep); letter-spacing:-.035em; }
        h1 { font-weight:720; }
        [data-testid="stSidebar"] { background:#edf1e9; border-right:1px solid #e1e7df; }
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color:#53645a; }
        [data-testid="stSidebar"] [data-testid="stRadio"] label { font-weight:600; }
        [data-testid="stSidebar"] [data-testid="stSelectbox"] label { color:#41584b; font-weight:650; }
        [data-testid="stVerticalBlockBorderWrapper"]>div { border-color:var(--line)!important; border-radius:20px!important; background:var(--surface); }
        [data-testid="stFileUploaderDropzone"] { background:#f9fbf8; border:1px dashed #9aaf9f; border-radius:16px; }
        [data-testid="stFileUploaderDropzone"]:hover { border-color:var(--forest); background:#f3f8f3; }
        [data-testid="stFileUploaderDropzoneInstructions"] small { color:var(--muted); }
        .av-brand { display:flex; align-items:center; gap:.7rem; margin:.25rem 0 1.2rem; }
        .av-brand-mark { width:42px; height:42px; border-radius:14px; background:var(--forest); color:#f4f4e8; display:grid; place-items:center; font-size:22px; box-shadow:0 7px 18px #183d3220; }
        .av-brand-name { color:var(--forest-deep); font-weight:760; font-size:1.03rem; line-height:1.15; }
        .av-brand-sub { color:#708077; font-size:.72rem; margin-top:.22rem; }
        .av-hero { position:relative; overflow:hidden; padding:2.05rem 2.2rem; margin:.4rem 0 1.3rem; border-radius:26px; color:#f3f5ed; background:linear-gradient(115deg,#163c31 0%,#285b45 58%,#6f9272 100%); box-shadow:0 16px 40px #183d321c; }
        .av-hero:after { content:""; position:absolute; width:260px; height:260px; right:-60px; top:-125px; border:1px solid #ffffff2c; border-radius:50%; box-shadow:0 0 0 28px #ffffff0d,0 0 0 58px #ffffff08; }
        .av-kicker { color:#dce8d9; font-size:.72rem; font-weight:750; letter-spacing:.13em; text-transform:uppercase; margin:0 0 .7rem; }
        .av-hero h2 { color:#fff; font-size:clamp(1.65rem,3.2vw,2.55rem); line-height:1.1; max-width:760px; margin:0 0 .75rem; letter-spacing:-.045em; }
        .av-hero p { color:#e5eee4; font-size:1rem; line-height:1.6; max-width:690px; margin:0; }
        .av-hero-tag { display:inline-flex; margin-top:1.25rem; padding:.43rem .75rem; border:1px solid #ffffff3d; border-radius:999px; background:#ffffff14; color:#f4f6ef; font-size:.77rem; }
        .av-kpi { height:100%; min-height:105px; border:1px solid var(--line); border-radius:18px; padding:1rem 1.1rem; background:#fff; box-shadow:0 5px 16px #183d3208; }
        .av-kpi-label { color:var(--muted); font-size:.76rem; font-weight:650; margin-bottom:.45rem; }
        .av-kpi-value { color:var(--forest); font-size:1.42rem; font-weight:760; letter-spacing:-.035em; }
        .av-kpi-note { color:#849087; font-size:.72rem; margin-top:.28rem; }
        .av-section-label { color:#71877a; font-size:.7rem; font-weight:750; letter-spacing:.12em; text-transform:uppercase; margin:.15rem 0 .35rem; }
        .av-result-status { padding:.6rem .85rem; border-radius:12px; font-size:.86rem; font-weight:700; margin:.4rem 0 1rem; }
        .av-healthy { background:#e8f4e9; color:#28633b; }
        .av-caution { background:#fff1dc; color:#825420; }
        div.stButton>button[kind="primary"] { background:var(--forest); border-color:var(--forest); border-radius:12px; min-height:2.9rem; font-weight:700; box-shadow:0 6px 16px #183d3220; }
        div.stButton>button[kind="primary"]:hover { background:#285b45; border-color:#285b45; }
        div.stDownloadButton>button { border-radius:11px; border-color:#9bad9f; color:var(--forest); font-weight:650; }
        [data-testid="stMetric"] { background:#fff; border:1px solid var(--line); border-radius:16px; padding:1rem 1.1rem; }
        [data-testid="stMetricLabel"] p { color:var(--muted); }
        [data-testid="stAlert"] { border-radius:14px; }
        @media(max-width:760px) { [data-testid="stMainBlockContainer"]{padding:1.1rem 1rem 2rem}.av-hero{padding:1.55rem 1.35rem;border-radius:20px}.av-hero:after{opacity:.45;right:-170px}.av-kpi{min-height:92px;padding:.85rem} }
        @media(prefers-reduced-motion:reduce) { *,*::before,*::after { scroll-behavior:auto!important; animation-duration:.01ms!important; transition-duration:.01ms!important; } }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_brand() -> None:
    st.sidebar.markdown(
        """
        <div class="av-brand"><div class="av-brand-mark">✳</div>
        <div><div class="av-brand-name">AgriVision AI</div><div class="av-brand-sub">Crop health screening</div></div></div>
        """,
        unsafe_allow_html=True,
    )


def render_hero() -> None:
    st.markdown(
        """
        <section class="av-hero"><div class="av-kicker">Field notes, meet machine learning</div>
        <h2>A clearer first look at crop health.</h2>
        <p>Screen a leaf photo against the model's 38 learned PlantVillage categories, then use the result as a prompt for closer inspection and local expert guidance.</p>
        <span class="av-hero-tag">Decision support · Not a confirmed diagnosis</span></section>
        """,
        unsafe_allow_html=True,
    )


def render_kpi(label: str, value: str, note: str) -> None:
    st.markdown(
        f'<div class="av-kpi"><div class="av-kpi-label">{label}</div>'
        f'<div class="av-kpi-value">{value}</div><div class="av-kpi-note">{note}</div></div>',
        unsafe_allow_html=True,
    )
