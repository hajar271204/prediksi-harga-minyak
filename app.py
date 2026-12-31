"""
Sistem Prediksi Harga Minyak Mentah (ICP & Dated Brent)
Dashboard Analisis, Evaluasi Model & Simulasi Prediksi Berbasis Linear Regression
(Dataset Resmi Kepmen ESDM & EIA 2026) — Tema Dual Mode (Dark / Light Glassmorphism).
"""

from datetime import datetime
import io
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_FILE = BASE_DIR / "model_minyak_lr.joblib"
CSV_FILE = BASE_DIR / "data_minyak.csv"

st.set_page_config(
    page_title="OilPriceID 2026 | Prediksi Harga Minyak Mentah",
    page_icon="🛢️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Palet Warna Aksen
AMBER = "#f59e0b"
AMBER_LIGHT = "#fbbf24"
ELECTRIC = "#38bdf8"
EMERALD = "#10b981"
SLATE_MUTED = "#94a3b8"


def inject_custom_css(theme: str = "Dark") -> None:
    is_dark = theme == "Dark"

    if is_dark:
        bg_page = "#070d1a"
        grid_line = "rgba(56, 189, 248, 0.04)"
        header_bg = "rgba(7, 13, 26, 0.78)"
        sidebar_bg = "#0b1326"
        card_bg = "linear-gradient(145deg, rgba(15, 23, 42, 0.88), rgba(11, 19, 38, 0.94))"
        card_border = "rgba(148, 163, 184, 0.14)"
        text_main = "#f8fafc"
        text_sub = "#94a3b8"
        text_body = "#cbd5e1"
        stat_bg = "rgba(11, 19, 38, 0.75)"
        eq_bg = "#0b1326"
        eq_text = "#38bdf8"
        btn_bg = "rgba(15, 23, 42, 0.88)"
        btn_text = "#e2e8f0"
        note_bg = "rgba(15, 23, 42, 0.7)"
        badge_text = "#fcd34d"
        shadow_val = "0.8"
    else:
        bg_page = "#f4f7fb"
        grid_line = "rgba(30, 58, 138, 0.04)"
        header_bg = "rgba(244, 247, 251, 0.85)"
        sidebar_bg = "#ffffff"
        card_bg = "#ffffff"
        card_border = "#e2e8f0"
        text_main = "#0f172a"
        text_sub = "#475569"
        text_body = "#334155"
        stat_bg = "rgba(241, 245, 249, 0.9)"
        eq_bg = "#0f172a"
        eq_text = "#fde68a"
        btn_bg = "#ffffff"
        btn_text = "#0f172a"
        note_bg = "#f8fafc"
        badge_text = "#b45309"
        shadow_val = "0.10"

    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600&display=swap');

        html, body, .stApp {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            background-color: {bg_page} !important;
            background-image:
                linear-gradient(to right, {grid_line} 1px, transparent 1px),
                linear-gradient(to bottom, {grid_line} 1px, transparent 1px) !important;
            background-size: 48px 48px !important;
            color: {text_main} !important;
        }}

        header[data-testid="stHeader"] {{
            background: {header_bg} !important;
            backdrop-filter: blur(12px);
            border-bottom: 1px solid {card_border};
        }}

        .block-container {{
            padding-top: 1.5rem;
            padding-bottom: 3rem;
            max-width: 1340px;
        }}

        .stApp h1, .stApp h2, .stApp h3, .stApp h4 {{
            font-family: 'Inter', sans-serif !important;
            color: {text_main} !important;
            letter-spacing: -0.02em;
            font-weight: 700;
        }}
        .stApp p, .stApp label, .stApp li, .stCaption, div[data-testid="stCaptionContainer"] p {{
            color: {text_body} !important;
        }}

        /* Hero Box */
        .hero-box {{
            background: {card_bg};
            border: 1px solid {card_border};
            border-radius: 20px;
            padding: 2.3rem 2rem;
            margin-bottom: 1.6rem;
            text-align: center;
            box-shadow: 0 12px 30px -15px rgba(15, 23, 42, {shadow_val});
        }}
        .hero-badge {{
            display: inline-flex;
            align-items: center;
            gap: 8px;
            border: 1px solid rgba(245, 158, 11, 0.4);
            background: rgba(245, 158, 11, 0.12);
            color: {badge_text};
            font-size: 0.76rem;
            font-weight: 600;
            padding: 0.3rem 0.9rem;
            border-radius: 9999px;
            margin-bottom: 1rem;
        }}
        .hero-dot {{
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background-color: #f59e0b;
            display: inline-block;
        }}
        .hero-title {{
            font-size: 2.05rem;
            font-weight: 800;
            color: {text_main};
            line-height: 1.2;
            margin: 0 auto 0.75rem auto;
            max-width: 880px;
        }}
        .hero-gradient {{
            background: linear-gradient(90deg, #f59e0b, #d97706, #0ea5e9);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }}
        .hero-sub {{
            color: {text_sub};
            font-size: 0.96rem;
            max-width: 720px;
            margin: 0 auto 1.2rem auto;
            line-height: 1.55;
        }}
        .hero-stats {{
            display: inline-grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 1.5rem;
            background: {stat_bg};
            border: 1px solid {card_border};
            border-radius: 14px;
            padding: 0.75rem 1.8rem;
        }}
        .hero-stat-val {{ font-size: 1.05rem; font-weight: 800; color: {text_main}; }}
        .hero-stat-val.amber {{ color: #f59e0b; }}
        .hero-stat-val.emerald {{ color: #10b981; }}
        .hero-stat-lbl {{ font-size: 0.7rem; color: {text_sub}; }}

        /* Cards & Metrics */
        div[data-testid="stMetric"], .pred-card, .syariah-card, div[data-testid="stPlotlyChart"] {{
            background: {card_bg};
            border: 1px solid {card_border};
            border-radius: 16px;
        }}
        div[data-testid="stMetric"] {{
            padding: 1.1rem 1.25rem;
            transition: transform 0.2s ease, border-color 0.2s ease;
        }}
        div[data-testid="stMetric"]:hover {{
            transform: translateY(-3px);
            border-color: rgba(56, 189, 248, 0.45);
        }}
        div[data-testid="stMetric"] [data-testid="stMetricLabel"] p {{
            color: {text_sub} !important;
            font-size: 0.76rem !important;
            font-weight: 600 !important;
            text-transform: uppercase;
        }}
        div[data-testid="stMetric"] [data-testid="stMetricValue"] {{
            color: {text_main} !important;
            font-weight: 800 !important;
            font-size: 1.65rem !important;
        }}

        .pred-card {{
            padding: 1.25rem 1.35rem;
            height: 100%;
            transition: transform 0.2s ease;
        }}
        .pred-card:hover {{ transform: translateY(-3px); }}
        .pred-card.blue {{ border-top: 3px solid #38bdf8; }}
        .pred-card.amber {{ border-top: 3px solid #f59e0b; }}
        .pred-card.emerald {{ border-top: 3px solid #10b981; }}
        .pred-card .pc-label {{ font-size: 0.74rem; font-weight: 700; text-transform: uppercase; color: {text_sub}; margin-bottom: 0.4rem; }}
        .pred-card .pc-value {{ font-size: 2.1rem; font-weight: 800; color: {text_main}; line-height: 1.1; margin-bottom: 0.45rem; }}
        .pred-card.amber .pc-value {{ color: #f59e0b; }}
        .pred-card.emerald .pc-value {{ color: #10b981; }}
        .pred-card .pc-sub {{ font-size: 0.79rem; color: {text_sub}; margin-top: 0.4rem; }}

        .pc-pill {{ display: inline-block; font-size: 0.74rem; font-weight: 600; padding: 0.18rem 0.62rem; border-radius: 9999px; }}
        .pc-pill.up {{ background: rgba(16, 185, 129, 0.15); color: #10b981; }}
        .pc-pill.down {{ background: rgba(244, 63, 94, 0.15); color: #f43f5e; }}
        .pc-pill.neutral {{ background: rgba(148, 163, 184, 0.15); color: {text_sub}; }}

        .nowcast-box {{
            background: {card_bg};
            border: 1px solid rgba(245, 158, 11, 0.3);
            border-left: 4px solid #f59e0b;
            border-radius: 14px;
            padding: 0.95rem 1.25rem;
            margin: 0.9rem 0 1.25rem 0;
        }}
        .nowcast-title {{ font-size: 0.84rem; font-weight: 700; color: #f59e0b; margin-bottom: 0.2rem; }}
        .nowcast-desc {{ font-size: 0.86rem; color: {text_body}; line-height: 1.5; }}

        .eq-box {{
            background: {eq_bg};
            color: {eq_text};
            border-left: 4px solid #f59e0b;
            border-radius: 12px;
            padding: 0.9rem 1.25rem;
            font-family: "JetBrains Mono", Consolas, monospace;
            font-size: 0.92rem;
            margin-bottom: 1rem;
        }}

        .syariah-card {{ padding: 1.25rem; height: 100%; transition: transform 0.2s ease, border-color 0.2s ease; }}
        .syariah-card:hover {{ transform: translateY(-3px); border-color: rgba(16, 185, 129, 0.5); }}
        .syariah-card.amber:hover {{ border-color: rgba(245, 158, 11, 0.5); }}
        .syariah-card.blue:hover {{ border-color: rgba(56, 189, 248, 0.5); }}
        .syariah-pill {{ display: inline-block; background: rgba(16, 185, 129, 0.15); color: #10b981; font-size: 0.72rem; font-weight: 700; padding: 0.22rem 0.65rem; border-radius: 8px; margin-bottom: 0.75rem; }}
        .syariah-pill.amber {{ background: rgba(245, 158, 11, 0.15); color: #d97706; }}
        .syariah-pill.blue {{ background: rgba(56, 189, 248, 0.15); color: #0284c7; }}
        .syariah-card h4 {{ margin: 0 0 0.45rem 0; font-size: 1rem; color: {text_main} !important; }}
        .syariah-card p {{ font-size: 0.83rem; color: {text_sub} !important; line-height: 1.55; margin: 0; }}

        div[data-testid="stPlotlyChart"] {{ padding: 0.6rem 0.65rem 0.2rem 0.65rem; }}

        /* Buttons */
        div.stButton > button, div.stDownloadButton > button {{
            background: {btn_bg} !important;
            color: {btn_text} !important;
            border: 1px solid {card_border} !important;
            border-radius: 10px !important;
            font-weight: 600 !important;
        }}
        div.stButton > button:hover, div.stDownloadButton > button:hover {{
            border-color: #38bdf8 !important;
        }}
        div.stButton > button[kind="primary"] {{
            background: linear-gradient(90deg, #f59e0b, #d97706) !important;
            color: #070d1a !important;
            border: none !important;
        }}

        /* Sidebar */
        section[data-testid="stSidebar"] {{
            background-color: {sidebar_bg} !important;
            border-right: 1px solid {card_border};
        }}
        .sidebar-brand {{ font-size: 1.2rem; font-weight: 800; color: {text_main}; }}
        .sidebar-brand span {{ color: #f59e0b; }}
        .sidebar-tag {{ font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.08em; color: {text_sub}; }}
        .sidebar-note {{
            background: {note_bg};
            border: 1px solid rgba(245, 158, 11, 0.3);
            border-radius: 10px;
            padding: 0.75rem 0.85rem;
            font-size: 0.78rem;
            color: {text_body};
            line-height: 1.48;
        }}

        section[data-testid="stFileUploaderDropzone"] {{
            background: {card_bg} !important;
            border: 2px dashed rgba(56, 189, 248, 0.35) !important;
            border-radius: 14px !important;
        }}

        footer {{ visibility: hidden; }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_hero_header() -> None:
    st.markdown(
        """
        <div class="hero-box">
            <div class="hero-badge"><span class="hero-dot"></span> Dataset Resmi Kepmen ESDM &amp; EIA Tahun 2026</div>
            <div class="hero-title">
                Selamat Datang di <span class="hero-gradient">Sistem Prediksi Harga Minyak Mentah</span> (ICP &amp; Dated Brent)
            </div>
            <p class="hero-sub">
                Platform analisis pasar energi berbasis <b>Linear Regression</b> dan perspektif <b>Ekonomi Syariah</b>
                untuk melakukan <i>nowcasting</i> Desember 2026, prediksi massal lewat <b>Upload File</b>,
                serta simulasi skenario (<b>2027+</b>).
            </p>
            <div class="hero-stats">
                <div>
                    <div class="hero-stat-val">11 Bulan</div>
                    <div class="hero-stat-lbl">Data Aktual 2026</div>
                </div>
                <div style="border-left:1px solid rgba(148,163,184,0.2); border-right:1px solid rgba(148,163,184,0.2); padding:0 1.2rem;">
                    <div class="hero-stat-val amber">4 Model</div>
                    <div class="hero-stat-lbl">Linear Regression</div>
                </div>
                <div>
                    <div class="hero-stat-val emerald">Syariah</div>
                    <div class="hero-stat-lbl">Perspektif &amp; Rekomendasi</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_pred_card(
    label: str,
    value_str: str,
    badge_text: str,
    badge_kind: str = "neutral",
    sub_text: str = "",
    accent: str = "blue",
) -> None:
    st.markdown(
        f"""
        <div class="pred-card {accent}">
            <div class="pc-label">{label}</div>
            <div class="pc-value">{value_str}</div>
            <span class="pc-pill {badge_kind}">{badge_text}</span>
            <div class="pc-sub">{sub_text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_plotly_layout(
    fig: go.Figure,
    title: str = "",
    yaxis_title: str = "USD / Barel",
    xaxis_title: str = "",
    height: int = 410,
    hovermode: str = "x unified",
) -> go.Figure:
    is_dark = st.session_state.get("theme_mode", "Dark") == "Dark"
    title_color = "#f8fafc" if is_dark else "#0f172a"
    tick_color = "#94a3b8" if is_dark else "#475569"
    grid_color = "rgba(148, 163, 184, 0.12)" if is_dark else "rgba(148, 163, 184, 0.25)"
    plot_bg = "rgba(7, 13, 26, 0.35)" if is_dark else "rgba(248, 250, 252, 0.6)"
    legend_bg = "rgba(15, 23, 42, 0.5)" if is_dark else "rgba(255, 255, 255, 0.8)"
    hover_bg = "#070d1a" if is_dark else "#0f172a"

    fig.update_layout(
        title=dict(text=title, font=dict(size=14.5, color=title_color, family="Inter, sans-serif"), x=0.01),
        font=dict(family="Inter, system-ui, sans-serif", size=12, color=tick_color),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=plot_bg,
        height=height,
        margin=dict(l=52, r=24, t=54, b=46),
        hovermode=hovermode,
        xaxis=dict(title=xaxis_title, showgrid=True, gridcolor=grid_color, tickfont=dict(color=tick_color), zeroline=False),
        yaxis=dict(title=yaxis_title, showgrid=True, gridcolor=grid_color, tickfont=dict(color=tick_color), zeroline=False),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0, bgcolor=legend_bg, font=dict(size=11.5, color=title_color)),
        hoverlabel=dict(bgcolor=hover_bg, bordercolor="#38bdf8", font_size=12, font_color="#ffffff"),
    )
    return fig


def format_equation(target: str, intercept: float, coefficients: dict) -> str:
    parts = [f"{intercept:.4f}"]
    for feat, coef in coefficients.items():
        sign = "+" if coef >= 0 else "−"
        parts.append(f"{sign} {abs(coef):.4f} × {feat}")
    return f"{target} = " + " ".join(parts)


@st.cache_resource
def load_artifact():
    if not MODEL_FILE.exists():
        return None
    return joblib.load(MODEL_FILE)


def synced_slider_and_input(
    label: str,
    key_prefix: str,
    min_val: float,
    max_val: float,
    default_val: float,
    step: float = 0.25,
) -> float:
    sk_slider = f"{key_prefix}_slider"
    sk_num = f"{key_prefix}_num"

    if sk_slider not in st.session_state:
        st.session_state[sk_slider] = float(default_val)
    if sk_num not in st.session_state:
        st.session_state[sk_num] = float(default_val)

    def _from_slider() -> None:
        st.session_state[sk_num] = round(float(st.session_state[sk_slider]), 2)

    def _from_num() -> None:
        clamped = min(max(float(st.session_state[sk_num]), min_val), max_val)
        st.session_state[sk_num] = round(clamped, 2)
        st.session_state[sk_slider] = round(clamped, 2)

    c_lbl, c_num = st.columns([1.8, 1.0])
    with c_lbl:
        st.markdown(f"<div style='font-weight:600;padding-top:0.45rem;'>{label}</div>", unsafe_allow_html=True)
    with c_num:
        st.number_input(
            label,
            min_value=float(min_val),
            max_value=float(max_val),
            step=float(step),
            format="%.2f",
            key=sk_num,
            on_change=_from_num,
            label_visibility="collapsed",
        )
    val = st.slider(
        label,
        min_value=float(min_val),
        max_value=float(max_val),
        step=float(step),
        key=sk_slider,
        on_change=_from_slider,
        label_visibility="collapsed",
    )
    return float(val)


def render_ringkasan(artifact: dict) -> None:
    monthly_df = artifact["monthly_data"].copy()
    daily_df = artifact["daily_raw_data"].copy()
    dec_pred = artifact["dec_2026_predictions"]

    complete_df = monthly_df.dropna(subset=["Dated_Brent", "ICP"]).copy().reset_index(drop=True)
    avg_dated = complete_df["Dated_Brent"].mean()
    avg_icp = complete_df["ICP"].mean()
    avg_diff = complete_df["Selisih"].mean()

    last_db, prev_db = complete_df["Dated_Brent"].iloc[-1], complete_df["Dated_Brent"].iloc[-2]
    last_db_m, prev_db_m = complete_df["Bulan"].iloc[-1], complete_df["Bulan"].iloc[-2]
    last_icp, prev_icp = complete_df["ICP"].iloc[-1], complete_df["ICP"].iloc[-2]
    last_eb, prev_eb = monthly_df["EIA_Brent_Avg"].iloc[-1], monthly_df["EIA_Brent_Avg"].iloc[-2]
    last_eb_m, prev_eb_m = monthly_df["Bulan"].iloc[-1], monthly_df["Bulan"].iloc[-2]
    last_ew, prev_ew = monthly_df["EIA_WTI_Avg"].iloc[-1], monthly_df["EIA_WTI_Avg"].iloc[-2]

    st.subheader("Indikator Kunci Minyak Mentah 2026")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric(f"Dated Brent ({last_db_m})", f"${last_db:.2f}", f"{last_db - prev_db:+.2f} vs {prev_db_m}")
    k2.metric(f"ICP Kepmen ({last_db_m})", f"${last_icp:.2f}", f"{last_icp - prev_icp:+.2f} vs {prev_db_m}")
    k3.metric(f"EIA Brent Spot ({last_eb_m})", f"${last_eb:.2f}", f"{last_eb - prev_eb:+.2f} vs {prev_eb_m}")
    k4.metric(f"EIA WTI Spot ({last_eb_m})", f"${last_ew:.2f}", f"{last_ew - prev_ew:+.2f} vs {prev_eb_m}")

    st.markdown(
        f"""
        <div class="nowcast-box">
            <div class="nowcast-title">Nowcasting Desember 2026 ({dec_pred['Hari_Data_EIA']} Hari Data Spot EIA)</div>
            <div class="nowcast-desc">
                EIA Brent <strong>${dec_pred['EIA_Brent_Avg']:.2f}</strong> &amp; EIA WTI <strong>${dec_pred['EIA_WTI_Avg']:.2f}</strong>
                &nbsp;•&nbsp; Dated Brent (Model C): <strong>${dec_pred['Dated_Brent_pred_model_c']:.2f}</strong>
                &nbsp;•&nbsp; ICP (Model B): <strong>${dec_pred['ICP_pred_model_b']:.2f}</strong>
                &nbsp;•&nbsp; ICP Berantai (C→A): <strong>${dec_pred['ICP_pred_model_c_to_a']:.2f}</strong>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    n1, n2, n3 = st.columns(3)
    with n1:
        diff_db = dec_pred["Dated_Brent_pred_model_c"] - avg_dated
        render_pred_card("Nowcast Dated Brent (Des 2026)", f"${dec_pred['Dated_Brent_pred_model_c']:.2f}", f"{diff_db:+.2f} vs avg 2026", "up" if diff_db >= 0 else "down", f"Model C • Rata-rata Jan–Nov: ${avg_dated:.2f}/barel", accent="blue")
    with n2:
        diff_icp_b = dec_pred["ICP_pred_model_b"] - avg_icp
        render_pred_card("Nowcast ICP — Model B (Des 2026)", f"${dec_pred['ICP_pred_model_b']:.2f}", f"{diff_icp_b:+.2f} vs avg 2026", "up" if diff_icp_b >= 0 else "down", f"Langsung dari EIA • Spread vs DB: {dec_pred['Selisih_model_b']:+.2f}", accent="amber")
    with n3:
        diff_icp_ca = dec_pred["ICP_pred_model_c_to_a"] - avg_icp
        render_pred_card("Nowcast ICP — Model C → A (Des 2026)", f"${dec_pred['ICP_pred_model_c_to_a']:.2f}", f"{diff_icp_ca:+.2f} vs avg 2026", "up" if diff_icp_ca >= 0 else "down", f"Berantai via Dated Brent • Spread: {dec_pred['Selisih_model_c_to_a']:+.2f}", accent="emerald")

    st.markdown("")

    fig_line = go.Figure()
    months = monthly_df["Bulan"].tolist()

    fig_line.add_trace(go.Scatter(x=months, y=monthly_df["Dated_Brent"], name="Dated Brent", mode="lines+markers", line=dict(color=ELECTRIC, width=2.8), marker=dict(size=7, color=ELECTRIC)))
    fig_line.add_trace(go.Scatter(x=months, y=monthly_df["ICP"], name="ICP", mode="lines+markers", line=dict(color=AMBER, width=2.8), marker=dict(size=7, symbol="square", color=AMBER), fill="tozeroy", fillcolor="rgba(245, 158, 11, 0.08)"))
    fig_line.add_trace(go.Scatter(x=months, y=monthly_df["EIA_Brent_Avg"], name="EIA Brent Avg", mode="lines+markers", line=dict(color=SLATE_MUTED, width=2, dash="dash"), marker=dict(size=6, color=SLATE_MUTED)))
    fig_line.add_trace(go.Scatter(x=months, y=monthly_df["EIA_WTI_Avg"], name="EIA WTI Avg", mode="lines+markers", line=dict(color=EMERALD, width=1.8, dash="dot"), marker=dict(size=6, symbol="diamond", color=EMERALD)))
    fig_line.add_trace(go.Scatter(x=["Desember", "Desember"], y=[dec_pred["Dated_Brent_pred_model_c"], dec_pred["ICP_pred_model_b"]], name="Nowcast Des 2026", mode="markers", marker=dict(size=14, symbol="star", color=[ELECTRIC, AMBER_LIGHT], line=dict(color="#ffffff", width=1))))

    style_plotly_layout(fig_line, title="Tren Harga Bulanan 2026 & Nowcast Desember", yaxis_title="Harga (USD / Barel)", height=430)
    fig_line.update_xaxes(categoryorder="array", categoryarray=months)
    st.plotly_chart(fig_line, width="stretch")

    col_l, col_r = st.columns([1.0, 1.25])
    with col_l:
        spread_vals = complete_df["Selisih"].tolist()
        bar_colors = ["rgba(244, 63, 94, 0.8)" if v <= -3.5 else "rgba(245, 158, 11, 0.8)" for v in spread_vals]
        fig_spread = go.Figure()
        fig_spread.add_trace(go.Bar(x=complete_df["Bulan"], y=spread_vals, name="Spread", marker=dict(color=bar_colors), text=[f"${v:.2f}" for v in spread_vals], textposition="outside"))
        fig_spread.add_hline(y=avg_diff, line_dash="dash", line_color=ELECTRIC, line_width=1.5, annotation_text=f"Rata-rata: ${avg_diff:.2f}", annotation_font=dict(color=ELECTRIC, size=11))
        style_plotly_layout(fig_spread, title="Selisih (Spread) ICP − Dated Brent", yaxis_title="Selisih (USD / Barel)", height=390, hovermode="x")
        fig_spread.update_yaxes(range=[min(spread_vals) - 1.6, 0.9])
        fig_spread.update_xaxes(tickangle=-25)
        st.plotly_chart(fig_spread, width="stretch")

    with col_r:
        fig_daily = go.Figure()
        fig_daily.add_trace(go.Scatter(x=daily_df["Tanggal"], y=daily_df["Brent"], name="Brent Spot", mode="lines", line=dict(color=ELECTRIC, width=2.0), fill="tozeroy", fillcolor="rgba(56, 189, 248, 0.08)"))
        fig_daily.add_trace(go.Scatter(x=daily_df["Tanggal"], y=daily_df["WTI"], name="WTI Spot", mode="lines", line=dict(color=AMBER, width=1.8)))
        style_plotly_layout(fig_daily, title="Tren Harga Spot Harian EIA 2026", yaxis_title="Harga (USD / Barel)", height=390)
        fig_daily.update_xaxes(type="date", rangeslider=dict(visible=True, thickness=0.07))
        st.plotly_chart(fig_daily, width="stretch")

    st.subheader("Tabel Data Bulanan 2026 (`data_minyak.csv`)")
    st.dataframe(monthly_df, hide_index=True, width="stretch")
    if CSV_FILE.exists():
        st.download_button("⬇️ Unduh data_minyak.csv", data=CSV_FILE.read_bytes(), file_name="data_minyak.csv", mime="text/csv")


def render_evaluasi(artifact: dict) -> None:
    models = artifact["models"]
    st.subheader("Evaluasi & Perbandingan 4 Model Linear Regression")
    st.caption("Validasi menggunakan **split kronologis 80% Train / 20% Test** tanpa pengacakan.")

    rows = []
    for key in ["model_a", "model_b", "model_c", "model_d"]:
        m = models[key]
        mt = m["metrics_test"]
        rows.append({"Model": m["name"], "Granularitas": m["granularity"], "Split": f"{m['n_train']} / {m['n_test']}", "Periode Uji": m["test_period"], "MAE (USD)": mt["MAE"], "RMSE (USD)": mt["RMSE"], "R²": mt["R2"], "MAPE (%)": mt["MAPE"]})
    st.dataframe(pd.DataFrame(rows).style.format({"MAE (USD)": "${:.4f}", "RMSE (USD)": "${:.4f}", "R²": "{:.4f}", "MAPE (%)": "{:.2f}%"}), hide_index=True, width="stretch")

    short_names = ["A: ICP~DB", "B: ICP~EIA", "C: DB~EIA", "D: Harian"]
    bar_palette = [ELECTRIC, AMBER, EMERALD, SLATE_MUTED]
    is_dark = st.session_state.get("theme_mode", "Dark") == "Dark"
    fig_cmp = make_subplots(rows=1, cols=4, subplot_titles=("MAE (USD) ↓", "RMSE (USD) ↓", "R² Score ↑", "MAPE (%) ↓"), horizontal_spacing=0.07)
    for idx_col, (metric_key, fmt) in enumerate([("MAE", "${:.2f}"), ("RMSE", "${:.2f}"), ("R2", "{:.3f}"), ("MAPE", "{:.2f}%")], start=1):
        vals = [models[k]["metrics_test"][metric_key] for k in ["model_a", "model_b", "model_c", "model_d"]]
        fig_cmp.add_trace(go.Bar(x=short_names, y=vals, marker=dict(color=bar_palette), text=[fmt.format(v) for v in vals], textposition="outside", showlegend=False), row=1, col=idx_col)
        fig_cmp.update_yaxes(range=[0, max(vals) * 1.28], showgrid=True, gridcolor="rgba(148,163,184,0.16)", row=1, col=idx_col)
    fig_cmp.update_layout(
        title=dict(text="Perbandingan Metrik Evaluasi pada Data Uji", font=dict(color="#f8fafc" if is_dark else "#0f172a", size=14.5)),
        font=dict(family="Inter, sans-serif", size=12, color="#94a3b8" if is_dark else "#475569"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(7,13,26,0.35)" if is_dark else "rgba(248,250,252,0.6)",
        height=340,
        margin=dict(l=40, r=20, t=70, b=46),
    )
    st.plotly_chart(fig_cmp, width="stretch")

    st.divider()
    model_options = {f"{models[k]['name']} ({models[k]['granularity']})": k for k in ["model_a", "model_b", "model_c", "model_d"]}
    m = models[model_options[st.selectbox("Pilih model untuk dianalisis:", list(model_options.keys()))]]
    st.markdown(f"<div class='eq-box'>ŷ &nbsp;|&nbsp; {format_equation(m['target'], m['intercept'], m['coefficients'])}</div>", unsafe_allow_html=True)

    mc1, mc2, mc3, mc4 = st.columns(4)
    mc1.metric("MAE (Test)", f"${m['metrics_test']['MAE']:.4f}")
    mc2.metric("RMSE (Test)", f"${m['metrics_test']['RMSE']:.4f}")
    mc3.metric("R² (Test)", f"{m['metrics_test']['R2']:.4f}")
    mc4.metric("MAPE (Test)", f"{m['metrics_test']['MAPE']:.2f}%")

    all_labels = m["train_labels"] + m["test_labels"]
    fig_ts = go.Figure()
    fig_ts.add_trace(go.Scatter(x=all_labels, y=m["y_train_actual"] + m["y_test_actual"], name="Aktual", mode="lines+markers" if m["granularity"] == "Bulanan" else "lines", line=dict(color=ELECTRIC, width=2.4)))
    fig_ts.add_trace(go.Scatter(x=all_labels, y=m["y_train_pred"] + m["y_test_pred"], name="Prediksi", mode="lines+markers" if m["granularity"] == "Bulanan" else "lines", line=dict(color=AMBER, width=2.2, dash="dash")))
    fig_ts.add_vrect(x0=all_labels[m["split_idx"]], x1=all_labels[-1], fillcolor="rgba(245, 158, 11, 0.1)", line_width=0, annotation_text="Area Data Uji (20%)", annotation_font=dict(color=AMBER_LIGHT))
    style_plotly_layout(fig_ts, title="Aktual vs Prediksi (Kronologis)", yaxis_title="Harga (USD / Barel)", height=400)
    st.plotly_chart(fig_ts, width="stretch")


BULAN_LIST = ["Januari", "Februari", "Maret", "April", "Mei", "Juni", "Juli", "Agustus", "September", "Oktober", "November", "Desember"]
TAHUN_LIST = [2026, 2027, 2028]


def df_to_excel_bytes(df: pd.DataFrame, sheet_name: str = "Hasil_Prediksi") -> bytes:
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name=sheet_name)
    buffer.seek(0)
    return buffer.getvalue()


def get_template_dataframe() -> pd.DataFrame:
    return pd.DataFrame({"Bulan": ["Januari", "Februari", "Maret", "April"], "Tahun": [2027, 2027, 2027, 2027], "EIA_Brent_Avg": [92.50, 95.00, 98.20, 94.00], "EIA_WTI_Avg": [83.50, 86.00, 88.80, 85.10], "Dated_Brent": [93.00, None, None, 94.50]})


def render_simulasi(artifact: dict) -> None:
    models = artifact["models"]
    dec_pred = artifact["dec_2026_predictions"]
    monthly_df = artifact["monthly_data"].copy()
    monthly_complete = monthly_df.dropna(subset=["Dated_Brent", "ICP"]).copy()
    if "riwayat_simulasi" not in st.session_state:
        st.session_state["riwayat_simulasi"] = []

    avg_dated_2026 = float(monthly_complete["Dated_Brent"].mean())
    avg_icp_2026 = float(monthly_complete["ICP"].mean())

    st.subheader("Simulasi Prediksi Harga Interaktif (2026–2028)")
    p_col1, p_col2, _ = st.columns([1.1, 0.9, 2.0])
    bulan_target = p_col1.selectbox("Bulan Target", BULAN_LIST, index=0)
    tahun_target = p_col2.selectbox("Tahun Target", TAHUN_LIST, index=1)
    periode_target = f"{bulan_target} {tahun_target}"

    c_ctrl, c_out = st.columns([1.3, 1.0])
    with c_ctrl:
        eia_brent = synced_slider_and_input("EIA Brent Avg (USD/Barel)", "sim_eb", 40.0, 160.0, round(dec_pred["EIA_Brent_Avg"], 2))
        eia_wti = synced_slider_and_input("EIA WTI Avg (USD/Barel)", "sim_ew", 35.0, 150.0, round(dec_pred["EIA_WTI_Avg"], 2))
        db_input = synced_slider_and_input("Dated Brent Aktual (untuk Model A)", "sim_db", 40.0, 160.0, round(dec_pred["Dated_Brent_pred_model_c"], 2))

        pred_db = float(models["model_c"]["model"].predict(np.array([[eia_brent]]))[0])
        pred_icp_b = float(models["model_b"]["model"].predict(np.array([[eia_brent, eia_wti]]))[0])
        pred_icp_a = float(models["model_a"]["model"].predict(np.array([[db_input]]))[0])

        if st.button("Hitung Prediksi & Simpan ke Riwayat", type="primary"):
            st.session_state["riwayat_simulasi"].append({"Periode Target": periode_target, "EIA Brent": round(eia_brent, 2), "EIA WTI": round(eia_wti, 2), "Prediksi Dated Brent": round(pred_db, 2), "Prediksi ICP": round(pred_icp_b, 2), "Waktu": datetime.now().strftime("%Y-%m-%d %H:%M:%S")})
            st.success(f"Prediksi **{periode_target}** tersimpan!")

    with c_out:
        diff_b = pred_icp_b - avg_icp_2026
        render_pred_card(f"Estimasi ICP (Model B) — {periode_target}", f"${pred_icp_b:.2f}", f"{diff_b:+.2f} vs avg 2026", "up" if diff_b >= 0 else "down", f"Rata-rata ICP 2026: ${avg_icp_2026:.2f}/barel", accent="amber")
        st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
        diff_db = pred_db - avg_dated_2026
        render_pred_card("Estimasi Dated Brent (Model C)", f"${pred_db:.2f}", f"{diff_db:+.2f} vs avg 2026", "up" if diff_db >= 0 else "down", f"Estimasi ICP dari Model A: ${pred_icp_a:.2f}/barel", accent="blue")

    if st.session_state["riwayat_simulasi"]:
        st.divider()
        st.subheader("Riwayat Simulasi Prediksi")
        hist_df = pd.DataFrame(st.session_state["riwayat_simulasi"])
        st.dataframe(hist_df, hide_index=True, width="stretch")
        st.download_button("⬇️ Download Riwayat CSV", data=hist_df.to_csv(index=False).encode("utf-8"), file_name="hasil_prediksi_2027.csv", mime="text/csv")


def render_upload_prediksi(artifact: dict) -> None:
    models = artifact["models"]
    st.subheader("Upload File & Prediksi Massal (Batch Forecasting)")
    tpl_df = get_template_dataframe()
    t1, t2, _ = st.columns([1.2, 1.3, 2.5])
    t1.download_button("📥 Download Template CSV", data=tpl_df.to_csv(index=False).encode("utf-8"), file_name="template_prediksi_minyak.csv", mime="text/csv")
    t2.download_button("📥 Download Template Excel", data=df_to_excel_bytes(tpl_df), file_name="template_prediksi_minyak.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

    uploaded = st.file_uploader("Unggah file skenario (.csv atau .xlsx)", type=["csv", "xlsx"])
    if uploaded is None:
        st.info("Kolom wajib: `EIA_Brent_Avg` & `EIA_WTI_Avg` (opsional: `Bulan`, `Tahun`, `Dated_Brent`).")
        return

    df_in = pd.read_csv(uploaded) if uploaded.name.lower().endswith(".csv") else pd.read_excel(uploaded, engine="openpyxl")
    df_in.columns = [str(c).strip() for c in df_in.columns]
    result_df = df_in.copy()

    if "EIA_Brent_Avg" in result_df.columns and "EIA_WTI_Avg" in result_df.columns:
        eb = pd.to_numeric(result_df["EIA_Brent_Avg"], errors="coerce")
        ew = pd.to_numeric(result_df["EIA_WTI_Avg"], errors="coerce")
        result_df["Prediksi_Dated_Brent"] = np.where(eb.notna(), np.round(models["model_c"]["model"].predict(eb.fillna(0).to_numpy().reshape(-1, 1)), 2), np.nan)
        result_df["Prediksi_ICP"] = np.where(eb.notna() & ew.notna(), np.round(models["model_b"]["model"].predict(np.column_stack([eb.fillna(0), ew.fillna(0)])), 2), np.nan)

    st.success(f"Berhasil memproses **{len(result_df)} baris data**.")
    st.dataframe(result_df, hide_index=True, width="stretch")
    st.download_button("📊 Download Hasil Prediksi (CSV)", data=result_df.to_csv(index=False).encode("utf-8"), file_name="hasil_prediksi_upload.csv", mime="text/csv")


def render_syariah_rekomendasi() -> None:
    st.subheader("Nilai-Nilai Syariah dalam Analisis Harga Minyak")
    c1, c2, c3, c4 = st.columns(4)
    cards = [
        (c1, "Al-‘Adl & Ash-Shidq", "Keadilan & Transparansi", "Penyajian data aktual resmi (Kepmen ESDM & EIA) dan evaluasi model secara jujur mencegah asimetri informasi (<i>tadlis</i>)."),
        (c2, "Menghindari Gharar", "Mitigasi Ketidakpastian", "Pemodelan kuantitatif terukur membantu mengurangi spekulasi buta (<i>maysir</i>) dan ketidakpastian berlebihan dalam kontrak energi."),
        (c3, "Hifz al-Mal & Maslahah", "Perlindungan Aset & APBN", "Estimasi ICP yang akurat membantu menjaga stabilitas fiskal negara, melindungi subsidi energi tepat sasaran bagi rakyat kecil."),
        (c4, "Akad Energi Halal", "Transaksi Sektor Riil", "Hasil prediksi diarahkan untuk perencanaan jual beli fisik (<i>ba’i</i>) dan cadangan stok riil, bukan derivatif spekulatif."),
    ]
    for col, pill, title, desc in cards:
        with col:
            st.markdown(f'<div class="syariah-card"><div class="syariah-pill">{pill}</div><h4>{title}</h4><p>{desc}</p></div>', unsafe_allow_html=True)

    st.markdown("<div style='height:24px'></div>", unsafe_allow_html=True)
    st.subheader("Saran & Rekomendasi Strategis")
    r1, r2, r3 = st.columns(3)
    recs = [
        (r1, "amber", "01", "Pemerintah & Regulator", "Gunakan skenario moderat–konservatif untuk asumsi ICP APBN 2027 dan manfaatkan nowcasting EIA untuk respons cepat subsidi BBM."),
        (r2, "blue", "02", "Industri & Pelaku Usaha", "Lakukan stress-testing anggaran operasional dengan fitur Upload File dan terapkan lindung nilai berbasis syariah (<i>tahawwuth al-islami</i>)."),
        (r3, "", "03", "Pengembangan Riset Lanjutan", "Perluas dataset historis 3–5 tahun dan bandingkan Linear Regression dengan ARIMA, SARIMAX, atau LSTM serta variabel makro (DXY)."),
    ]
    for col, theme, num, title, desc in recs:
        with col:
            st.markdown(f'<div class="syariah-card {theme}"><div class="syariah-pill {theme}">{num}</div><h4>{title}</h4><p>{desc}</p></div>', unsafe_allow_html=True)


def main() -> None:
    if "theme_mode" not in st.session_state:
        st.session_state["theme_mode"] = "Dark"

    with st.sidebar:
        st.markdown('<div class="sidebar-brand">OilPriceID <span>2026</span></div>', unsafe_allow_html=True)
        st.markdown('<div class="sidebar-tag">Energy Analytics</div>', unsafe_allow_html=True)
        st.divider()

        theme_choice = st.radio(
            "Tema Tampilan",
            ["Dark", "Light"],
            index=0 if st.session_state["theme_mode"] == "Dark" else 1,
            horizontal=True,
        )
        st.session_state["theme_mode"] = "Dark" if "Dark" in theme_choice else "Light"
        st.divider()

        menu = st.radio(
            "Menu Navigasi",
            [
                "Ringkasan & Grafik",
                "Evaluasi Model",
                "Simulasi Prediksi Interaktif",
                "Upload File & Prediksi",
                "Nilai Syariah & Rekomendasi",
            ],
        )
        st.divider()

        st.markdown(
            """
            <div class="sidebar-note">
                <strong>Catatan Model:</strong><br/>
                Dilatih dengan data resmi Kepmen ESDM &amp; EIA 2026 untuk
                <em>nowcasting</em> Des 2026 serta simulasi proyeksi <strong>2027+</strong>.
            </div>
            """,
            unsafe_allow_html=True,
        )

    inject_custom_css(st.session_state["theme_mode"])
    artifact = load_artifact()

    if artifact is None:
        st.error("File model `model_minyak_lr.joblib` belum ditemukan. Jalankan `python train_and_evaluate.py` terlebih dahulu.")
        st.stop()

    render_hero_header()

    if menu == "Ringkasan & Grafik":
        render_ringkasan(artifact)
    elif menu == "Evaluasi Model":
        render_evaluasi(artifact)
    elif menu == "Simulasi Prediksi Interaktif":
        render_simulasi(artifact)
    elif menu == "Upload File & Prediksi":
        render_upload_prediksi(artifact)
    else:
        render_syariah_rekomendasi()


if __name__ == "__main__":
    main()