"""
Sistem Prediksi Harga Minyak Mentah (ICP & Dated Brent)
Dashboard Analisis, Evaluasi Model & Simulasi Prediksi Berbasis Linear Regression
(Dataset Resmi Kepmen ESDM & EIA 2026) — Tema Dual Mode (Dark / Light Glassmorphism).
"""

from datetime import datetime
import io
import os
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_FILE = BASE_DIR / "model_minyak_lr.joblib"
CSV_FILE = BASE_DIR / "data_minyak.csv"

EIA_API_URL = "https://api.eia.gov/v2/petroleum/pri/spt/data/"
EIA_REGISTER_URL = "https://www.eia.gov/opendata/register.php"
NAMA_BULAN_ID = {
    1: "Januari",
    2: "Februari",
    3: "Maret",
    4: "April",
    5: "Mei",
    6: "Juni",
    7: "Juli",
    8: "Agustus",
    9: "September",
    10: "Oktober",
    11: "November",
    12: "Desember",
}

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
        div.stButton > button[kind="primary"],
        div.stButton > button[kind="primary"] p {{
            background: linear-gradient(90deg, #f59e0b, #d97706) !important;
            color: #070d1a !important;
            border: none !important;
        }}
        div.stButton > button[kind="primary"] p {{
            background: transparent !important;
        }}

        /* Perbaikan kontras teks pada alert (st.success / info / warning / error) */
        div[data-testid="stAlert"] > div,
        div[data-testid="stAlert"] div[role="alert"] {{
            background: {("rgba(15, 23, 42, 0.92)" if is_dark else "#f8fafc")} !important;
            border: 1px solid {("rgba(148, 163, 184, 0.28)" if is_dark else "#cbd5e1")} !important;
            border-radius: 12px !important;
        }}
        div[data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]) > div {{
            background: {("rgba(6, 78, 59, 0.42)" if is_dark else "#ecfdf5")} !important;
            border-color: {("rgba(16, 185, 129, 0.55)" if is_dark else "#6ee7b7")} !important;
        }}
        div[data-testid="stAlert"]:has([data-testid="stAlertContentInfo"]) > div {{
            background: {("rgba(12, 74, 110, 0.42)" if is_dark else "#eff6ff")} !important;
            border-color: {("rgba(56, 189, 248, 0.55)" if is_dark else "#93c5fd")} !important;
        }}
        div[data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]) > div {{
            background: {("rgba(120, 53, 15, 0.42)" if is_dark else "#fffbeb")} !important;
            border-color: {("rgba(245, 158, 11, 0.6)" if is_dark else "#fcd34d")} !important;
        }}
        div[data-testid="stAlert"]:has([data-testid="stAlertContentError"]) > div {{
            background: {("rgba(127, 29, 29, 0.42)" if is_dark else "#fef2f2")} !important;
            border-color: {("rgba(244, 63, 94, 0.55)" if is_dark else "#fca5a5")} !important;
        }}
        div[data-testid="stAlert"] p,
        div[data-testid="stAlert"] li,
        div[data-testid="stAlert"] span,
        div[data-testid="stAlert"] strong {{
            color: {("#f8fafc" if is_dark else "#0f172a")} !important;
        }}
        div[data-testid="stAlert"] code {{
            background: {("rgba(255, 255, 255, 0.14)" if is_dark else "rgba(15, 23, 42, 0.08)")} !important;
            color: {("#fde68a" if is_dark else "#0f172a")} !important;
            border-radius: 4px;
            padding: 0.08rem 0.32rem;
        }}
        div[data-testid="stAlert"] a {{
            color: {("#38bdf8" if is_dark else "#1d4ed8")} !important;
            text-decoration: underline;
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
    """Muat model joblib; jika hilang atau gagal karena beda versi sklearn di cloud, latih ulang otomatis."""
    retrained = False
    artifact = None
    if MODEL_FILE.exists():
        try:
            artifact = joblib.load(MODEL_FILE)
        except Exception:
            artifact = None

    if artifact is None:
        excel_path = BASE_DIR / "Ringkasan_Bulanan_Minyak_2026.xlsx"
        if excel_path.exists():
            import train_and_evaluate

            train_and_evaluate.main()
            artifact = joblib.load(MODEL_FILE)
            retrained = True

    if artifact is not None and isinstance(artifact, dict):
        artifact.setdefault("metadata", {})
        artifact["metadata"]["auto_retrained"] = retrained
    return artifact


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Hitung MAE, RMSE, R², dan MAPE (%) untuk evaluasi model & baseline."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_true - y_pred
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    nz = y_true != 0
    mape = float(np.mean(np.abs(err[nz] / y_true[nz])) * 100.0) if np.any(nz) else float("nan")
    return {"MAE": mae, "RMSE": rmse, "R2": r2, "MAPE": mape}


def compute_naive_baseline(y_train: list, y_test: list) -> tuple[np.ndarray, dict]:
    """Naive Last-Value Baseline: prediksi t = nilai aktual t-1 (untuk t=0 memakai akhir data latih)."""
    y_tr = np.asarray(y_train, dtype=float)
    y_te = np.asarray(y_test, dtype=float)
    y_naive = np.empty_like(y_te)
    y_naive[0] = y_tr[-1]
    if len(y_te) > 1:
        y_naive[1:] = y_te[:-1]
    return y_naive, compute_regression_metrics(y_te, y_naive)


def get_eia_api_key() -> tuple[str, str]:
    """Ambil EIA API Key dari input sidebar, Streamlit Secrets, atau environment variable."""
    manual_key = str(st.session_state.get("eia_api_key_input", "")).strip()
    if manual_key:
        return manual_key, "Sidebar Input"

    try:
        secret_key = str(st.secrets.get("EIA_API_KEY", "")).strip()
        if secret_key and secret_key != "ISI_API_KEY_EIA_ANDA_DI_SINI":
            return secret_key, "Streamlit Secrets"
    except Exception:
        pass

    env_key = os.environ.get("EIA_API_KEY", "").strip()
    if env_key:
        return env_key, "Environment Variable"

    return "", ""


@st.cache_data(ttl=3600, show_spinner="Mengambil data resmi dari EIA Open Data API v2...")
def fetch_eia_spot_prices(api_key: str, frequency: str = "daily", length: int = 400) -> pd.DataFrame:
    """Ambil harga spot resmi Europe Brent (RBRTE) & WTI (RWTC) dari EIA API v2."""
    clean_key = api_key.strip()
    if clean_key.lower().startswith(("http://", "https://")) or "verify.php" in clean_key.lower():
        raise ValueError(
            "Yang dimasukkan di `EIA_API_KEY` adalah **link aktivasi/URL**, bukan kode API Key. "
            "Buka link aktivasi tersebut di browser terlebih dahulu, lalu salin hanya **kode API Key** "
            "(deretan huruf & angka ±40 karakter, tanpa `https://`) ke `.streamlit/secrets.toml`."
        )

    params = [
        ("api_key", clean_key),
        ("frequency", frequency),
        ("data[0]", "value"),
        ("facets[series][]", "RBRTE"),
        ("facets[series][]", "RWTC"),
        ("sort[0][column]", "period"),
        ("sort[0][direction]", "desc"),
        ("length", str(length)),
    ]
    headers = {
        "Accept": "application/json",
        "User-Agent": "OilPriceID-Streamlit/1.0 (https://oilpriceid.streamlit.app)",
    }
    resp = None
    last_exc: Exception | None = None
    for attempt in range(2):
        try:
            resp = requests.get(EIA_API_URL, params=params, headers=headers, timeout=30)
            if resp.status_code == 403:
                raise ValueError(
                    "Akses ditolak (HTTP 403 Forbidden). Pastikan API Key EIA sudah benar "
                    "dan akun sudah diaktifkan melalui link verifikasi di email Anda."
                )
            resp.raise_for_status()
            last_exc = None
            break
        except requests.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else "?"
            raise RuntimeError(f"HTTP {status} saat menghubungi EIA API (API Key disembunyikan).") from None
        except requests.RequestException as exc:
            last_exc = exc
            if attempt == 0:
                time.sleep(1.5)
                continue

    if last_exc is not None or resp is None:
        err_kind = type(last_exc).__name__ if last_exc is not None else "NetworkError"
        raise RuntimeError(
            f"Tidak dapat terhubung ke server api.eia.gov (`{err_kind}`). "
            "Coba klik lagi beberapa saat, atau gunakan mode lokal/fallback."
        ) from None

    payload = resp.json()

    if "error" in payload:
        raise ValueError(str(payload["error"]))

    rows = payload.get("response", {}).get("data", [])
    if not rows:
        raise ValueError("Respons API EIA kosong (tidak ada baris data yang dikembalikan).")

    df = pd.DataFrame(rows)
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df_pivot = (
        df.pivot_table(index="period", columns="series", values="value", aggfunc="mean")
        .reset_index()
        .rename(columns={"period": "Tanggal", "RBRTE": "Brent", "RWTC": "WTI"})
    )
    for col in ["Brent", "WTI"]:
        if col not in df_pivot.columns:
            df_pivot[col] = np.nan

    df_pivot["Tanggal"] = pd.to_datetime(df_pivot["Tanggal"], errors="coerce")
    df_pivot = df_pivot.dropna(subset=["Tanggal"]).sort_values("Tanggal").reset_index(drop=True)
    return df_pivot[["Tanggal", "WTI", "Brent"]]


def summarize_eia_for_prediction(df_daily: pd.DataFrame, models: dict) -> dict:
    """Hitung ringkasan EIA terbaru + nowcast Dated Brent, ICP, dan Brent harian."""
    df = df_daily.copy().sort_values("Tanggal").reset_index(drop=True)
    valid_brent = df.dropna(subset=["Brent"])
    valid_wti = df.dropna(subset=["WTI"])
    if valid_brent.empty or valid_wti.empty:
        raise ValueError("Data Brent atau WTI tidak memiliki nilai numerik yang valid.")

    last_brent_row = valid_brent.iloc[-1]
    prev_brent_row = valid_brent.iloc[-2] if len(valid_brent) >= 2 else last_brent_row
    last_wti_row = valid_wti.iloc[-1]
    prev_wti_row = valid_wti.iloc[-2] if len(valid_wti) >= 2 else last_wti_row

    # Agregasi bulan terbaru yang tersedia pada data harian
    df["TahunBulan"] = df["Tanggal"].dt.to_period("M")
    latest_period = df["TahunBulan"].max()
    cur_month_df = df[df["TahunBulan"] == latest_period]
    month_label = f"{NAMA_BULAN_ID[int(latest_period.month)]} {int(latest_period.year)}"

    brent_avg = float(cur_month_df["Brent"].mean()) if cur_month_df["Brent"].notna().any() else float(last_brent_row["Brent"])
    wti_avg = float(cur_month_df["WTI"].mean()) if cur_month_df["WTI"].notna().any() else float(last_wti_row["WTI"])
    days_brent = int(cur_month_df["Brent"].notna().sum())
    days_wti = int(cur_month_df["WTI"].notna().sum())

    pred_db_c = float(models["model_c"]["model"].predict(np.array([[brent_avg]]))[0])
    pred_icp_b = float(models["model_b"]["model"].predict(np.array([[brent_avg, wti_avg]]))[0])
    pred_icp_ca = float(models["model_a"]["model"].predict(np.array([[pred_db_c]]))[0])

    # Prediksi harian Model D menggunakan Brent terbaru sebagai lag dan WTI terbaru
    pred_brent_next = float(
        models["model_d"]["model"].predict(np.array([[float(last_brent_row["Brent"]), float(last_wti_row["WTI"])]]))[0]
    )

    # Ringkasan bulanan historis dari data harian yang ditarik
    monthly_agg = (
        df.groupby("TahunBulan", as_index=False)
        .agg(
            EIA_Brent_Avg=("Brent", "mean"),
            EIA_WTI_Avg=("WTI", "mean"),
            Hari_Brent=("Brent", "count"),
            Hari_WTI=("WTI", "count"),
        )
        .sort_values("TahunBulan")
        .reset_index(drop=True)
    )
    monthly_agg["Periode"] = monthly_agg["TahunBulan"].apply(
        lambda p: f"{NAMA_BULAN_ID[int(p.month)]} {int(p.year)}"
    )
    monthly_agg["Prediksi_Dated_Brent"] = np.where(
        monthly_agg["EIA_Brent_Avg"].notna(),
        np.round(models["model_c"]["model"].predict(monthly_agg["EIA_Brent_Avg"].fillna(0).to_numpy().reshape(-1, 1)), 2),
        np.nan,
    )
    monthly_agg["Prediksi_ICP"] = np.where(
        monthly_agg["EIA_Brent_Avg"].notna() & monthly_agg["EIA_WTI_Avg"].notna(),
        np.round(
            models["model_b"]["model"].predict(
                np.column_stack([monthly_agg["EIA_Brent_Avg"].fillna(0), monthly_agg["EIA_WTI_Avg"].fillna(0)])
            ),
            2,
        ),
        np.nan,
    )
    monthly_agg["EIA_Brent_Avg"] = monthly_agg["EIA_Brent_Avg"].round(2)
    monthly_agg["EIA_WTI_Avg"] = monthly_agg["EIA_WTI_Avg"].round(2)
    monthly_out = monthly_agg[
        ["Periode", "EIA_Brent_Avg", "EIA_WTI_Avg", "Prediksi_Dated_Brent", "Prediksi_ICP", "Hari_Brent", "Hari_WTI"]
    ].copy()

    return {
        "latest_brent_date": last_brent_row["Tanggal"].strftime("%Y-%m-%d"),
        "latest_brent": float(last_brent_row["Brent"]),
        "delta_brent": float(last_brent_row["Brent"] - prev_brent_row["Brent"]),
        "latest_wti_date": last_wti_row["Tanggal"].strftime("%Y-%m-%d"),
        "latest_wti": float(last_wti_row["WTI"]),
        "delta_wti": float(last_wti_row["WTI"] - prev_wti_row["WTI"]),
        "month_label": month_label,
        "month_brent_avg": brent_avg,
        "month_wti_avg": wti_avg,
        "days_brent": days_brent,
        "days_wti": days_wti,
        "pred_dated_brent_c": pred_db_c,
        "pred_icp_b": pred_icp_b,
        "pred_icp_ca": pred_icp_ca,
        "pred_brent_next_d": pred_brent_next,
        "monthly_table": monthly_out,
    }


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

    # Filter variabel untuk grafik tren bulanan
    var_map = {
        "Dated Brent": ("Dated_Brent", ELECTRIC, "solid", "circle"),
        "ICP": ("ICP", AMBER, "solid", "square"),
        "EIA Brent Avg": ("EIA_Brent_Avg", SLATE_MUTED, "dash", "triangle-up"),
        "EIA WTI Avg": ("EIA_WTI_Avg", EMERALD, "dot", "diamond"),
    }
    selected_vars = st.multiselect(
        "Filter variabel grafik tren bulanan:",
        list(var_map.keys()),
        default=list(var_map.keys()),
    )

    fig_line = go.Figure()
    months = monthly_df["Bulan"].tolist()

    for label_v in selected_vars:
        col_name, col_hex, dash_style, sym = var_map[label_v]
        extra_fill = dict(fill="tozeroy", fillcolor="rgba(245, 158, 11, 0.08)") if label_v == "ICP" else {}
        fig_line.add_trace(
            go.Scatter(
                x=months,
                y=monthly_df[col_name],
                name=label_v,
                mode="lines+markers",
                line=dict(color=col_hex, width=2.8 if label_v in ("Dated Brent", "ICP") else 2.0, dash=dash_style),
                marker=dict(size=7 if label_v in ("Dated Brent", "ICP") else 6, symbol=sym, color=col_hex),
                hovertemplate=f"<b>{label_v}</b>: $%{{y:.2f}}/barel<extra></extra>",
                **extra_fill,
            )
        )
    fig_line.add_trace(
        go.Scatter(
            x=["Desember", "Desember"],
            y=[dec_pred["Dated_Brent_pred_model_c"], dec_pred["ICP_pred_model_b"]],
            name="Nowcast Des 2026",
            mode="markers",
            marker=dict(size=14, symbol="star", color=[ELECTRIC, AMBER_LIGHT], line=dict(color="#ffffff", width=1)),
            text=["Pred. Dated Brent (Model C)", "Pred. ICP (Model B)"],
            hovertemplate="<b>%{text}</b>: $%{y:.2f}/barel<extra></extra>",
        )
    )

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

    # Statistik Ringkasan Deskriptif & Metadata Dataset
    st.subheader("Statistik Ringkasan Deskriptif (USD / Barel)")
    stat_cols = ["Dated_Brent", "ICP", "Selisih", "EIA_Brent_Avg", "EIA_WTI_Avg"]
    stat_rows = []
    for col in stat_cols:
        s = monthly_df[col].dropna()
        stat_rows.append(
            {
                "Variabel": col,
                "Jumlah Data": int(s.count()),
                "Missing": int(monthly_df[col].isna().sum()),
                "Mean (Rata-rata)": float(s.mean()),
                "Median": float(s.median()),
                "Min": float(s.min()),
                "Max": float(s.max()),
                "Std Dev": float(s.std(ddof=1)) if len(s) > 1 else 0.0,
            }
        )
    st.dataframe(
        pd.DataFrame(stat_rows).style.format(
            {
                "Mean (Rata-rata)": "${:.2f}",
                "Median": "${:.2f}",
                "Min": "${:.2f}",
                "Max": "${:.2f}",
                "Std Dev": "${:.2f}",
            }
        ),
        hide_index=True,
        width="stretch",
    )

    with st.expander("Metadata Dataset Resmi 2026"):
        meta = artifact.get("metadata", {})
        missing_daily_wti = int(daily_df["WTI"].isna().sum())
        missing_daily_brent = int(daily_df["Brent"].isna().sum())
        st.markdown(
            f"""
            - **Unit Observasi Bulanan:** 1 baris = 1 bulan kalender (`{len(monthly_df)}` baris, Januari–Desember 2026).
            - **Unit Observasi Harian:** 1 baris = 1 hari perdagangan (`{len(daily_df)}` baris mentah, `{len(artifact['daily_lag_data'])}` baris valid siap latih dengan lag `Brent_t-1`).
            - **Missing Values Bulanan:** `Dated_Brent` & `ICP` pada **Desember 2026** belum rilis resmi Kepmen ESDM (digunakan sebagai kasus *nowcasting*).
            - **Missing Values Harian EIA:** `WTI` = `{missing_daily_wti}` hari, `Brent` = `{missing_daily_brent}` hari (hari libur bursa AS/Eropa).
            - **Sumber File:** `{meta.get('source_file', 'Ringkasan_Bulanan_Minyak_2026.xlsx')}` | **Model Dilatih:** `{meta.get('created_at', '-')}`.
            """
        )

    st.subheader("Tabel Data Bulanan 2026 (`data_minyak.csv`)")
    st.dataframe(monthly_df, hide_index=True, width="stretch")
    if CSV_FILE.exists():
        st.download_button("⬇️ Unduh data_minyak.csv", data=CSV_FILE.read_bytes(), file_name="data_minyak.csv", mime="text/csv")


def render_evaluasi(artifact: dict) -> None:
    models = artifact["models"]
    st.subheader("Evaluasi & Perbandingan 4 Model Linear Regression vs Naive Baseline")
    st.caption(
        "Validasi menggunakan **split kronologis 80% Train / 20% Test** tanpa pengacakan, "
        "dibandingkan langsung melawan **Naive Last-Value Baseline** (`ŷₜ = yₜ₋₁`) pada data uji yang sama."
    )

    rows = []
    for key in ["model_a", "model_b", "model_c", "model_d"]:
        m = models[key]
        mt = m["metrics_test"]
        _, nb = compute_naive_baseline(m["y_train_actual"], m["y_test_actual"])
        delta_rmse = mt["RMSE"] - nb["RMSE"]
        status = "✅ Unggul" if delta_rmse < 0 else "⚠️ Kalah dari Naive"
        rows.append(
            {
                "Model": m["name"],
                "Granularitas": m["granularity"],
                "Split": f"{m['n_train']} / {m['n_test']}",
                "Periode Uji": m["test_period"],
                "MAE (LR)": mt["MAE"],
                "RMSE (LR)": mt["RMSE"],
                "R² (LR)": mt["R2"],
                "MAPE (LR)": mt["MAPE"],
                "RMSE (Naive)": nb["RMSE"],
                "MAPE (Naive)": nb["MAPE"],
                "Δ RMSE": delta_rmse,
                "Status vs Naive": status,
            }
        )
    st.dataframe(
        pd.DataFrame(rows).style.format(
            {
                "MAE (LR)": "${:.4f}",
                "RMSE (LR)": "${:.4f}",
                "R² (LR)": "{:.4f}",
                "MAPE (LR)": "{:.2f}%",
                "RMSE (Naive)": "${:.4f}",
                "MAPE (Naive)": "{:.2f}%",
                "Δ RMSE": "{:+.4f}",
            }
        ),
        hide_index=True,
        width="stretch",
    )
    st.caption("`Δ RMSE` negatif berarti error **Linear Regression lebih kecil** daripada Naive Last-Value Baseline.")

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
    y_naive, nb_metrics = compute_naive_baseline(m["y_train_actual"], m["y_test_actual"])

    st.markdown(f"<div class='eq-box'>ŷ &nbsp;|&nbsp; {format_equation(m['target'], m['intercept'], m['coefficients'])}</div>", unsafe_allow_html=True)

    mc1, mc2, mc3, mc4 = st.columns(4)
    mc1.metric("MAE (Test)", f"${m['metrics_test']['MAE']:.4f}", f"{m['metrics_test']['MAE'] - nb_metrics['MAE']:+.4f} vs Naive", delta_color="inverse")
    mc2.metric("RMSE (Test)", f"${m['metrics_test']['RMSE']:.4f}", f"{m['metrics_test']['RMSE'] - nb_metrics['RMSE']:+.4f} vs Naive", delta_color="inverse")
    mc3.metric("R² (Test)", f"{m['metrics_test']['R2']:.4f}", f"Naive: {nb_metrics['R2']:.4f}", delta_color="off")
    mc4.metric("MAPE (Test)", f"{m['metrics_test']['MAPE']:.2f}%", f"{m['metrics_test']['MAPE'] - nb_metrics['MAPE']:+.2f}% vs Naive", delta_color="inverse")

    # Dua grafik berdampingan: Kronologis & Scatter y = x
    g_left, g_right = st.columns([1.3, 1.0])
    with g_left:
        all_labels = m["train_labels"] + m["test_labels"]
        fig_ts = go.Figure()
        fig_ts.add_trace(go.Scatter(x=all_labels, y=m["y_train_actual"] + m["y_test_actual"], name="Aktual", mode="lines+markers" if m["granularity"] == "Bulanan" else "lines", line=dict(color=ELECTRIC, width=2.4)))
        fig_ts.add_trace(go.Scatter(x=all_labels, y=m["y_train_pred"] + m["y_test_pred"], name="Linear Regression", mode="lines+markers" if m["granularity"] == "Bulanan" else "lines", line=dict(color=AMBER, width=2.2, dash="dash")))
        fig_ts.add_trace(go.Scatter(x=m["test_labels"], y=y_naive.tolist(), name="Naive Baseline", mode="lines+markers" if m["granularity"] == "Bulanan" else "lines", line=dict(color=SLATE_MUTED, width=1.6, dash="dot")))
        fig_ts.add_vrect(x0=all_labels[m["split_idx"]], x1=all_labels[-1], fillcolor="rgba(245, 158, 11, 0.1)", line_width=0, annotation_text="Area Data Uji (20%)", annotation_font=dict(color=AMBER_LIGHT))
        style_plotly_layout(fig_ts, title="Aktual vs Prediksi & Naive Baseline", yaxis_title="Harga (USD / Barel)", height=410)
        st.plotly_chart(fig_ts, width="stretch")

    with g_right:
        y_act_all = np.array(m["y_train_actual"] + m["y_test_actual"], dtype=float)
        y_prd_all = np.array(m["y_train_pred"] + m["y_test_pred"], dtype=float)
        lo = float(min(y_act_all.min(), y_prd_all.min())) - 3.0
        hi = float(max(y_act_all.max(), y_prd_all.max())) + 3.0
        slope, intercept_fit = np.polyfit(y_act_all, y_prd_all, 1)
        x_line = np.array([lo, hi])
        y_fit_line = slope * x_line + intercept_fit

        fig_sc = go.Figure()
        fig_sc.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], name="Garis Ideal (y = x)", mode="lines", line=dict(color=ELECTRIC, width=1.6, dash="dash"), hoverinfo="skip"))
        fig_sc.add_trace(go.Scatter(x=x_line, y=y_fit_line, name=f"Regresi (slope={slope:.2f})", mode="lines", line=dict(color=EMERALD, width=1.8), hoverinfo="skip"))
        fig_sc.add_trace(go.Scatter(x=m["y_train_actual"], y=m["y_train_pred"], name="Train (80%)", mode="markers", text=m["train_labels"], marker=dict(size=8 if m["granularity"] == "Bulanan" else 6, color=SLATE_MUTED, opacity=0.75), hovertemplate="<b>Train • %{text}</b><br>Aktual: $%{x:.2f}<br>Prediksi: $%{y:.2f}<extra></extra>"))
        fig_sc.add_trace(go.Scatter(x=m["y_test_actual"], y=m["y_test_pred"], name="Test (20%)", mode="markers", text=m["test_labels"], marker=dict(size=11 if m["granularity"] == "Bulanan" else 7, color=AMBER, line=dict(color="#ffffff", width=0.9)), hovertemplate="<b>Test • %{text}</b><br>Aktual: $%{x:.2f}<br>Prediksi: $%{y:.2f}<extra></extra>"))
        style_plotly_layout(fig_sc, title="Scatter Aktual vs Prediksi (y = x)", xaxis_title="Aktual (USD/Barel)", yaxis_title="Prediksi (USD/Barel)", height=410, hovermode="closest")
        fig_sc.update_xaxes(range=[lo, hi])
        fig_sc.update_yaxes(range=[lo, hi])
        st.plotly_chart(fig_sc, width="stretch")

    # Analisis Error Terbesar & Dampak Anggaran
    st.markdown("### Analisis Kesalahan Prediksi (Error) Terbesar pada Data Uji")
    vol_barel = st.number_input(
        "Asumsi volume paparan anggaran (ribu barel) untuk simulasi dampak selisih:",
        min_value=1,
        max_value=100000,
        value=1000,
        step=100,
        key="eval_vol_barel",
    )
    y_te_act = np.array(m["y_test_actual"], dtype=float)
    y_te_prd = np.array(m["y_test_pred"], dtype=float)
    err = y_te_act - y_te_prd
    abs_err = np.abs(err)
    ape = (abs_err / y_te_act) * 100.0
    err_df = pd.DataFrame(
        {
            "Periode": m["test_labels"],
            "Aktual (USD)": y_te_act,
            "Prediksi LR (USD)": y_te_prd,
            "Prediksi Naive (USD)": y_naive,
            "Error (USD/barel)": err,
            "|Error| (USD)": abs_err,
            "APE (%)": ape,
            f"Dampak ({vol_barel:,} rb barel)": abs_err * vol_barel * 1000.0,
        }
    ).sort_values("|Error| (USD)", ascending=False)

    top_n = 10 if m["granularity"] == "Harian" else len(err_df)
    st.dataframe(
        err_df.head(top_n).style.format(
            {
                "Aktual (USD)": "${:.2f}",
                "Prediksi LR (USD)": "${:.2f}",
                "Prediksi Naive (USD)": "${:.2f}",
                "Error (USD/barel)": "{:+.2f}",
                "|Error| (USD)": "${:.2f}",
                "APE (%)": "{:.2f}%",
                f"Dampak ({vol_barel:,} rb barel)": "${:,.0f}",
            }
        ),
        hide_index=True,
        width="stretch",
    )
    worst = err_df.iloc[0]
    st.info(
        f"**Error terbesar** terjadi pada **{worst['Periode']}** sebesar **${worst['|Error| (USD)']:.2f}/barel** "
        f"(APE **{worst['APE (%)']:.2f}%**). Pada asumsi volume **{vol_barel:,} ribu barel**, deviasi ini setara "
        f"**${worst[f'Dampak ({vol_barel:,} rb barel)']:,.0f}** — menunjukkan pentingnya menggunakan *rentang estimasi* "
        "(± RMSE) dalam penyusunan anggaran."
    )

    # Pembanding Multi-Model (Ridge & Random Forest) pada split kronologis yang sama
    if "X_train" in m and "X_test" in m:
        st.divider()
        st.markdown("### Benchmark Tambahan: Linear Regression vs Ridge vs Random Forest vs Naive")
        st.caption("Seluruh model dilatih dan dievaluasi pada **split kronologis 80:20 yang sama** tanpa pengacakan.")
        X_tr = np.asarray(m["X_train"], dtype=float)
        y_tr = np.asarray(m["y_train_actual"], dtype=float)
        X_te = np.asarray(m["X_test"], dtype=float)
        y_te = np.asarray(m["y_test_actual"], dtype=float)

        ridge_mod = Ridge(alpha=1.0)
        ridge_mod.fit(X_tr, y_tr)
        y_ridge = ridge_mod.predict(X_te)
        met_ridge = compute_regression_metrics(y_te, y_ridge)

        rf_mod = RandomForestRegressor(n_estimators=200, random_state=42)
        rf_mod.fit(X_tr, y_tr)
        y_rf = rf_mod.predict(X_te)
        met_rf = compute_regression_metrics(y_te, y_rf)

        bench_rows = [
            {"Algoritma": "Linear Regression (Model Utama)", **m["metrics_test"]},
            {"Algoritma": "Ridge Regression (alpha=1.0)", **met_ridge},
            {"Algoritma": "Random Forest (200 trees)", **met_rf},
            {"Algoritma": "Naive Last-Value Baseline", **nb_metrics},
        ]
        bench_df = pd.DataFrame(bench_rows)
        st.dataframe(
            bench_df.style.format(
                {
                    "MAE": "${:.4f}",
                    "RMSE": "${:.4f}",
                    "R2": "{:.4f}",
                    "MAPE": "{:.2f}%",
                }
            ),
            hide_index=True,
            width="stretch",
        )
        best_algo = bench_df.loc[bench_df["RMSE"].idxmin(), "Algoritma"]
        best_rmse = float(bench_df["RMSE"].min())
        st.caption(f"RMSE terendah pada split uji model ini: **{best_algo}** (`${best_rmse:.4f}/barel`).")

        fig_bm = go.Figure()
        fig_bm.add_trace(go.Scatter(x=m["test_labels"], y=y_te, name="Aktual", mode="lines+markers" if m["granularity"] == "Bulanan" else "lines", line=dict(color=ELECTRIC, width=2.4)))
        fig_bm.add_trace(go.Scatter(x=m["test_labels"], y=y_te_prd, name="Linear Regression", mode="lines+markers" if m["granularity"] == "Bulanan" else "lines", line=dict(color=AMBER, width=2.1, dash="dash")))
        fig_bm.add_trace(go.Scatter(x=m["test_labels"], y=y_ridge, name="Ridge", mode="lines+markers" if m["granularity"] == "Bulanan" else "lines", line=dict(color=EMERALD, width=1.9, dash="dot")))
        fig_bm.add_trace(go.Scatter(x=m["test_labels"], y=y_rf, name="Random Forest", mode="lines+markers" if m["granularity"] == "Bulanan" else "lines", line=dict(color="#a78bfa", width=1.9, dash="dashdot")))
        style_plotly_layout(fig_bm, title="Perbandingan Prediksi Data Uji Antar Algoritma", yaxis_title="Harga (USD / Barel)", height=380)
        st.plotly_chart(fig_bm, width="stretch")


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
    st.info(
        "**Catatan Metodologis:** Model dilatih dengan dataset resmi 2026 (Kepmen ESDM & EIA). "
        "Prediksi **Desember 2026** bersifat *nowcasting*, sedangkan **2027–2028** merupakan "
        "*scenario-based forecasting* berbasis asumsi input harga acuan."
    )
    p_col1, p_col2, _ = st.columns([1.1, 0.9, 2.0])
    bulan_target = p_col1.selectbox("Bulan Target", BULAN_LIST, index=0)
    tahun_target = p_col2.selectbox("Tahun Target", TAHUN_LIST, index=1)
    periode_target = f"{bulan_target} {tahun_target}"

    c_ctrl, c_out = st.columns([1.3, 1.0])
    with c_ctrl:
        api_key, _ = get_eia_api_key()
        btn_live_col, btn_note_col = st.columns([1.2, 1.8])
        with btn_live_col:
            fill_live_clicked = st.button("⚡ Isi dari Data Live EIA", width="stretch", key="btn_fill_live_eia")
        with btn_note_col:
            st.caption(
                "Tarik rata-rata bulan terbaru langsung dari **EIA API v2**."
                if api_key
                else "Isi `EIA_API_KEY` di sidebar atau `.streamlit/secrets.toml` untuk mode live."
            )

        if fill_live_clicked:
            if not api_key:
                st.warning(
                    "API Key EIA belum diatur. Tempel API Key di sidebar (**Integrasi API EIA**) "
                    "atau tambahkan `EIA_API_KEY` ke `.streamlit/secrets.toml`."
                )
            else:
                try:
                    df_live = fetch_eia_spot_prices(api_key, frequency="daily", length=80)
                    live_sum = summarize_eia_for_prediction(df_live, models)
                    eb_val = round(float(np.clip(live_sum["month_brent_avg"], 40.0, 160.0)), 2)
                    ew_val = round(float(np.clip(live_sum["month_wti_avg"], 35.0, 150.0)), 2)
                    db_val = round(float(np.clip(live_sum["pred_dated_brent_c"], 40.0, 160.0)), 2)
                    st.session_state["sim_eb_slider"] = eb_val
                    st.session_state["sim_eb_num"] = eb_val
                    st.session_state["sim_ew_slider"] = ew_val
                    st.session_state["sim_ew_num"] = ew_val
                    st.session_state["sim_db_slider"] = db_val
                    st.session_state["sim_db_num"] = db_val
                    st.success(
                        f"Slider diperbarui dari rata-rata **EIA {live_sum['month_label']}**: "
                        f"Brent **${eb_val:.2f}** & WTI **${ew_val:.2f}**."
                    )
                except Exception as exc:
                    st.error(f"Gagal mengambil data live EIA: {exc}")

        eia_brent = synced_slider_and_input("EIA Brent Avg (USD/Barel)", "sim_eb", 40.0, 160.0, round(dec_pred["EIA_Brent_Avg"], 2))
        eia_wti = synced_slider_and_input("EIA WTI Avg (USD/Barel)", "sim_ew", 35.0, 150.0, round(dec_pred["EIA_WTI_Avg"], 2))
        db_input = synced_slider_and_input("Dated Brent Aktual (untuk Model A)", "sim_db", 40.0, 160.0, round(dec_pred["Dated_Brent_pred_model_c"], 2))

        pred_db = float(models["model_c"]["model"].predict(np.array([[eia_brent]]))[0])
        pred_icp_b = float(models["model_b"]["model"].predict(np.array([[eia_brent, eia_wti]]))[0])
        pred_icp_a = float(models["model_a"]["model"].predict(np.array([[db_input]]))[0])

        rmse_b = float(models["model_b"]["metrics_test"]["RMSE"])
        rmse_c = float(models["model_c"]["metrics_test"]["RMSE"])

        if st.button("Hitung Prediksi & Simpan ke Riwayat", type="primary", key="btn_save_simulasi"):
            st.session_state["riwayat_simulasi"].append(
                {
                    "Periode Target": periode_target,
                    "Metode": "Model C & B (EIA) + Model A",
                    "Input EIA Brent": round(eia_brent, 2),
                    "Input EIA WTI": round(eia_wti, 2),
                    "Input Dated Brent": round(db_input, 2),
                    "Prediksi Dated Brent": round(pred_db, 2),
                    "Prediksi ICP": round(pred_icp_b, 2),
                    "Waktu Simulasi": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                }
            )
            st.success(f"Prediksi **{periode_target}** tersimpan ke tabel riwayat!")

    with c_out:
        diff_b = pred_icp_b - avg_icp_2026
        render_pred_card(
            f"Hasil Prediksi ICP untuk {periode_target}",
            f"${pred_icp_b:.2f}",
            f"{diff_b:+.2f} vs avg 2026",
            "up" if diff_b >= 0 else "down",
            f"Rentang (±RMSE): ${pred_icp_b - rmse_b:.2f} – ${pred_icp_b + rmse_b:.2f} • Avg 2026: ${avg_icp_2026:.2f}",
            accent="amber",
        )
        st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
        diff_db = pred_db - avg_dated_2026
        render_pred_card(
            f"Hasil Prediksi Dated Brent untuk {periode_target}",
            f"${pred_db:.2f}",
            f"{diff_db:+.2f} vs avg 2026",
            "up" if diff_db >= 0 else "down",
            f"Rentang (±RMSE): ${pred_db - rmse_c:.2f} – ${pred_db + rmse_c:.2f} • Model A ICP: ${pred_icp_a:.2f}",
            accent="blue",
        )

    # Kalkulator Dampak Anggaran dalam Rupiah (APBN / Perusahaan)
    st.divider()
    st.subheader("Kalkulator Dampak Anggaran (Rupiah / APBN)")
    st.caption(
        "Ubah estimasi harga **ICP (Model B)** menjadi nilai **Rupiah** dan hitung selisih biaya "
        "energi terhadap asumsi anggaran/APBN lengkap dengan rentang risiko `± RMSE`."
    )
    ak1, ak2, ak3 = st.columns(3)
    with ak1:
        kurs_idr = st.number_input(
            "Kurs USD / IDR (Rupiah)",
            min_value=10000,
            max_value=25000,
            value=16000,
            step=100,
            key="sim_kurs_idr",
        )
    with ak2:
        vol_ribu_barel = st.number_input(
            "Volume Paparan (Ribu Barel)",
            min_value=1,
            max_value=1000000,
            value=1000,
            step=100,
            key="sim_vol_barel",
            help="Contoh: 1.000 ribu barel = 1 juta barel.",
        )
    with ak3:
        asumsi_icp_apbn = st.number_input(
            "Asumsi ICP Anggaran / APBN (USD/Barel)",
            min_value=30.0,
            max_value=180.0,
            value=82.0,
            step=0.5,
            format="%.2f",
            key="sim_asumsi_apbn",
        )

    volume_barel = float(vol_ribu_barel) * 1000.0
    icp_idr_per_bbl = pred_icp_b * kurs_idr
    total_usd = pred_icp_b * volume_barel
    total_idr = total_usd * kurs_idr
    apbn_idr = asumsi_icp_apbn * volume_barel * kurs_idr
    selisih_idr = total_idr - apbn_idr
    risiko_rmse_idr = rmse_b * volume_barel * kurs_idr

    def _fmt_idr_short(val: float) -> str:
        abs_v = abs(val)
        sign = "-" if val < 0 else ""
        if abs_v >= 1e12:
            return f"{sign}Rp {abs_v / 1e12:,.2f} T"
        if abs_v >= 1e9:
            return f"{sign}Rp {abs_v / 1e9:,.2f} M"
        return f"{sign}Rp {abs_v / 1e6:,.2f} Jt"

    bm1, bm2, bm3 = st.columns(3)
    with bm1:
        render_pred_card(
            "Estimasi Harga ICP (Rp / Barel)",
            f"Rp {icp_idr_per_bbl:,.0f}",
            f"Kurs: Rp {kurs_idr:,.0f}/USD",
            "neutral",
            f"Basis prediksi Model B: ${pred_icp_b:.2f}/barel",
            accent="blue",
        )
    with bm2:
        render_pred_card(
            f"Total Estimasi Biaya ({vol_ribu_barel:,} rb bbl)",
            _fmt_idr_short(total_idr),
            f"± {_fmt_idr_short(risiko_rmse_idr)} (risiko RMSE)",
            "neutral",
            f"Setara ${total_usd / 1e6:,.2f} juta",
            accent="amber",
        )
    with bm3:
        status_apbn = "Di atas asumsi (tekanan biaya)" if selisih_idr > 0 else "Di bawah asumsi (ruang hemat)"
        render_pred_card(
            f"Selisih vs Asumsi (${asumsi_icp_apbn:.2f})",
            f"{'+' if selisih_idr > 0 else ''}{_fmt_idr_short(selisih_idr)}",
            status_apbn,
            "down" if selisih_idr > 0 else "up",
            f"Total asumsi APBN: {_fmt_idr_short(apbn_idr)}",
            accent="emerald" if selisih_idr <= 0 else "amber",
        )

    # Chart sensitivitas ICP terhadap total biaya Rupiah
    icp_grid = np.linspace(max(40.0, pred_icp_b - 25.0), min(160.0, pred_icp_b + 25.0), 11)
    cost_grid_miliar = (icp_grid * volume_barel * kurs_idr) / 1e9
    fig_sens = go.Figure()
    fig_sens.add_trace(
        go.Bar(
            x=[f"${v:.0f}" for v in icp_grid],
            y=cost_grid_miliar,
            name="Estimasi Biaya (Rp Miliar)",
            marker=dict(color=[AMBER if abs(v - pred_icp_b) <= rmse_b else ELECTRIC for v in icp_grid]),
            text=[f"Rp {c:,.0f} M" for c in cost_grid_miliar],
            textposition="outside",
            hovertemplate="<b>ICP %{x}</b><br>Total Biaya: <b>Rp %{y:,.2f} Miliar</b><extra></extra>",
        )
    )
    fig_sens.add_hline(
        y=apbn_idr / 1e9,
        line_dash="dash",
        line_color=EMERALD,
        line_width=1.8,
        annotation_text=f"Asumsi APBN: Rp {apbn_idr / 1e9:,.0f} M",
        annotation_font=dict(color=EMERALD, size=11),
    )
    style_plotly_layout(
        fig_sens,
        title=f"Sensitivitas Biaya Energi ({vol_ribu_barel:,} Ribu Barel) terhadap Harga ICP",
        xaxis_title="Skenario Harga ICP (USD / Barel)",
        yaxis_title="Estimasi Biaya (Rp Miliar)",
        height=370,
        hovermode="x",
    )
    fig_sens.update_yaxes(range=[0, max(cost_grid_miliar.max(), apbn_idr / 1e9) * 1.24])
    st.plotly_chart(fig_sens, width="stretch")

    if st.session_state["riwayat_simulasi"]:
        st.divider()
        st.subheader("Riwayat Simulasi Prediksi 2027+")
        hist_df = pd.DataFrame(st.session_state["riwayat_simulasi"])
        fmt_hist = {
            c: "${:.2f}"
            for c in ["Input EIA Brent", "Input EIA WTI", "Input Dated Brent", "Prediksi Dated Brent", "Prediksi ICP"]
            if c in hist_df.columns
        }
        st.dataframe(hist_df.style.format(fmt_hist, na_rep="—"), hide_index=True, width="stretch")

        hc1, hc2, hc3, _ = st.columns([1.2, 1.3, 1.0, 1.5])
        hc1.download_button(
            "⬇️ Download CSV",
            data=hist_df.to_csv(index=False).encode("utf-8"),
            file_name="hasil_prediksi_2027.csv",
            mime="text/csv",
            width="stretch",
        )
        hc2.download_button(
            "⬇️ Download Excel",
            data=df_to_excel_bytes(hist_df, sheet_name="Riwayat_Simulasi"),
            file_name="hasil_prediksi_2027.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            width="stretch",
        )
        if hc3.button("Reset Riwayat", width="stretch", key="btn_reset_riwayat"):
            st.session_state["riwayat_simulasi"] = []
            st.rerun()


def render_upload_prediksi(artifact: dict) -> None:
    models = artifact["models"]
    st.subheader("Upload File & Prediksi Massal (Batch Forecasting)")
    tpl_df = get_template_dataframe()
    t1, t2, _ = st.columns([1.2, 1.3, 2.5])
    t1.download_button("📥 Download Template CSV", data=tpl_df.to_csv(index=False).encode("utf-8"), file_name="template_prediksi_minyak.csv", mime="text/csv")
    t2.download_button("📥 Download Template Excel", data=df_to_excel_bytes(tpl_df, sheet_name="Template_Input"), file_name="template_prediksi_minyak.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

    uploaded = st.file_uploader("Unggah file skenario (.csv atau .xlsx)", type=["csv", "xlsx"])
    if uploaded is None:
        st.info("Kolom wajib: `EIA_Brent_Avg` & `EIA_WTI_Avg` (opsional: `Bulan`, `Tahun`, `Dated_Brent`).")
        return

    try:
        df_in = pd.read_csv(uploaded) if uploaded.name.lower().endswith(".csv") else pd.read_excel(uploaded, engine="openpyxl")
    except Exception as exc:
        st.error(f"Gagal membaca file `{uploaded.name}`: {exc}")
        return

    df_in.columns = [str(c).strip() for c in df_in.columns]
    st.markdown("### Pratinjau Data yang Diunggah")
    st.dataframe(df_in, hide_index=True, width="stretch")

    cols = set(df_in.columns)
    has_eia_pair = ("EIA_Brent_Avg" in cols) and ("EIA_WTI_Avg" in cols)
    has_dated = "Dated_Brent" in cols

    if not has_eia_pair and not has_dated:
        st.warning(
            "Kolom pada file belum sesuai untuk melakukan prediksi.\n\n"
            "**Petunjuk nama kolom:**\n"
            "- Wajib untuk prediksi `Prediksi_Dated_Brent` & `Prediksi_ICP`: `EIA_Brent_Avg` dan `EIA_WTI_Avg`\n"
            "- Opsional untuk `Prediksi_ICP_dari_Dated_Brent`: `Dated_Brent`\n"
            "- Opsional label waktu: `Bulan` dan `Tahun`"
        )
        return

    result_df = df_in.copy()
    added_cols: list[str] = []

    if has_eia_pair:
        eb = pd.to_numeric(result_df["EIA_Brent_Avg"], errors="coerce")
        ew = pd.to_numeric(result_df["EIA_WTI_Avg"], errors="coerce")
        result_df["EIA_Brent_Avg"] = eb
        result_df["EIA_WTI_Avg"] = ew
        result_df["Prediksi_Dated_Brent"] = np.where(
            eb.notna(),
            np.round(models["model_c"]["model"].predict(eb.fillna(0).to_numpy().reshape(-1, 1)), 2),
            np.nan,
        )
        result_df["Prediksi_ICP"] = np.where(
            eb.notna() & ew.notna(),
            np.round(models["model_b"]["model"].predict(np.column_stack([eb.fillna(0), ew.fillna(0)])), 2),
            np.nan,
        )
        added_cols.extend(["Prediksi_Dated_Brent", "Prediksi_ICP"])

    if has_dated:
        db = pd.to_numeric(result_df["Dated_Brent"], errors="coerce")
        result_df["Dated_Brent"] = db
        result_df["Prediksi_ICP_dari_Dated_Brent"] = np.where(
            db.notna(),
            np.round(models["model_a"]["model"].predict(db.fillna(0).to_numpy().reshape(-1, 1)), 2),
            np.nan,
        )
        added_cols.append("Prediksi_ICP_dari_Dated_Brent")

    st.success(f"Berhasil menghitung **{', '.join(added_cols)}** untuk **{len(result_df)} baris data**.")
    fmt_up = {
        c: "${:.2f}"
        for c in ["EIA_Brent_Avg", "EIA_WTI_Avg", "Dated_Brent", "Prediksi_Dated_Brent", "Prediksi_ICP", "Prediksi_ICP_dari_Dated_Brent"]
        if c in result_df.columns
    }
    st.dataframe(result_df.style.format(fmt_up, na_rep="—"), hide_index=True, width="stretch")

    dl1, dl2, _ = st.columns([1.2, 1.3, 2.5])
    dl1.download_button(
        "📊 Download Hasil CSV",
        data=result_df.to_csv(index=False).encode("utf-8"),
        file_name="hasil_prediksi_upload.csv",
        mime="text/csv",
        width="stretch",
    )
    dl2.download_button(
        "📊 Download Hasil Excel",
        data=df_to_excel_bytes(result_df, sheet_name="Hasil_Prediksi"),
        file_name="hasil_prediksi_upload.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        width="stretch",
    )

    if len(result_df) > 1:
        st.markdown("### Grafik Perbandingan Interaktif")
        if "Bulan" in result_df.columns and "Tahun" in result_df.columns:
            x_labels = [
                f"{str(b).strip()} {str(t).replace('.0', '').strip()}".strip() or f"Baris {i+1}"
                for i, (b, t) in enumerate(zip(result_df["Bulan"].fillna(""), result_df["Tahun"].fillna("")))
            ]
        elif "Bulan" in result_df.columns:
            x_labels = [str(v).strip() if pd.notna(v) else f"Baris {i+1}" for i, v in enumerate(result_df["Bulan"])]
        else:
            x_labels = [f"Baris {i+1}" for i in range(len(result_df))]

        fig_up = go.Figure()
        for col_name, label, color, dash, sym in [
            ("EIA_Brent_Avg", "EIA Brent Avg", SLATE_MUTED, "dash", "triangle-up"),
            ("EIA_WTI_Avg", "EIA WTI Avg", EMERALD, "dot", "diamond"),
            ("Prediksi_Dated_Brent", "Prediksi Dated Brent", ELECTRIC, "solid", "circle"),
            ("Prediksi_ICP", "Prediksi ICP (Model B)", AMBER, "solid", "square"),
            ("Prediksi_ICP_dari_Dated_Brent", "Prediksi ICP (Model A)", "#f43f5e", "dashdot", "star"),
        ]:
            if col_name in result_df.columns and result_df[col_name].notna().any():
                fig_up.add_trace(
                    go.Scatter(
                        x=x_labels,
                        y=result_df[col_name],
                        name=label,
                        mode="lines+markers",
                        line=dict(color=color, width=2.2, dash=dash),
                        marker=dict(size=8, symbol=sym, color=color),
                        connectgaps=False,
                        hovertemplate=f"<b>{label}</b>: $%{{y:.2f}}/barel<extra></extra>",
                    )
                )
        style_plotly_layout(fig_up, title="Perbandingan Input & Hasil Prediksi (Upload)", yaxis_title="Harga (USD / Barel)", height=410)
        fig_up.update_xaxes(categoryorder="array", categoryarray=x_labels, tickangle=-18)
        st.plotly_chart(fig_up, width="stretch")


def render_data_live_eia(artifact: dict) -> None:
    models = artifact["models"]
    fallback_daily = artifact["daily_raw_data"].copy()
    monthly_complete = artifact["monthly_data"].dropna(subset=["Dated_Brent", "ICP"])
    avg_dated_2026 = float(monthly_complete["Dated_Brent"].mean())
    avg_icp_2026 = float(monthly_complete["ICP"].mean())

    st.subheader("Integrasi Data Resmi Live — EIA Open Data API v2")
    st.caption(
        "Menarik harga spot harian resmi **Europe Brent (`RBRTE`)** dan **WTI (`RWTC`)** "
        "langsung dari server `api.eia.gov`, lalu menghitung *nowcasting* **Dated Brent** & **ICP** otomatis."
    )

    api_key, key_source = get_eia_api_key()
    is_live = False
    df_daily = fallback_daily
    fetch_error = ""

    top_l, top_r = st.columns([2.2, 1.0])
    with top_l:
        length_opt = st.selectbox(
            "Jumlah baris observasi API terbaru",
            [120, 240, 400, 600],
            index=2,
            format_func=lambda n: f"{n} entri terbaru (± {n // 2} hari perdagangan)",
        )
    with top_r:
        st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
        if st.button("🔄 Segarkan Data Live", width="stretch", key="btn_refresh_eia"):
            fetch_eia_spot_prices.clear()

    if api_key:
        try:
            df_daily = fetch_eia_spot_prices(api_key, frequency="daily", length=int(length_opt))
            is_live = True
            st.success(
                f"Terhubung ke **EIA Open Data API v2** (sumber key: `{key_source}`) • "
                f"**{len(df_daily)} hari perdagangan** dimuat (di-cache 1 jam)."
            )
        except Exception as exc:
            fetch_error = str(exc)
            st.warning(
                f"Gagal menarik data live dari EIA API (`{fetch_error}`). "
                "Menampilkan **mode fallback** menggunakan dataset lokal `Ringkasan_Bulanan_Minyak_2026.xlsx`."
            )
    else:
        st.info(
            f"**Mode Fallback Aktif (Dataset Lokal 2026):** API Key EIA belum diisi. "
            f"Daftar gratis di [eia.gov/opendata/register.php]({EIA_REGISTER_URL}), lalu masukkan ke "
            "`.streamlit/secrets.toml` (`EIA_API_KEY = \"...\"`), menu **Secrets** di Streamlit Cloud, "
            "atau tempel sementara di kolom **API Key EIA** pada sidebar."
        )

    summary = summarize_eia_for_prediction(df_daily, models)

    badge_mode = "LIVE API" if is_live else "DATA LOKAL"
    st.markdown(
        f"""
        <div class="nowcast-box">
            <div class="nowcast-title">{badge_mode} • Ringkasan Bulan Terbaru: {summary['month_label']}</div>
            <div class="nowcast-desc">
                Observasi Brent: <strong>{summary['days_brent']} hari</strong> (terakhir <code>{summary['latest_brent_date']}</code>)
                &nbsp;•&nbsp; Observasi WTI: <strong>{summary['days_wti']} hari</strong> (terakhir <code>{summary['latest_wti_date']}</code>)
                &nbsp;•&nbsp; Rata-rata Brent: <strong>${summary['month_brent_avg']:.2f}</strong>
                &nbsp;•&nbsp; Rata-rata WTI: <strong>${summary['month_wti_avg']:.2f}</strong>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        f"Brent Spot ({summary['latest_brent_date']})",
        f"${summary['latest_brent']:.2f}",
        f"{summary['delta_brent']:+.2f} vs hari sebelumnya",
    )
    k2.metric(
        f"WTI Spot ({summary['latest_wti_date']})",
        f"${summary['latest_wti']:.2f}",
        f"{summary['delta_wti']:+.2f} vs hari sebelumnya",
    )
    k3.metric(
        f"Avg Brent ({summary['month_label']})",
        f"${summary['month_brent_avg']:.2f}",
        f"{summary['days_brent']} hari data",
        delta_color="off",
    )
    k4.metric(
        f"Avg WTI ({summary['month_label']})",
        f"${summary['month_wti_avg']:.2f}",
        f"{summary['days_wti']} hari data",
        delta_color="off",
    )

    st.markdown("### Nowcasting Otomatis dari Data EIA")
    p1, p2, p3 = st.columns(3)
    with p1:
        diff_db = summary["pred_dated_brent_c"] - avg_dated_2026
        render_pred_card(
            f"Prediksi Dated Brent — {summary['month_label']}",
            f"${summary['pred_dated_brent_c']:.2f}",
            f"{diff_db:+.2f} vs avg 2026",
            "up" if diff_db >= 0 else "down",
            f"Model C • Dari avg Brent ${summary['month_brent_avg']:.2f}",
            accent="blue",
        )
    with p2:
        diff_icp = summary["pred_icp_b"] - avg_icp_2026
        render_pred_card(
            f"Prediksi ICP — {summary['month_label']}",
            f"${summary['pred_icp_b']:.2f}",
            f"{diff_icp:+.2f} vs avg 2026",
            "up" if diff_icp >= 0 else "down",
            f"Model B • Berantai C→A: ${summary['pred_icp_ca']:.2f}/barel",
            accent="amber",
        )
    with p3:
        diff_day = summary["pred_brent_next_d"] - summary["latest_brent"]
        render_pred_card(
            "Proyeksi Brent Hari Berikutnya (t)",
            f"${summary['pred_brent_next_d']:.2f}",
            f"{diff_day:+.2f} vs Brent terakhir",
            "up" if diff_day >= 0 else "down",
            f"Model D • Input Brent ${summary['latest_brent']:.2f}, WTI ${summary['latest_wti']:.2f}",
            accent="emerald",
        )

    st.markdown("")
    fig_live = go.Figure()
    fig_live.add_trace(
        go.Scatter(
            x=df_daily["Tanggal"],
            y=df_daily["Brent"],
            name="Europe Brent Spot (RBRTE)",
            mode="lines",
            line=dict(color=ELECTRIC, width=2.2),
            fill="tozeroy",
            fillcolor="rgba(56, 189, 248, 0.08)",
            hovertemplate="<b>Brent (RBRTE)</b>: $%{y:.2f}/barel<extra></extra>",
        )
    )
    fig_live.add_trace(
        go.Scatter(
            x=df_daily["Tanggal"],
            y=df_daily["WTI"],
            name="WTI Spot (RWTC)",
            mode="lines",
            line=dict(color=AMBER, width=2.0),
            hovertemplate="<b>WTI (RWTC)</b>: $%{y:.2f}/barel<extra></extra>",
        )
    )
    style_plotly_layout(
        fig_live,
        title=f"Tren Spot Harian EIA ({badge_mode}): Brent vs WTI",
        yaxis_title="Harga (USD / Barel)",
        height=420,
    )
    fig_live.update_xaxes(
        type="date",
        rangeselector=dict(
            buttons=[
                dict(count=1, label="1B", step="month", stepmode="backward"),
                dict(count=3, label="3B", step="month", stepmode="backward"),
                dict(count=6, label="6B", step="month", stepmode="backward"),
                dict(step="all", label="Semua"),
            ],
            font=dict(size=11),
        ),
        rangeslider=dict(visible=True, thickness=0.07),
    )
    st.plotly_chart(fig_live, width="stretch")

    st.subheader("Rekap Bulanan EIA & Prediksi Otomatis")
    monthly_out = summary["monthly_table"]
    st.dataframe(
        monthly_out.style.format(
            {
                "EIA_Brent_Avg": "${:.2f}",
                "EIA_WTI_Avg": "${:.2f}",
                "Prediksi_Dated_Brent": "${:.2f}",
                "Prediksi_ICP": "${:.2f}",
            },
            na_rep="—",
        ),
        hide_index=True,
        width="stretch",
    )

    dl1, dl2, _ = st.columns([1.2, 1.3, 2.5])
    dl1.download_button(
        "⬇️ Download Rekap CSV",
        data=monthly_out.to_csv(index=False).encode("utf-8"),
        file_name="data_live_eia_prediksi.csv",
        mime="text/csv",
        width="stretch",
    )
    dl2.download_button(
        "⬇️ Download Rekap Excel",
        data=df_to_excel_bytes(monthly_out, sheet_name="Live_EIA_Prediksi"),
        file_name="data_live_eia_prediksi.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        width="stretch",
    )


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
                "Data Live EIA",
                "Nilai Syariah & Rekomendasi",
            ],
        )
        st.divider()

        st.markdown("**Integrasi API EIA (Opsional)**")
        st.text_input(
            "API Key EIA",
            type="password",
            key="eia_api_key_input",
            placeholder="Tempel API Key EIA...",
            help=f"Gratis di {EIA_REGISTER_URL} atau simpan permanen di .streamlit/secrets.toml",
        )
        active_key, active_src = get_eia_api_key()
        if active_key:
            st.caption(f"🟢 Status: Aktif ({active_src})")
        else:
            st.caption("⚪ Status: Mode Lokal (Fallback)")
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
    elif menu == "Data Live EIA":
        render_data_live_eia(artifact)
    else:
        render_syariah_rekomendasi()


if __name__ == "__main__":
    main()