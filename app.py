"""
Enterprise Sales & Demand Forecasting Platform
Main Streamlit application.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import streamlit as st

from src.config import (
    APP_ICON, APP_TITLE, HORIZON_PRESETS, MIN_ROWS_TO_TRAIN, SAMPLE_DATA_PATH,
)
from src.data_cleaning import clean_dataset
from src.data_validation import validate_dataset
from src.dtype_utils import ColumnType, classify_column
from src.currency import format_inr_compact
from src.errors import AppError
from src.exports import (
    build_evaluation_pdf, df_to_csv_bytes, df_to_excel_bytes, model_to_pickle_bytes,
)
from src.feature_engineering import engineer_features
from src.forecasting import recursive_forecast
from src.insights import generate_insights
from src.logger import get_logger
from src.modeling import MODEL_REGISTRY, train_and_evaluate
from src import visualization as viz

logger = get_logger("app")

MAX_UPLOAD_SIZE_MB = 200
ALLOWED_UPLOAD_EXTENSIONS = {".csv", ".xlsx", ".xls"}


def run_safely(fn, *args, spinner_text: str = "Working...", **kwargs):
    """
    Run a pipeline function, translating known AppError subclasses into a
    friendly st.error() and unexpected exceptions into a logged, generic
    message — so the user never sees a raw Python traceback.
    Returns the function's result, or None if it failed.
    """
    try:
        with st.spinner(spinner_text):
            return fn(*args, **kwargs)
    except AppError as exc:
        st.error(f"⚠️ {exc.message}")
        return None
    except Exception as exc:  # noqa: BLE001 - final safety net for the UI
        logger.exception("Unexpected error in %s", getattr(fn, "__name__", fn))
        st.error(
            "⚠️ Something unexpected went wrong processing this step. "
            "The technical details have been logged. Please check your data and try again."
        )
        return None


def load_uploaded_file(uploaded_file) -> pd.DataFrame:
    """Read a CSV or Excel upload with encoding/format fallbacks and clear
    errors on corrupted or unsupported files."""
    suffix = Path(uploaded_file.name).suffix.lower()
    if suffix not in ALLOWED_UPLOAD_EXTENSIONS:
        raise AppError(
            f"Unsupported file type '{suffix}'. Please upload a CSV or Excel (.xlsx/.xls) file."
        )

    size_mb = uploaded_file.size / (1024 * 1024)
    if size_mb > MAX_UPLOAD_SIZE_MB:
        raise AppError(
            f"File is {size_mb:.1f} MB, which exceeds the {MAX_UPLOAD_SIZE_MB} MB upload limit."
        )

    if suffix in (".xlsx", ".xls"):
        try:
            return pd.read_excel(uploaded_file)
        except Exception as exc:
            raise AppError(
                "This Excel file could not be read. It may be corrupted, password-protected, "
                "or in an unsupported format."
            ) from exc

    # CSV: try common encodings/separators before giving up
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            uploaded_file.seek(0)
            return pd.read_csv(uploaded_file, encoding=encoding, sep=None, engine="python")
        except UnicodeDecodeError:
            continue
        except Exception as exc:
            raise AppError(
                "This CSV file could not be parsed. Please check that it is a valid, "
                "comma- or tab-separated CSV file."
            ) from exc
    raise AppError(
        "This CSV file's text encoding could not be detected. Please re-save it as UTF-8."
    )

st.set_page_config(
    page_title=APP_TITLE, page_icon=APP_ICON, layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------------------------------------------------
# Enterprise UI theme — futuristic neon (green/lime/emerald/amber/orange,
# no blue/violet/purple) on a matte-black/graphite background, with
# glassmorphic cards and glowing borders.
#
# VISUAL ONLY: every rule below targets appearance (color, spacing,
# shadow, radius, transition). No widget behavior, callback, session
# state, or data-handling logic is touched by this stylesheet.
# ----------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500&display=swap');

    :root {
        --bg-0: #0B0904;
        --bg-1: #14110A;
        --bg-2: #1E190F;
        --bg-card: rgba(28, 23, 14, 0.72);
        --bg-card-solid: #1A150C;

        --neon-green: #FFD700;
        --neon-lime: #F4C430;
        --neon-emerald: #D4AF37;
        --neon-amber: #D4A017;
        --neon-yellow: #FFEA70;
        --neon-orange: #C9971C;
        --neon-red: #E85D4B;

        --grad-main: linear-gradient(135deg, #FFD700 0%, #E8B923 45%, #B8860B 100%);
        --grad-main-hover: linear-gradient(135deg, #FFE347 0%, #D4AF37 45%, #9C7A0A 100%);
        --grad-soft: linear-gradient(135deg, rgba(255,215,0,0.10) 0%, rgba(212,175,55,0.10) 100%);
        --glow-green: 0 0 14px rgba(255, 215, 0, 0.45), 0 0 2px rgba(255, 215, 0, 0.8);
        --glow-amber: 0 0 14px rgba(212, 160, 23, 0.40);
        --glow-red: 0 0 14px rgba(232, 93, 75, 0.45);

        --text-primary: #F5EFD9;
        --text-secondary: #D8CBA0;
        --text-muted: #9C8F6E;
        --border-glow: rgba(255, 215, 0, 0.32);
        --border-soft: rgba(255, 255, 255, 0.07);
    }

    html, body, [data-testid="stAppViewContainer"], .stApp {
        background: radial-gradient(circle at 15% 0%, #171208 0%, var(--bg-0) 55%) !important;
        color: var(--text-primary);
        font-family: 'Inter', -apple-system, sans-serif;
    }
    .block-container {
        padding-top: 1.6rem;
        max-width: 1320px;
        animation: fadeIn 0.5s ease-in;
    }
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(6px); }
        to   { opacity: 1; transform: translateY(0); }
    }

    h1, h2, h3, h4, p, span, label, div { color: var(--text-primary); }
    h1, h2, h3 { font-weight: 750; letter-spacing: -0.01em; }

    /* Gradient neon page titles (st.title) everywhere; hero banner overrides below */
    h1, h1 * {
        background: var(--grad-main);
        -webkit-background-clip: text;
        background-clip: text;
        color: transparent !important;
        -webkit-text-fill-color: transparent;
        text-shadow: 0 0 26px rgba(0, 255, 132, 0.18);
    }
    h2 {
        border-left: 3px solid var(--neon-green);
        padding-left: 12px;
        color: var(--text-primary) !important;
        text-shadow: 0 0 10px rgba(0, 255, 132, 0.15);
    }
    h3 { color: var(--text-primary) !important; }
    p, span, caption, .stCaption, small { color: var(--text-secondary); }

    /* ---- Hero banner ---- */
    .hero-banner {
        background: linear-gradient(135deg, rgba(0,255,132,0.14) 0%, rgba(255,214,10,0.10) 100%);
        border: 1px solid var(--border-glow);
        border-radius: 20px;
        padding: 36px 40px;
        box-shadow: var(--glow-green), inset 0 0 40px rgba(0,255,132,0.04);
        margin-bottom: 1.6rem;
        backdrop-filter: blur(6px);
    }
    .hero-banner h1 {
        color: transparent !important;
        background: var(--grad-main) !important;
        -webkit-background-clip: text !important;
        background-clip: text !important;
        margin: 0 0 8px 0;
        font-size: 2.1rem;
        text-shadow: none;
    }
    .hero-banner p {
        color: var(--text-secondary) !important;
        margin: 0;
        font-size: 1.03rem;
    }

    /* ---- Sidebar ---- */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #101110 0%, #0C0D0C 100%);
        border-right: 1px solid var(--border-soft);
    }
    section[data-testid="stSidebar"] * { color: var(--text-primary); }
    section[data-testid="stSidebar"] .stCaption, section[data-testid="stSidebar"] small {
        color: var(--text-muted) !important;
    }
    div[data-testid="stSidebar"] div[role="radiogroup"] label {
        border-radius: 10px;
        padding: 7px 12px;
        margin-bottom: 3px;
        border: 1px solid transparent;
        transition: all 0.18s ease;
    }
    div[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
        background: rgba(0, 255, 132, 0.08);
        border-color: var(--border-glow);
        box-shadow: 0 0 10px rgba(0,255,132,0.12);
    }
    div[data-testid="stSidebar"] div[role="radiogroup"] label[data-checked="true"] {
        background: rgba(0, 255, 132, 0.12);
        border-color: var(--neon-green);
    }

    /* ---- Metric cards (glassmorphism + neon border) ---- */
    div[data-testid="stMetric"] {
        background: var(--bg-card);
        border: 1px solid var(--border-soft);
        border-left: 3px solid var(--neon-green);
        border-radius: 14px;
        padding: 16px 18px;
        backdrop-filter: blur(10px);
        box-shadow: 0 4px 18px rgba(0,0,0,0.35);
        transition: transform 0.18s ease, box-shadow 0.18s ease, border-color 0.18s ease;
    }
    div[data-testid="stMetric"]:hover {
        transform: translateY(-3px);
        border-color: var(--neon-green);
        box-shadow: var(--glow-green), 0 8px 22px rgba(0,0,0,0.45);
    }
    div[data-testid="stMetricLabel"] { font-weight: 600; color: var(--text-muted) !important; }
    div[data-testid="stMetricLabel"] p { color: var(--text-muted) !important; }
    div[data-testid="stMetricValue"] {
        color: var(--neon-green) !important;
        font-weight: 780;
        text-shadow: 0 0 12px rgba(0,255,132,0.35);
    }

    .status-ok { color: var(--neon-green); font-weight: 650; text-shadow: 0 0 8px rgba(0,255,132,0.35); }
    .status-warn { color: var(--neon-amber); font-weight: 650; text-shadow: 0 0 8px rgba(255,176,0,0.30); }
    .status-bad { color: var(--neon-red); font-weight: 650; text-shadow: 0 0 8px rgba(255,59,59,0.30); }

    /* ---- Buttons: neon glow + hover lift ---- */
    div.stButton > button[kind="primary"], div.stDownloadButton > button {
        background: var(--grad-main);
        border: none;
        border-radius: 10px;
        color: #0A0A0A !important;
        font-weight: 700;
        padding: 0.55rem 1.35rem;
        box-shadow: var(--glow-green);
        transition: transform 0.14s ease, box-shadow 0.14s ease;
    }
    /* The global text-color rule above targets <p>/<span>/<div> directly, which
       is more specific than inheriting color from the parent <button> — without
       this, button labels rendered low-contrast light text on a bright gradient. */
    div.stButton > button[kind="primary"] p,
    div.stButton > button[kind="primary"] span,
    div.stButton > button[kind="primary"] div,
    div.stDownloadButton > button p,
    div.stDownloadButton > button span,
    div.stDownloadButton > button div {
        color: #0A0A0A !important;
        font-weight: 700 !important;
    }
    div.stButton > button[kind="primary"]:hover, div.stDownloadButton > button:hover {
        background: var(--grad-main-hover);
        transform: translateY(-2px) scale(1.01);
        box-shadow: 0 0 22px rgba(0,255,132,0.65), 0 0 4px rgba(255,214,10,0.7);
        color: #0A0A0A !important;
    }
    div.stButton > button[kind="primary"]:active, div.stDownloadButton > button:active {
        transform: translateY(0) scale(0.99);
    }
    div.stButton > button[kind="secondary"] {
        border: 1.5px solid var(--neon-green);
        color: var(--neon-green) !important;
        border-radius: 10px;
        font-weight: 650;
        background-color: rgba(0,255,132,0.08);
        transition: all 0.16s ease;
    }
    div.stButton > button[kind="secondary"] p,
    div.stButton > button[kind="secondary"] span,
    div.stButton > button[kind="secondary"] div {
        color: var(--neon-green) !important;
        font-weight: 650 !important;
    }
    div.stButton > button[kind="secondary"]:hover {
        background: rgba(0, 255, 132, 0.18);
        box-shadow: var(--glow-green);
        border-color: var(--neon-green);
    }
    div.stButton > button[kind="secondary"]:disabled,
    div.stButton > button[kind="primary"]:disabled {
        opacity: 0.45;
        box-shadow: none;
    }

    /* ---- Expanders (glass panel) ---- */
    div[data-testid="stExpander"] {
        border: 1px solid var(--border-soft);
        border-radius: 14px;
        background: var(--bg-card);
        backdrop-filter: blur(8px);
        overflow: hidden;
        transition: border-color 0.18s ease;
    }
    div[data-testid="stExpander"]:hover { border-color: var(--border-glow); }
    div[data-testid="stExpander"] summary {
        font-weight: 650;
        color: var(--neon-green) !important;
    }
    div[data-testid="stExpander"] summary:hover {
        background: var(--grad-soft);
    }

    /* ---- Tabs ---- */
    .stTabs [data-baseweb="tab-list"] { gap: 4px; border-bottom: 1px solid var(--border-soft); }
    .stTabs [data-baseweb="tab"] {
        border-radius: 10px 10px 0 0;
        padding: 9px 20px;
        font-weight: 600;
        color: var(--text-muted);
        transition: color 0.15s ease;
    }
    .stTabs [data-baseweb="tab"]:hover { color: var(--neon-green); }
    .stTabs [aria-selected="true"] {
        color: var(--neon-green) !important;
        background: var(--grad-soft);
        border-bottom: 2px solid var(--neon-green) !important;
        text-shadow: 0 0 10px rgba(0,255,132,0.3);
    }

    /* ---- Progress bar ---- */
    div.stProgress > div > div > div {
        background: var(--grad-main) !important;
        box-shadow: var(--glow-green);
    }

    /* ---- Selectbox / multiselect / inputs ---- */
    div[data-baseweb="tag"] {
        background: var(--grad-main) !important;
        border-radius: 6px !important;
        color: #0A0A0A !important;
        font-weight: 600;
    }
    div[data-baseweb="tag"] * { color: #0A0A0A !important; fill: #0A0A0A !important; }

    div[data-baseweb="select"] > div, div[data-testid="stTextInput"] input,
    div[data-testid="stNumberInput"] input, textarea {
        background-color: var(--bg-2) !important;
        border: 1px solid var(--border-soft) !important;
        color: var(--text-primary) !important;
        border-radius: 9px !important;
        transition: border-color 0.16s ease, box-shadow 0.16s ease;
    }
    /* The current selected value / placeholder text inside a closed selectbox */
    div[data-baseweb="select"] div, div[data-baseweb="select"] span {
        color: var(--text-primary) !important;
    }
    div[data-baseweb="select"]:focus-within > div, div[data-testid="stTextInput"] input:focus,
    div[data-testid="stNumberInput"] input:focus {
        border-color: var(--neon-green) !important;
        box-shadow: 0 0 0 1px var(--neon-green), var(--glow-green) !important;
    }

    /* The dropdown OPTIONS list opens in a portal outside .block-container —
       explicit dark background + light text here is required, since it
       otherwise falls back to the browser/BaseWeb default light popover. */
    div[data-baseweb="popover"] { z-index: 9999; }
    div[data-baseweb="popover"] [role="listbox"],
    div[data-baseweb="menu"] {
        background-color: var(--bg-2) !important;
        border: 1px solid var(--border-glow) !important;
        border-radius: 10px !important;
        box-shadow: var(--glow-green);
    }
    div[data-baseweb="popover"] [role="option"],
    div[data-baseweb="menu"] li {
        background-color: transparent !important;
        color: var(--text-primary) !important;
    }
    div[data-baseweb="popover"] [role="option"]:hover,
    div[data-baseweb="menu"] li:hover,
    div[data-baseweb="popover"] [aria-selected="true"] {
        background-color: rgba(0, 255, 132, 0.16) !important;
        color: var(--neon-green) !important;
    }

    div[data-testid="stFileUploaderDropzone"] {
        background-color: var(--bg-2) !important;
        border: 1.5px dashed var(--border-glow) !important;
        border-radius: 14px !important;
        transition: border-color 0.18s ease, box-shadow 0.18s ease;
    }
    div[data-testid="stFileUploaderDropzone"] * { color: var(--text-secondary) !important; }
    div[data-testid="stFileUploaderDropzone"]:hover {
        border-color: var(--neon-green) !important;
        box-shadow: var(--glow-green);
    }
    div[data-testid="stFileUploaderDropzone"] button {
        background-color: transparent !important;
        border: 1.5px solid var(--neon-green) !important;
        border-radius: 8px !important;
    }
    div[data-testid="stFileUploaderDropzone"] button p,
    div[data-testid="stFileUploaderDropzone"] button span {
        color: var(--neon-green) !important;
        font-weight: 650 !important;
    }
    div[role="slider"] { background: var(--neon-green) !important; box-shadow: var(--glow-green); }
    div[data-baseweb="slider"] div[data-testid="stTickBar"] { background: var(--bg-2); }
    /* Slider value labels (min/current/max) shown above the handle */
    div[data-testid="stSliderTickBarMin"], div[data-testid="stSliderTickBarMax"],
    div[data-baseweb="slider"] div[role="slider"] div {
        color: var(--text-primary) !important;
    }

    /* ---- Alerts: keep semantic meaning, restyle to dark-glass + neon edge ---- */
    div[data-testid="stAlert"] {
        border-radius: 12px;
        background: var(--bg-card) !important;
        backdrop-filter: blur(8px);
        border: 1px solid var(--border-soft);
    }
    div[data-testid="stAlert"] p { color: var(--text-primary) !important; }

    /* ---- Quality score badge ---- */
    .quality-badge {
        display: inline-block;
        padding: 4px 14px;
        border-radius: 999px;
        font-weight: 650;
        font-size: 0.85rem;
    }

    /* ---- Section divider glow ---- */
    hr { border-top: 1px solid var(--border-soft); box-shadow: 0 1px 8px rgba(0,255,132,0.10); }

    /* ---- Dataframe / tables ---- */
    div[data-testid="stDataFrame"] {
        border-radius: 12px;
        overflow: hidden;
        border: 1px solid var(--border-soft);
        box-shadow: 0 4px 16px rgba(0,0,0,0.3);
    }

    /* ---- Scrollbar accent ---- */
    ::-webkit-scrollbar { width: 10px; height: 10px; }
    ::-webkit-scrollbar-track { background: var(--bg-1); }
    ::-webkit-scrollbar-thumb {
        background: linear-gradient(180deg, var(--neon-green), var(--neon-amber));
        border-radius: 6px;
    }

    /* ---- Links: default browser blue would break the no-blue palette ---- */
    a, a:visited { color: var(--neon-green) !important; text-decoration-color: rgba(0,255,132,0.5); }
    a:hover { color: var(--neon-yellow) !important; }

    /* ---- Checkbox / toggle / radio labels outside the sidebar ---- */
    [data-testid="stCheckbox"] label p, [data-testid="stToggle"] label p,
    [data-testid="stRadio"] label p, [data-testid="stMultiSelect"] label p,
    [data-testid="stSelectbox"] label p, [data-testid="stSlider"] label p,
    [data-testid="stTextInput"] label p, [data-testid="stNumberInput"] label p,
    [data-testid="stFileUploader"] label p {
        color: var(--text-primary) !important;
        font-weight: 550;
    }

    /* ---- Code / inline code blocks ---- */
    code, pre {
        color: var(--neon-green) !important;
        background-color: var(--bg-2) !important;
        border: 1px solid var(--border-soft);
    }

    /* ---- Captions stay muted but still readable against the dark bg ---- */
    [data-testid="stCaptionContainer"] p { color: var(--text-muted) !important; }
    </style>
    """,
    unsafe_allow_html=True,
)


def render_hero(title: str, subtitle: str) -> None:
    """Gradient hero banner used at the top of the Home page."""
    st.markdown(
        f"""
        <div class="hero-banner">
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ----------------------------------------------------------------------
# Session state initialization
# ----------------------------------------------------------------------
for key, default in {
    "raw_df": None,
    "validation_report": None,
    "date_col": None,
    "target_col": None,
    "group_cols": [],
    "cleaning_result": None,
    "fe_result": None,
    "training_report": None,
    "forecast_result": None,
    "insights": None,
    "selected_models": list(MODEL_REGISTRY.keys())[:4],
}.items():
    if key not in st.session_state:
        st.session_state[key] = default


PAGES = [
    "Home",
    "Dataset Upload",
    "Data Explorer",
    "Data Cleaning",
    "Feature Engineering",
    "Model Training",
    "Model Comparison",
    "Forecast Dashboard",
    "Business Insights",
    "Downloads",
    "About",
]

with st.sidebar:
    st.markdown(
        f"""
        <div style="background: var(--grad-main); border-radius: 12px; padding: 14px 16px;
                    margin-bottom: 8px; box-shadow: 0 4px 14px rgba(234,88,12,0.25);">
            <span style="color:#FFFFFF; font-weight:750; font-size:1.05rem;">
                {APP_ICON} {APP_TITLE}
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption("Enterprise-grade demand forecasting, powered by classical ML.")
    page = st.radio("Navigate", PAGES, label_visibility="collapsed")
    st.divider()
    if st.session_state.raw_df is not None:
        st.success(f"Dataset loaded: {st.session_state.raw_df.shape[0]:,} rows")
    else:
        st.info("No dataset loaded yet.")
    if st.session_state.training_report is not None:
        st.success(f"Best model: {st.session_state.training_report.best_model_name}")


# ========================================================================
# HOME
# ========================================================================
if page == "Home":
    render_hero(
        "📈 Enterprise Sales & Demand Forecasting Platform",
        "Upload historical sales data, validate and clean it, engineer time-series "
        "features, train and compare multiple ML models, then forecast demand and "
        "generate executive-ready business insights.",
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Pipeline Stages", "9")
    c2.metric("Models Available", str(len(MODEL_REGISTRY)))
    c3.metric("Forecast Horizons", str(len(HORIZON_PRESETS)))
    c4.metric(
        "Dataset Status",
        "Loaded" if st.session_state.raw_df is not None else "Not Loaded",
    )

    st.subheader("How it works")
    with st.expander("1. Upload & Validate", expanded=True):
        st.write(
            "Upload a CSV of historical sales data. The platform automatically "
            "profiles it — missing values, duplicates, dtypes, invalid dates, and "
            "outliers — before anything is trained."
        )
    with st.expander("2. Clean & Engineer Features"):
        st.write(
            "One-click cleaning (duplicate removal, date parsing, missing-value "
            "imputation) followed by automatic generation of calendar, lag, "
            "rolling-statistics, and business-context features."
        )
    with st.expander("3. Train & Compare Models"):
        st.write(
            "Multiple regression models are trained on a chronological "
            "train/test split and ranked by RMSE, MAE, MAPE, R², and cross-"
            "validation score. The best model is selected automatically."
        )
    with st.expander("4. Forecast & Get Insights"):
        st.write(
            "Generate a recursive multi-step forecast for any horizon, sliced "
            "by store, region, product, or category, along with plain-language "
            "executive insights and recommendations."
        )

    st.divider()
    st.subheader("Get started")
    gc1, gc2 = st.columns(2)
    with gc1:
        if st.button("Use bundled sample dataset", use_container_width=True):
            loaded = run_safely(pd.read_csv, SAMPLE_DATA_PATH, spinner_text="Loading sample dataset...")
            if loaded is not None:
                st.session_state.raw_df = loaded
                st.session_state.validation_report = None
                st.success("Sample dataset loaded. Go to 'Dataset Upload' to validate it.")
    with gc2:
        st.write("Or go to **Dataset Upload** in the sidebar to upload your own CSV.")


# ========================================================================
# DATASET UPLOAD
# ========================================================================
elif page == "Dataset Upload":
    st.title("Dataset Upload & Validation")

    uploaded_file = st.file_uploader(
        "Upload historical sales data", type=["csv", "xlsx", "xls"],
        help=f"CSV or Excel, up to {MAX_UPLOAD_SIZE_MB} MB.",
    )
    if uploaded_file is not None:
        loaded = run_safely(load_uploaded_file, uploaded_file, spinner_text="Reading file...")
        if loaded is not None:
            if loaded.empty or loaded.shape[1] == 0:
                st.error("⚠️ The uploaded file has no usable data. Please check the file and try again.")
            else:
                st.session_state.raw_df = loaded
                st.session_state.validation_report = None
                st.success(f"Loaded {uploaded_file.name} — {loaded.shape[0]:,} rows, {loaded.shape[1]} columns.")

    if st.session_state.raw_df is None:
        st.info("Upload a CSV/Excel file above, or load the bundled sample dataset from Home.")
    else:
        df = st.session_state.raw_df
        st.dataframe(df.head(20), use_container_width=True)

        if st.session_state.validation_report is None:
            st.session_state.validation_report = run_safely(
                validate_dataset, df, spinner_text="Validating dataset..."
            )
        report = st.session_state.validation_report

        if report is None:
            st.stop()

        st.subheader("Validation Summary")
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Rows", f"{report.n_rows:,}")
        m2.metric("Columns", report.n_cols)
        m3.metric("Duplicate Rows", report.duplicate_rows)
        m4.metric("Invalid Dates", report.invalid_dates)
        score_color = (
            "status-ok" if report.data_quality_score >= 85
            else "status-warn" if report.data_quality_score >= 60
            else "status-bad"
        )
        m5.markdown(
            f'<div data-testid="stMetric" style="text-align:center;">'
            f'<div style="font-weight:600;color:#64748B;font-size:0.85rem;">Data Quality Score</div>'
            f'<div class="{score_color}" style="font-size:1.6rem;">{report.data_quality_score}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        status = "status-ok" if not report.warnings else "status-warn"
        st.markdown(
            f'<span class="{status}">{"✔ No issues detected" if not report.warnings else f"⚠ {len(report.warnings)} issue(s) detected"}</span>',
            unsafe_allow_html=True,
        )
        for w in report.warnings:
            st.warning(w)

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("**Missing values by column**")
            missing_nonzero = report.missing_by_column[report.missing_by_column > 0]
            if missing_nonzero.empty:
                st.caption("No missing values.")
            else:
                st.dataframe(missing_nonzero.rename("Missing"))
        with col_b:
            st.markdown("**Detected column types**")
            type_df = pd.DataFrame(
                {"Column": list(report.column_types.keys()),
                 "Detected Type": list(report.column_types.values())}
            )
            st.dataframe(type_df, use_container_width=True, height=220)

        with st.expander("Summary statistics"):
            st.dataframe(report.summary_stats, use_container_width=True)

        with st.expander("Outlier counts (IQR method)"):
            outlier_df = pd.DataFrame(
                {"Column": list(report.outliers_by_column.keys()),
                 "Outlier Count": list(report.outliers_by_column.values())}
            )
            st.dataframe(outlier_df, use_container_width=True)

        if report.infinite_by_column or report.constant_columns or report.high_cardinality_columns:
            with st.expander("Additional data quality checks"):
                if report.infinite_by_column:
                    st.write("**Infinite values:**", report.infinite_by_column)
                if report.constant_columns:
                    st.write("**Constant columns:**", ", ".join(report.constant_columns))
                if report.high_cardinality_columns:
                    st.write("**High-cardinality columns:**", ", ".join(report.high_cardinality_columns))

        st.subheader("Confirm column roles")
        cols = list(df.columns)
        date_default = cols.index(report.date_column) if report.date_column in cols else 0
        target_default = cols.index(report.detected_target) if report.detected_target in cols else 0

        date_col = st.selectbox("Date column", cols, index=date_default)
        target_col = st.selectbox(
            "Target column (what to forecast)",
            cols, index=target_default,
            help="Must be a numeric column, e.g. Sales, Revenue, or Units Sold.",
        )
        if date_col == target_col:
            st.error("⚠️ Date column and target column cannot be the same. Please choose different columns.")
        elif report.column_types.get(target_col) == "datetime":
            st.error(
                f"⚠️ '{target_col}' contains date values, not numbers, and cannot be used "
                "as the forecast target. Please select a numeric column instead."
            )
        group_cols = st.multiselect(
            "Grouping columns (optional — Store, Region, Product, Category)",
            [c for c in cols if c not in (date_col, target_col)],
            default=[c for c in report.detected_group_columns if c not in (date_col, target_col)],
        )

        st.session_state.date_col = date_col
        st.session_state.target_col = target_col
        st.session_state.group_cols = group_cols
        st.caption("These selections carry through to Cleaning, Feature Engineering, and Training.")


# ========================================================================
# DATA EXPLORER
# ========================================================================
elif page == "Data Explorer":
    st.title("Data Explorer")
    if st.session_state.raw_df is None:
        st.info("Upload a dataset first.")
    else:
        df = st.session_state.raw_df
        tab1, tab2, tab3 = st.tabs(["Preview", "Filter", "Distributions"])
        with tab1:
            st.dataframe(df, use_container_width=True, height=420)
        with tab2:
            col = st.selectbox("Column to filter", df.columns)
            col_type = classify_column(df[col])
            if col_type == ColumnType.NUMERIC:
                col_min, col_max = df[col].min(), df[col].max()
                if pd.isna(col_min) or pd.isna(col_max):
                    st.info(f"'{col}' has no non-missing numeric values to filter on.")
                    filtered = df
                else:
                    lo, hi = float(col_min), float(col_max)
                    if lo == hi:
                        st.caption(f"'{col}' has a single constant value: {lo}")
                        filtered = df
                    else:
                        rng = st.slider("Range", lo, hi, (lo, hi))
                        filtered = df[df[col].between(*rng)]
            elif col_type == ColumnType.DATETIME:
                parsed = pd.to_datetime(df[col], errors="coerce")
                valid = parsed.dropna()
                if valid.empty:
                    st.info(f"'{col}' has no parseable date values to filter on.")
                    filtered = df
                else:
                    lo_date, hi_date = valid.min().date(), valid.max().date()
                    rng = st.slider("Date range", lo_date, hi_date, (lo_date, hi_date))
                    filtered = df[parsed.between(pd.Timestamp(rng[0]), pd.Timestamp(rng[1]))]
            else:
                options = st.multiselect("Values", sorted(df[col].dropna().astype(str).unique().tolist()))
                filtered = df[df[col].astype(str).isin(options)] if options else df
            st.dataframe(filtered, use_container_width=True, height=380)
        with tab3:
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            if numeric_cols:
                col = st.selectbox("Numeric column", numeric_cols)
                fig = viz.plot_demand_distribution(df, col)
                st.pyplot(fig)
            else:
                st.info("No numeric columns to plot.")


# ========================================================================
# DATA CLEANING
# ========================================================================
elif page == "Data Cleaning":
    st.title("Data Cleaning")
    if st.session_state.raw_df is None or st.session_state.date_col is None:
        st.info("Upload a dataset and confirm column roles on 'Dataset Upload' first.")
    else:
        strategy = st.selectbox("Missing numeric value strategy", ["median", "mean", "zero"])
        if st.button("Run cleaning pipeline", type="primary"):
            result = run_safely(
                clean_dataset,
                st.session_state.raw_df,
                date_column=st.session_state.date_col,
                target_column=st.session_state.target_col,
                group_columns=st.session_state.group_cols,
                numeric_fill_strategy=strategy,
                spinner_text="Cleaning dataset...",
            )
            if result is not None:
                st.session_state.cleaning_result = result
                st.success("Cleaning complete.")

        result = st.session_state.cleaning_result
        if result is not None:
            m1, m2, m3 = st.columns(3)
            m1.metric("Duplicates Removed", result.rows_dropped_duplicates)
            m2.metric("Invalid Dates Dropped", result.rows_dropped_invalid_dates)
            m3.metric("Missing Values Filled", result.missing_values_filled)

            st.subheader("Actions taken")
            for action in result.actions_taken:
                st.write(f"✔ {action}")
            for w in result.warnings:
                st.warning(w)

            st.subheader("Cleaned data preview")
            st.dataframe(result.df.head(20), use_container_width=True)


# ========================================================================
# FEATURE ENGINEERING
# ========================================================================
elif page == "Feature Engineering":
    st.title("Feature Engineering")
    if st.session_state.cleaning_result is None:
        st.info("Run Data Cleaning first.")
    else:
        if st.button("Generate features", type="primary"):
            fe_result = run_safely(
                engineer_features,
                st.session_state.cleaning_result.df,
                date_column=st.session_state.date_col,
                target_column=st.session_state.target_col,
                group_columns=st.session_state.group_cols,
                spinner_text="Engineering features...",
            )
            if fe_result is not None:
                st.session_state.fe_result = fe_result
                st.success(f"Generated {len(fe_result.feature_columns)} features.")

        fe_result = st.session_state.fe_result
        if fe_result is not None:
            st.subheader("Generated features")
            explain_df = pd.DataFrame(
                {"Feature": list(fe_result.explanations.keys()),
                 "Explanation": list(fe_result.explanations.values())}
            )
            st.dataframe(explain_df, use_container_width=True, height=350)

            st.subheader("Feature-engineered data preview")
            preview_cols = (
                [st.session_state.date_col, st.session_state.target_col]
                + fe_result.feature_columns[:8]
            )
            st.dataframe(fe_result.df[preview_cols].tail(20), use_container_width=True)

            with st.expander("Correlation heatmap"):
                fig = viz.plot_correlation_heatmap(
                    fe_result.df, columns=[st.session_state.target_col] + fe_result.feature_columns
                )
                st.pyplot(fig)


# ========================================================================
# MODEL TRAINING
# ========================================================================
elif page == "Model Training":
    st.title("Model Training")
    if st.session_state.fe_result is None:
        st.info("Run Feature Engineering first.")
    else:
        available = list(MODEL_REGISTRY.keys())
        selected = st.multiselect("Models to train", available, default=st.session_state.selected_models)
        st.session_state.selected_models = selected

        n_rows = len(st.session_state.fe_result.df.dropna(
            subset=st.session_state.fe_result.feature_columns + [st.session_state.target_col]
        ))
        if n_rows < MIN_ROWS_TO_TRAIN:
            st.warning(
                f"Only {n_rows} usable rows after feature engineering "
                f"(need at least {MIN_ROWS_TO_TRAIN}). Consider a longer date range "
                "or fewer grouping columns."
            )

        if st.button("Train models", type="primary", disabled=(not selected or n_rows < 20)):
            progress = st.progress(0, text="Preparing training data...")
            progress.progress(30, text="Training models...")
            report = run_safely(
                train_and_evaluate,
                st.session_state.fe_result.df,
                feature_columns=st.session_state.fe_result.feature_columns,
                target_column=st.session_state.target_col,
                models_to_run=selected,
                spinner_text="Training and evaluating models...",
            )
            progress.progress(100, text="Done.")
            if report is not None:
                st.session_state.training_report = report
                st.success(f"Training complete. Best model: {report.best_model_name}")

        report = st.session_state.training_report
        if report is not None:
            st.caption(
                f"Trained on {report.X_train_shape[0]:,} rows, "
                f"tested on {report.X_test_shape[0]:,} rows, "
                f"{len(report.feature_columns)} features."
            )


# ========================================================================
# MODEL COMPARISON
# ========================================================================
elif page == "Model Comparison":
    st.title("Model Comparison")
    report = st.session_state.training_report
    if report is None:
        st.info("Train models first on the 'Model Training' page.")
    else:
        rows = []
        for r in report.results:
            rows.append({
                "Model": r.name, "MAE": r.mae, "MSE": r.mse, "RMSE": r.rmse,
                "MAPE (%)": r.mape, "R²": r.r2, "Adjusted R²": r.adjusted_r2,
                "CV RMSE": r.cv_score, "Train Time (s)": r.training_time_sec,
                "Inference Time (s)": r.inference_time_sec,
            })
        comparison_df = pd.DataFrame(rows).sort_values("RMSE")

        def highlight_best(row):
            is_best = row["Model"] == report.best_model_name
            return ["background-color: #E7F4EA" if is_best else "" for _ in row]

        st.subheader("Model Ranking")
        st.dataframe(comparison_df.style.apply(highlight_best, axis=1), use_container_width=True)
        st.success(f"🏆 Best model: **{report.best_model_name}** (lowest RMSE)")

        st.subheader("Visual comparison")
        fig = viz.plot_model_comparison(comparison_df["Model"].tolist(), comparison_df["RMSE"].tolist())
        st.pyplot(fig)

        best_result = next(r for r in report.results if r.name == report.best_model_name)

        tabs = st.tabs(["Actual vs Predicted", "Residual Analysis", "Feature Importance"])
        with tabs[0]:
            st.pyplot(viz.plot_actual_vs_predicted(best_result.y_test, best_result.y_pred))
        with tabs[1]:
            st.pyplot(viz.plot_residuals(best_result.y_test, best_result.y_pred))
        with tabs[2]:
            if best_result.feature_importances:
                st.pyplot(viz.plot_feature_importance(best_result.feature_importances))
            else:
                st.info(f"{best_result.name} does not expose feature importances.")


# ========================================================================
# FORECAST DASHBOARD
# ========================================================================
elif page == "Forecast Dashboard":
    st.title("Forecast Dashboard")
    report = st.session_state.training_report
    fe_result = st.session_state.fe_result
    if report is None or fe_result is None:
        st.info("Train models first.")
    else:
        date_col = st.session_state.date_col
        target_col = st.session_state.target_col
        group_cols = st.session_state.group_cols

        c1, c2 = st.columns(2)
        with c1:
            horizon_label = st.selectbox("Forecast horizon", list(HORIZON_PRESETS.keys()))
            if horizon_label == "Custom Forecast Horizon":
                horizon_days = st.number_input("Custom horizon (days)", 1, 730, 30)
            else:
                horizon_days = HORIZON_PRESETS[horizon_label]
        with c2:
            filter_col = None
            filter_val = None
            if group_cols:
                filter_col = st.selectbox("Forecast granularity", ["Overall Business"] + group_cols)
                if filter_col != "Overall Business":
                    options = sorted(fe_result.df[filter_col].dropna().unique().tolist())
                    filter_val = st.selectbox(f"Select {filter_col}", options)

        if st.button("Generate forecast", type="primary"):
            df = fe_result.df.copy()
            if filter_col and filter_col != "Overall Business" and filter_val is not None:
                series_df = df[df[filter_col] == filter_val]
            else:
                series_df = df.groupby(date_col, as_index=False)[target_col].sum()
                # Re-engineer features on the aggregated overall series so
                # lag/rolling features reflect the aggregate, not one group.
                fe_overall = run_safely(
                    engineer_features, series_df, date_col, target_col,
                    group_columns=[], spinner_text="Preparing aggregate series...",
                )
                if fe_overall is None:
                    st.stop()
                series_df = fe_overall.df

            best_result = next(r for r in report.results if r.name == report.best_model_name)
            residual_std = float(np.std(best_result.y_test - best_result.y_pred))

            forecast_result = run_safely(
                recursive_forecast,
                model=best_result.model,
                history_df=series_df,
                date_column=date_col,
                target_column=target_col,
                feature_columns=report.feature_columns,
                horizon_days=int(horizon_days),
                residual_std=residual_std,
                spinner_text=f"Forecasting {horizon_days} days ahead...",
            )
            if forecast_result is not None:
                st.session_state.forecast_result = forecast_result
                st.success(f"Forecast generated for the next {horizon_days} days.")

        forecast_result = st.session_state.forecast_result
        if forecast_result is not None:
            m1, m2, m3 = st.columns(3)
            m1.metric("Forecasted Total", format_inr_compact(forecast_result.forecast_df['Forecast'].sum()))
            m2.metric("Forecasted Daily Avg", format_inr_compact(forecast_result.forecast_df['Forecast'].mean()))
            trend = forecast_result.forecast_df["Forecast"].iloc[-1] - forecast_result.forecast_df["Forecast"].iloc[0]
            m3.metric("Trend", "Upward" if trend > 0 else "Downward/Flat", delta=f"{trend:,.1f}")

            st.pyplot(viz.plot_forecast(forecast_result.history_df.tail(180), forecast_result.forecast_df))
            with st.expander("Forecast confidence interval"):
                st.pyplot(viz.plot_forecast_confidence(forecast_result.forecast_df))
            with st.expander("Forecast data table"):
                st.dataframe(forecast_result.forecast_df, use_container_width=True)


# ========================================================================
# BUSINESS INSIGHTS
# ========================================================================
elif page == "Business Insights":
    st.title("Business Insights")
    fe_result = st.session_state.fe_result
    if fe_result is None:
        st.info("Run Feature Engineering first (Business Insights use the cleaned, dated dataset).")
    else:
        group_cols = st.session_state.group_cols
        category_col = next((c for c in group_cols if "categ" in c.lower()), None)
        region_col = next((c for c in group_cols if "region" in c.lower()), None)
        promo_col = next((c for c in fe_result.df.columns if "promo" in c.lower()), None)
        inventory_col = next((c for c in fe_result.df.columns if "inventory" in c.lower()), None)

        if st.button("Generate insights", type="primary"):
            insights = run_safely(
                generate_insights,
                fe_result.df,
                date_col=st.session_state.date_col,
                target_col=st.session_state.target_col,
                forecast_df=st.session_state.forecast_result.forecast_df if st.session_state.forecast_result else None,
                category_col=category_col,
                region_col=region_col,
                promotion_col=promo_col,
                inventory_col=inventory_col,
                spinner_text="Analyzing business trends...",
            )
            if insights is not None:
                st.session_state.insights = insights

        insights = st.session_state.insights
        if insights is not None:
            cols = st.columns(len(insights.headline_metrics))
            for col, (label, value) in zip(cols, insights.headline_metrics.items()):
                col.metric(label, value)

            st.subheader("Top performers")
            for item in insights.top_performers:
                st.write(f"📈 {item}")

            st.subheader("Areas of concern")
            for item in insights.declining_items:
                st.write(f"📉 {item}")

            st.subheader("Seasonal patterns")
            for item in insights.seasonal_notes:
                st.write(f"🗓️ {item}")

            if insights.promotion_impact:
                st.subheader("Promotion impact")
                st.write(f"🏷️ {insights.promotion_impact}")

            if insights.inventory_notes:
                st.subheader("Inventory")
                for item in insights.inventory_notes:
                    st.write(f"📦 {item}")

            st.subheader("Recommendations")
            for rec in insights.recommendations:
                st.success(rec)


# ========================================================================
# DOWNLOADS
# ========================================================================
elif page == "Downloads":
    st.title("Downloads")

    if st.session_state.cleaning_result is not None:
        st.download_button(
            "Download cleaned dataset (CSV)",
            data=df_to_csv_bytes(st.session_state.cleaning_result.df),
            file_name="cleaned_dataset.csv",
            mime="text/csv",
        )
    else:
        st.caption("Cleaned dataset not available yet — run Data Cleaning.")

    if st.session_state.training_report is not None:
        report = st.session_state.training_report
        comparison_df = pd.DataFrame([
            {"Model": r.name, "MAE": r.mae, "RMSE": r.rmse, "MAPE (%)": r.mape,
             "R2": r.r2, "Adjusted_R2": r.adjusted_r2, "CV_RMSE": r.cv_score}
            for r in report.results
        ])
        st.download_button(
            "Download evaluation metrics (CSV)",
            data=df_to_csv_bytes(comparison_df),
            file_name="evaluation_metrics.csv",
            mime="text/csv",
        )

        best_result = next(r for r in report.results if r.name == report.best_model_name)
        st.download_button(
            "Download best trained model (.pkl)",
            data=model_to_pickle_bytes(best_result.model),
            file_name="best_model.pkl",
            mime="application/octet-stream",
        )

        if st.session_state.insights is not None:
            pdf_bytes = build_evaluation_pdf(
                model_name=report.best_model_name,
                metrics={
                    "MAE": best_result.mae, "RMSE": best_result.rmse,
                    "MAPE (%)": best_result.mape, "R2": best_result.r2,
                    "Adjusted R2": best_result.adjusted_r2,
                },
                insights_headline=st.session_state.insights.headline_metrics,
                recommendations=st.session_state.insights.recommendations,
            )
            st.download_button(
                "Download evaluation & insights report (PDF)",
                data=pdf_bytes,
                file_name="evaluation_report.pdf",
                mime="application/pdf",
            )
    else:
        st.caption("Model evaluation exports not available yet — train models first.")

    if st.session_state.forecast_result is not None:
        st.download_button(
            "Download forecast (CSV)",
            data=df_to_csv_bytes(st.session_state.forecast_result.forecast_df),
            file_name="forecast.csv",
            mime="text/csv",
        )
    else:
        st.caption("Forecast export not available yet — generate a forecast first.")


# ========================================================================
# ABOUT
# ========================================================================
elif page == "About":
    st.title("About this Platform")
    st.markdown(
        """
        **Enterprise Sales & Demand Forecasting Platform** is an end-to-end
        machine learning application demonstrating production-style ML
        engineering: data validation, cleaning, feature engineering, model
        comparison, recursive time-series forecasting, and automated business
        insight generation.

        **Tech stack:** Python, Streamlit, scikit-learn, XGBoost, Matplotlib, Seaborn.

        **Architecture:** modular `src/` package, chronological train/test
        splitting to avoid look-ahead bias, group-aware lag/rolling features,
        and a recursive multi-step forecasting engine.

        This is under active development — classical time-series models
        (ARIMA/SARIMA/Prophet), hyperparameter tuning, and additional model
        families are planned next.
        """
    )
