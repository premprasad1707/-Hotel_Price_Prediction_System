"""
Hotel Price Prediction — Streamlit Dashboard
Beautiful multi-page UI with glassmorphism cards, animated Plotly charts.
"""

import os
import sys
import json
import warnings
import pandas as pd
import numpy as np
import joblib
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="🏨 Hotel Price Predictor",
    page_icon="🏨",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# GLOBAL CSS — Glassmorphism + Gradient UI
# ─────────────────────────────────────────────
st.markdown("""
<style>
/* ── Base & Font ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* ── Background gradient ── */
.stApp {
    background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
    min-height: 100vh;
}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: rgba(255,255,255,0.04);
    backdrop-filter: blur(20px);
    border-right: 1px solid rgba(255,255,255,0.1);
}
section[data-testid="stSidebar"] * { color: #e0e0ff !important; }

/* ── KPI Glass Cards ── */
.kpi-card {
    background: rgba(255,255,255,0.08);
    backdrop-filter: blur(20px);
    border: 1px solid rgba(255,255,255,0.15);
    border-radius: 16px;
    padding: 24px 20px;
    text-align: center;
    transition: transform 0.3s ease, box-shadow 0.3s ease;
    margin-bottom: 12px;
}
.kpi-card:hover {
    transform: translateY(-4px);
    box-shadow: 0 12px 40px rgba(100,80,255,0.3);
}
.kpi-icon { font-size: 2rem; margin-bottom: 8px; }
.kpi-value {
    font-size: 2.2rem;
    font-weight: 700;
    background: linear-gradient(90deg, #a78bfa, #60a5fa);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.kpi-label {
    font-size: 0.85rem;
    color: #b0b0cc;
    margin-top: 4px;
    text-transform: uppercase;
    letter-spacing: 1px;
}

/* ── Section headers ── */
.section-header {
    font-size: 1.5rem;
    font-weight: 700;
    color: #ffffff;
    margin: 24px 0 16px;
    padding-bottom: 8px;
    border-bottom: 2px solid rgba(167,139,250,0.4);
}

/* ── Prediction result card ── */
.pred-card {
    border-radius: 18px;
    padding: 28px;
    margin-top: 16px;
    text-align: center;
    font-size: 1.1rem;
    font-weight: 600;
    color: white;
    backdrop-filter: blur(10px);
}
.pred-budget  { background: linear-gradient(135deg, #059669, #34d399); }
.pred-standard{ background: linear-gradient(135deg, #d97706, #fbbf24); }
.pred-premium { background: linear-gradient(135deg, #dc2626, #f87171); }

/* ── Streamlit buttons ── */
.stButton > button {
    background: linear-gradient(135deg, #7c3aed, #4f46e5);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 10px 28px;
    font-weight: 600;
    font-size: 1rem;
    transition: all 0.3s ease;
    width: 100%;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #6d28d9, #4338ca);
    transform: translateY(-2px);
    box-shadow: 0 8px 20px rgba(124,58,237,0.5);
}

/* ── DataFrames ── */
.stDataFrame { border-radius: 12px; overflow: hidden; }

/* ── Selectbox, Sliders ── */
.stSelectbox > div > div,
.stSlider > div { background: rgba(255,255,255,0.07) !important; border-radius: 8px; }

/* ── Metrics ── */
div[data-testid="metric-container"] {
    background: rgba(255,255,255,0.06);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 12px;
    padding: 12px;
}

/* ── Plotly chart background ── */
.js-plotly-plot { border-radius: 16px; }

/* ── Text ── */
h1, h2, h3, h4, p, label, span { color: #e0e0ff; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# HELPERS — Load Data & Artifacts
# ─────────────────────────────────────────────
PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(255,255,255,0.03)",
    font=dict(color="#e0e0ff", family="Inter"),
    margin=dict(t=50, b=30, l=10, r=10),
    legend=dict(bgcolor="rgba(0,0,0,0)"),
)

PALETTE = px.colors.qualitative.Vivid

@st.cache_data(show_spinner=False)
def load_predictions():
    path = "exports/predictions.csv"
    if os.path.exists(path):
        return pd.read_csv(path)
    return None

@st.cache_data(show_spinner=False)
def load_segments():
    path = "exports/segments.csv"
    if os.path.exists(path):
        return pd.read_csv(path)
    return None

@st.cache_data(show_spinner=False)
def load_model_comparison():
    path = "exports/model_comparison.csv"
    if os.path.exists(path):
        return pd.read_csv(path)
    return None

@st.cache_data(show_spinner=False)
def load_feature_importance():
    path = "exports/feature_importance.csv"
    if os.path.exists(path):
        return pd.read_csv(path)
    return None


@st.cache_data(show_spinner=False)
def price_category_tertile_thresholds():
    """Match predict.py: lower/middle/upper thirds of training-set predictions."""
    path = "exports/predictions.csv"
    if not os.path.exists(path):
        return 1000.0, 5000.0
    s = pd.read_csv(path, usecols=["predicted_price"])["predicted_price"]
    lo, hi = s.quantile([1 / 3, 2 / 3])
    return float(lo), float(hi)


@st.cache_resource(show_spinner=False)
def load_model_artifacts():
    try:
        model = joblib.load("models/best_model.pkl")
        scaler = joblib.load("models/scaler.pkl")
        with open("models/features.json") as f:
            feat_info = json.load(f)
        return model, scaler, feat_info
    except Exception:
        return None, None, None


@st.cache_data(show_spinner=False)
def load_preprocess_columns_meta():
    path = "data/processed/columns.json"
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return None


PREDICT_FEATURE_LABELS = {
    "hotel": "Hotel type",
    "is_canceled": "Reservation cancelled",
    "lead_time": "Lead time (days before arrival)",
    "arrival_date_year": "Arrival year",
    "arrival_date_month": "Arrival month",
    "arrival_date_week_number": "Arrival week number (1-53)",
    "arrival_date_day_of_month": "Arrival day of month",
    "stays_in_weekend_nights": "Weekend nights",
    "stays_in_week_nights": "Weekday nights",
    "adults": "Adults",
    "children": "Children",
    "babies": "Infants",
    "meal": "Meal plan",
    "country": "Guest country (code)",
    "market_segment": "Market segment",
    "distribution_channel": "Distribution channel",
    "is_repeated_guest": "Repeat guest",
    "previous_cancellations": "Previous cancellations",
    "previous_bookings_not_canceled": "Prior completed stays",
    "reserved_room_type": "Reserved room type",
    "assigned_room_type": "Assigned room type",
    "booking_changes": "Booking changes (count)",
    "deposit_type": "Deposit type",
    "agent": "Travel agent ID",
    "company": "Company / contract ID",
    "days_in_waiting_list": "Days on waiting list",
    "customer_type": "Customer type",
    "required_car_parking_spaces": "Parking spaces needed",
    "total_of_special_requests": "Special requests (count)",
    "reservation_status": "Reservation status",
    "reservation_status_date": "Status date (encoded)",
}

PREDICT_FEATURE_HELP = {
    "lead_time": "Days between booking and check-in.",
    "adr": "Actual daily rate in the training data (not an input here).",
    "agent": "Numeric ID from the training data (OTA / agent channel).",
    "company": "Numeric corporate ID from the training data.",
    "reservation_status_date": "Label-encoded calendar date as in the cleaned training CSV.",
}

PREDICT_FORM_SECTIONS = [
    (
        "Property, stay & services",
        [
            "hotel",
            "meal",
            "reserved_room_type",
            "assigned_room_type",
            "stays_in_weekend_nights",
            "stays_in_week_nights",
            "adults",
            "children",
            "babies",
            "required_car_parking_spaces",
            "total_of_special_requests",
        ],
    ),
    (
        "Arrival schedule",
        [
            "lead_time",
            "arrival_date_year",
            "arrival_date_month",
            "arrival_date_week_number",
            "arrival_date_day_of_month",
        ],
    ),
    (
        "Market & guest origin",
        [
            "country",
            "market_segment",
            "distribution_channel",
            "customer_type",
            "deposit_type",
        ],
    ),
    (
        "History, agent & waitlist",
        [
            "is_repeated_guest",
            "previous_cancellations",
            "previous_bookings_not_canceled",
            "booking_changes",
            "agent",
            "company",
            "days_in_waiting_list",
        ],
    ),
    (
        "Reservation outcome",
        ["is_canceled", "reservation_status", "reservation_status_date"],
    ),
]

BINARY_RADIO_FEATURES = frozenset({"is_canceled", "is_repeated_guest"})


def _column_is_integer_like(s: pd.Series) -> bool:
    s = s.dropna()
    if s.empty:
        return False
    return bool((np.abs(s.values - np.round(s.values)) < 1e-6).all())


def render_predict_field(feat: str, ref_df: pd.DataFrame | None, encoders: dict):
    label = PREDICT_FEATURE_LABELS.get(feat, feat.replace("_", " ").title())
    hel = PREDICT_FEATURE_HELP.get(feat)

    if ref_df is None or feat not in ref_df.columns:
        return st.number_input(label, value=0.0, key=f"pred_{feat}", help=hel)

    col_data = ref_df[feat].dropna()
    if col_data.empty:
        return st.number_input(label, value=0.0, key=f"pred_{feat}", help=hel)

    if feat in encoders:
        classes = list(encoders[feat])
        med_code = int(round(float(col_data.median())))
        med_code = int(np.clip(med_code, 0, len(classes) - 1))
        chosen = st.selectbox(
            label,
            options=classes,
            index=med_code,
            key=f"pred_{feat}",
            help=hel,
        )
        return classes.index(chosen)

    if feat in BINARY_RADIO_FEATURES:
        default = int(np.clip(round(float(col_data.median())), 0, 1))
        return st.radio(
            label,
            options=[0, 1],
            index=default,
            format_func=lambda x: "No" if x == 0 else "Yes",
            horizontal=True,
            key=f"pred_{feat}",
            help=hel,
        )

    mn_f, mx_f, med_f = float(col_data.min()), float(col_data.max()), float(col_data.median())
    int_like = _column_is_integer_like(col_data)
    span = mx_f - mn_f

    if int_like and span <= 800 and mx_f <= 2e6:
        lo, hi = int(mn_f), int(mx_f)
        default = int(round(np.clip(med_f, lo, hi)))
        return st.slider(label, lo, hi, default, key=f"pred_{feat}", help=hel)

    step = 1.0 if span > 200 else (0.1 if span > 20 else 0.01)
    return st.number_input(
        label,
        min_value=mn_f,
        max_value=mx_f,
        value=float(np.clip(med_f, mn_f, mx_f)),
        step=step,
        format="%.2f",
        key=f"pred_{feat}",
        help=hel,
    )


def kpi_card(icon, value, label):
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-icon">{icon}</div>
        <div class="kpi-value">{value}</div>
        <div class="kpi-label">{label}</div>
    </div>
    """, unsafe_allow_html=True)


def section(title):
    st.markdown(f'<div class="section-header">{title}</div>', unsafe_allow_html=True)


# ─────────────────────────────────────────────
# SIDEBAR NAVIGATION
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding:20px 0;'>
        <div style='font-size:3rem;'>🏨</div>
        <div style='font-size:1.3rem; font-weight:700; color:#a78bfa;'>HotelPrice AI</div>
        <div style='font-size:0.78rem; color:#8080aa; margin-top:4px;'>ML-Powered Prediction System</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    page = st.radio(
        "📌 Navigation",
        ["🏠 Overview", "📋 Predictions Table", "🧩 Customer Segments",
         "🔮 Predict New Hotel", "📊 Model Performance"],
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown("""
    <div style='font-size:0.75rem; color:#6060aa; padding:0 8px;'>
        <b>Pipeline Status</b><br>
    </div>
    """, unsafe_allow_html=True)

    def status_badge(label, path):
        ok = os.path.exists(path)
        icon = "✅" if ok else "⚠️"
        color = "#34d399" if ok else "#f87171"
        st.markdown(f"<span style='color:{color};font-size:0.8rem;'>{icon} {label}</span>", unsafe_allow_html=True)

    status_badge("Preprocessed data", "data/processed/cleaned.csv")
    status_badge("Trained model", "models/best_model.pkl")
    status_badge("Predictions", "exports/predictions.csv")
    status_badge("Segments", "exports/segments.csv")

    st.markdown("---")

    # Upload CSV
    st.markdown("**📂 Upload Dataset**")
    uploaded = st.file_uploader("Upload CSV to run pipeline", type=["csv"])
    if uploaded:
        os.makedirs("data/raw", exist_ok=True)
        with open(f"data/raw/{uploaded.name}", "wb") as f:
            f.write(uploaded.getbuffer())
        st.success(f"Saved: {uploaded.name}")
        st.info("Now run:\n```\npython src/preprocess.py\npython src/train.py\npython src/predict.py\npython src/segment.py\n```")


# ══════════════════════════════════════════════
# PAGE 1 — OVERVIEW
# ══════════════════════════════════════════════
if page == "🏠 Overview":
    st.markdown("""
    <h1 style='text-align:center; background:linear-gradient(90deg,#a78bfa,#60a5fa);
    -webkit-background-clip:text;-webkit-text-fill-color:transparent;
    font-size:2.8rem; margin-bottom:4px;'>🏨 Hotel Price Intelligence</h1>
    <p style='text-align:center;color:#8080aa;font-size:1rem;margin-bottom:32px;'>
    AI-powered price prediction & market segmentation dashboard</p>
    """, unsafe_allow_html=True)

    df = load_predictions()

    if df is None:
        st.warning("⚠️ No predictions found. Run the pipeline first: `preprocess.py → train.py → predict.py`")
        st.stop()

    # ── KPI Row ──
    total = len(df)
    avg_pred = df["predicted_price"].mean() if "predicted_price" in df.columns else 0
    premium_pct = (df["price_category"] == "Premium").sum() / total * 100 if "price_category" in df.columns else 0
    budget_pct  = (df["price_category"] == "Budget").sum()  / total * 100 if "price_category" in df.columns else 0

    c1, c2, c3, c4 = st.columns(4)
    with c1: kpi_card("🏨", f"{total:,}", "Total Hotels")
    with c2: kpi_card("💰", f"₹{avg_pred:,.0f}", "Avg Predicted Price")
    with c3: kpi_card("⭐", f"{premium_pct:.1f}%", "Premium Properties")
    with c4: kpi_card("🏷️", f"{budget_pct:.1f}%", "Budget Properties")

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Chart Row ──
    col1, col2 = st.columns(2)

    if "price_category" in df.columns:
        with col1:
            section("Price Category Distribution")
            cat_counts = df["price_category"].value_counts()
            fig_donut = go.Figure(go.Pie(
                labels=cat_counts.index,
                values=cat_counts.values,
                hole=0.55,
                marker=dict(colors=["#34d399", "#fbbf24", "#f87171"], line=dict(color="#0f0c29", width=2)),
                textfont=dict(size=13),
            ))
            fig_donut.update_layout(**PLOTLY_LAYOUT, title="Price Categories (Donut)")
            fig_donut.add_annotation(text=f"<b>{total:,}</b><br>Hotels", x=0.5, y=0.5,
                font=dict(size=16, color="#e0e0ff"), showarrow=False)
            st.plotly_chart(fig_donut, use_container_width=True)

    if "predicted_price" in df.columns:
        with col2:
            section("Predicted Price Distribution")
            fig_hist = px.histogram(
                df, x="predicted_price", nbins=50,
                color_discrete_sequence=["#7c3aed"],
                labels={"predicted_price": "Predicted Price (₹)"},
            )
            fig_hist.update_traces(marker_line_color="#a78bfa", marker_line_width=0.5)
            fig_hist.update_layout(**PLOTLY_LAYOUT, title="Price Frequency Distribution",
                                   bargap=0.05)
            st.plotly_chart(fig_hist, use_container_width=True)

    # ── Price Category Bar ──
    if "price_category" in df.columns and "predicted_price" in df.columns:
        section("Avg Price by Category")
        avg_by_cat = df.groupby("price_category")["predicted_price"].mean().reset_index()
        fig_bar = px.bar(
            avg_by_cat, x="price_category", y="predicted_price",
            color="price_category",
            color_discrete_map={"Budget": "#34d399", "Standard": "#fbbf24", "Premium": "#f87171"},
            text_auto=".0f",
            labels={"predicted_price": "Avg Price (₹)", "price_category": "Category"},
        )
        fig_bar.update_traces(textposition="outside", marker_line_width=0)
        fig_bar.update_layout(**PLOTLY_LAYOUT, title="Average Predicted Price by Category", showlegend=False)
        st.plotly_chart(fig_bar, use_container_width=True)


# ══════════════════════════════════════════════
# PAGE 2 — PREDICTIONS TABLE
# ══════════════════════════════════════════════
elif page == "📋 Predictions Table":
    st.markdown("<h1 style='color:#a78bfa;'>📋 Predictions Table</h1>", unsafe_allow_html=True)

    df = load_predictions()
    if df is None:
        st.warning("No predictions found. Run the pipeline first.")
        st.stop()

    # Filters
    col1, col2, col3 = st.columns(3)
    with col1:
        if "price_category" in df.columns:
            cats = ["All"] + sorted(df["price_category"].unique().tolist())
            chosen_cat = st.selectbox("Filter by Price Category", cats)
        else:
            chosen_cat = "All"
    with col2:
        if "predicted_price" in df.columns:
            min_p, max_p = float(df["predicted_price"].min()), float(df["predicted_price"].max())
            price_range = st.slider("Price Range (₹)", min_p, max_p, (min_p, max_p))
        else:
            price_range = None
    with col3:
        sort_col = st.selectbox("Sort by", ["predicted_price"] + [c for c in df.columns if c != "predicted_price"][:5])

    filtered = df.copy()
    if chosen_cat != "All" and "price_category" in df.columns:
        filtered = filtered[filtered["price_category"] == chosen_cat]
    if price_range and "predicted_price" in df.columns:
        filtered = filtered[(filtered["predicted_price"] >= price_range[0]) &
                            (filtered["predicted_price"] <= price_range[1])]
    if sort_col in filtered.columns:
        filtered = filtered.sort_values(sort_col, ascending=False)

    st.markdown(f"<p style='color:#8080aa;'>Showing <b style='color:#a78bfa;'>{len(filtered):,}</b> of {len(df):,} records</p>", unsafe_allow_html=True)

    # Show display columns
    display_cols = ["predicted_price", "price_category", "pricing_strategy"]
    extra = [c for c in filtered.columns if c not in display_cols][:6]
    show_cols = extra + display_cols
    show_cols = [c for c in show_cols if c in filtered.columns]

    st.dataframe(
        filtered[show_cols].reset_index(drop=True),
        use_container_width=True,
        height=420,
    )

    # Download button
    csv_bytes = filtered.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Download Filtered CSV",
        data=csv_bytes,
        file_name="filtered_predictions.csv",
        mime="text/csv",
    )


# ══════════════════════════════════════════════
# PAGE 3 — CUSTOMER SEGMENTS
# ══════════════════════════════════════════════
elif page == "🧩 Customer Segments":
    st.markdown("<h1 style='color:#a78bfa;'>🧩 Hotel Segments</h1>", unsafe_allow_html=True)

    df = load_segments()
    if df is None:
        st.warning("No segment data found. Run segment.py first.")
        st.stop()

    col1, col2 = st.columns(2)

    if "segment" in df.columns:
        with col1:
            section("Segment Distribution")
            seg_counts = df["segment"].value_counts()
            fig_pie = px.pie(
                values=seg_counts.values,
                names=seg_counts.index,
                color_discrete_sequence=PALETTE,
                hole=0.4,
            )
            fig_pie.update_layout(**PLOTLY_LAYOUT, title="Hotels by Segment")
            st.plotly_chart(fig_pie, use_container_width=True)

        with col2:
            section("Avg Predicted Price by Segment")
            if "predicted_price" in df.columns:
                seg_price = df.groupby("segment")["predicted_price"].mean().reset_index()
                fig_bar = px.bar(
                    seg_price, x="segment", y="predicted_price",
                    color="segment", color_discrete_sequence=PALETTE,
                    text_auto=".0f",
                )
                fig_bar.update_traces(textposition="outside")
                fig_bar.update_layout(**PLOTLY_LAYOUT, title="Avg Price by Segment", showlegend=False)
                st.plotly_chart(fig_bar, use_container_width=True)

    # Scatter: look for usable axes
    section("Segment Scatter Plot")
    num_cols = df.select_dtypes(include=np.number).columns.tolist()
    num_cols = [c for c in num_cols if "id" not in c.lower() and "cluster" not in c.lower()]

    if len(num_cols) >= 2 and "segment" in df.columns:
        c1, c2 = st.columns(2)
        with c1: x_axis = st.selectbox("X Axis", num_cols, index=0)
        with c2: y_axis = st.selectbox("Y Axis", num_cols, index=min(1, len(num_cols)-1))

        fig_scatter = px.scatter(
            df.sample(min(2000, len(df)), random_state=42),
            x=x_axis, y=y_axis,
            color="segment",
            color_discrete_sequence=PALETTE,
            opacity=0.7,
            size_max=10,
        )
        fig_scatter.update_layout(**PLOTLY_LAYOUT, title=f"{x_axis} vs {y_axis} by Segment")
        st.plotly_chart(fig_scatter, use_container_width=True)


# ══════════════════════════════════════════════
# PAGE 4 — PREDICT NEW HOTEL
# ══════════════════════════════════════════════
elif page == "🔮 Predict New Hotel":
    st.markdown("<h1 style='color:#a78bfa;'>🔮 Predict New Hotel Price</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color:#8080aa;'>Fill in hotel attributes to get an instant AI-powered price prediction.</p>", unsafe_allow_html=True)

    model, scaler, feat_info = load_model_artifacts()

    if model is None:
        st.error("❌ Model not found. Please run train.py first.")
        st.stop()

    features = feat_info.get("features", [])
    if not features:
        st.error("No features found in features.json.")
        st.stop()

    try:
        ref_df = pd.read_csv("data/processed/cleaned.csv")
    except Exception:
        ref_df = None

    meta = load_preprocess_columns_meta()
    encoders = (meta or {}).get("encoders") or {}

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(
        "<div style='background:rgba(255,255,255,0.05);border-radius:16px;padding:24px;'>",
        unsafe_allow_html=True,
    )

    input_values = {}
    first_expander = True
    for title, flist in PREDICT_FORM_SECTIONS:
        section_feats = [f for f in flist if f in features]
        if not section_feats:
            continue
        with st.expander(title, expanded=first_expander):
            first_expander = False
            c1, c2 = st.columns(2)
            for j, feat in enumerate(section_feats):
                with c1 if j % 2 == 0 else c2:
                    input_values[feat] = render_predict_field(feat, ref_df, encoders)

    other_feats = [f for f in features if f not in input_values]
    if other_feats:
        with st.expander("Other attributes", expanded=False):
            c1, c2 = st.columns(2)
            for j, feat in enumerate(other_feats):
                with c1 if j % 2 == 0 else c2:
                    input_values[feat] = render_predict_field(feat, ref_df, encoders)

    st.markdown("</div>", unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    if st.button("🔮 Predict Price Now"):
        try:
            row = pd.DataFrame([input_values])[features]
            row_scaled = scaler.transform(row.values)
            pred = model.predict(row_scaled)[0]

            low_th, high_th = price_category_tertile_thresholds()
            if pred < low_th:
                cat, card_class, emoji = "Budget", "pred-budget", "🟢"
                strategy = "🏷️ Consider slight price increase or bundle services"
            elif pred < high_th:
                cat, card_class, emoji = "Standard", "pred-standard", "🟡"
                strategy = "✅ Price is well-calibrated for the market"
            else:
                cat, card_class, emoji = "Premium", "pred-premium", "🔴"
                strategy = "📈 Emphasize premium amenities to justify pricing"

            st.markdown(f"""
            <div class="pred-card {card_class}">
                <div style="font-size:3rem;">{emoji}</div>
                <div style="font-size:2.5rem; font-weight:800; margin:12px 0;">{pred:,.2f}</div>
                <div style="font-size:1.3rem; opacity:0.9;">{cat} Property</div>
                <div style="font-size:0.95rem; margin-top:12px; opacity:0.85;">{strategy}</div>
            </div>
            """, unsafe_allow_html=True)

            c1, c2, c3 = st.columns(3)
            c1.metric("Predicted price", f"{pred:,.0f}")
            c2.metric("Price Category", cat)
            c3.metric("Best Model", feat_info.get("best_model", "N/A"))

        except Exception as e:
            st.error(f"Prediction error: {e}")


# ══════════════════════════════════════════════
# PAGE 5 — MODEL PERFORMANCE
# ══════════════════════════════════════════════
elif page == "📊 Model Performance":
    st.markdown("<h1 style='color:#a78bfa;'>📊 Model Performance</h1>", unsafe_allow_html=True)

    comp_df = load_model_comparison()
    imp_df = load_feature_importance()

    if comp_df is None:
        st.warning("No model comparison data found. Run train.py first.")
        st.stop()

    # ── Model Comparison Bar ──
    section("Model Comparison — R² Score")
    comp_sorted = comp_df.sort_values("R2", ascending=True)
    fig_comp = px.bar(
        comp_sorted, x="R2", y="Model",
        orientation="h",
        color="R2",
        color_continuous_scale="Viridis",
        text=comp_sorted["R2"].round(4),
        labels={"R2": "R² Score"},
    )
    fig_comp.update_traces(textposition="outside")
    fig_comp.update_layout(**PLOTLY_LAYOUT, title="All Models — R² Score (Higher = Better)",
                           coloraxis_showscale=False)
    st.plotly_chart(fig_comp, use_container_width=True)

    # ── Metrics Table ──
    col1, col2 = st.columns(2)

    with col1:
        section("RMSE Comparison")
        if "RMSE" in comp_df.columns:
            fig_rmse = px.bar(
                comp_df.sort_values("RMSE"), x="Model", y="RMSE",
                color="RMSE", color_continuous_scale="Reds_r",
                text=comp_df.sort_values("RMSE")["RMSE"].round(2),
            )
            fig_rmse.update_traces(textposition="outside")
            fig_rmse.update_layout(**PLOTLY_LAYOUT, title="RMSE (Lower = Better)",
                                   coloraxis_showscale=False)
            st.plotly_chart(fig_rmse, use_container_width=True)

    with col2:
        section("MAE Comparison")
        if "MAE" in comp_df.columns:
            fig_mae = px.bar(
                comp_df.sort_values("MAE"), x="Model", y="MAE",
                color="MAE", color_continuous_scale="Blues_r",
                text=comp_df.sort_values("MAE")["MAE"].round(2),
            )
            fig_mae.update_traces(textposition="outside")
            fig_mae.update_layout(**PLOTLY_LAYOUT, title="MAE (Lower = Better)",
                                  coloraxis_showscale=False)
            st.plotly_chart(fig_mae, use_container_width=True)

    # ── Feature Importance ──
    if imp_df is not None:
        section("Top 15 Feature Importances")
        top15 = imp_df.head(15).sort_values("Importance")
        fig_imp = px.bar(
            top15, x="Importance", y="Feature",
            orientation="h",
            color="Importance",
            color_continuous_scale="Purples",
            text=top15["Importance"].round(4),
        )
        fig_imp.update_traces(textposition="outside")
        fig_imp.update_layout(**PLOTLY_LAYOUT, title="Top 15 Feature Importances (Best Model)",
                              coloraxis_showscale=False)
        st.plotly_chart(fig_imp, use_container_width=True)

    # ── Full metrics table ──
    section("Full Metrics Table")
    styled = comp_df.style.background_gradient(subset=["R2"], cmap="Greens") \
                          .background_gradient(subset=["RMSE", "MAE"] if "RMSE" in comp_df.columns else [], cmap="Reds_r") \
                          .format(precision=4)
    st.dataframe(styled, use_container_width=True)

    # ── Download model comparison ──
    csv_bytes = comp_df.to_csv(index=False).encode()
    st.download_button("⬇️ Download Model Comparison CSV", csv_bytes, "model_comparison.csv", "text/csv")
