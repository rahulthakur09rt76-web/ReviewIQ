"""
ReviewIQ – Streamlit Demo
streamlit_app/app.py

Usage:
    streamlit run streamlit_app/app.py

Requirements:
    pip install streamlit pandas numpy matplotlib

Dataset:
    Place Reviews.csv in the project root (or update DATA_PATH below).
    Kaggle: https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews
"""

import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from src.aspect_extraction import AspectExtractor

# ── Config ──────────────────────────────────────────────────────────────────
DATA_PATH = "data/Reviews.csv"   # adjust if your CSV lives elsewhere
SAMPLE_N  = 50_000               # rows to load (faster startup; set None for all)

# ── Page setup ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ReviewIQ",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Styling ───────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display&family=DM+Sans:wght@300;400;500;600&display=swap');

html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
h1, h2, h3 { font-family: 'DM Serif Display', serif; }

.hero { text-align:center; padding: 2rem 0 1rem; }
.hero h1 { font-size: 3rem; margin-bottom: .25rem; }
.hero p  { color: #64748b; font-size: 1.1rem; }

.metric-card {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 14px;
    padding: 1.2rem 1.5rem;
    text-align: center;
}
.metric-card .value { font-size: 2rem; font-weight: 700; }
.metric-card .label { color: #64748b; font-size: .85rem; margin-top: .2rem; }

.rec-box {
    border-radius: 12px;
    padding: 1rem 1.5rem;
    font-size: 1.05rem;
    font-weight: 600;
    margin: 1rem 0;
}
.rec-buy  { background: #dcfce7; border-left: 5px solid #22c55e; color: #15803d; }
.rec-mix  { background: #fef9c3; border-left: 5px solid #eab308; color: #854d0e; }
.rec-skip { background: #fee2e2; border-left: 5px solid #ef4444; color: #b91c1c; }

.pill {
    display: inline-block;
    padding: 3px 12px;
    border-radius: 99px;
    font-size: .8rem;
    margin: 3px;
}
.pill-pos { background:#bbf7d0; color:#14532d; }
.pill-neg { background:#fecaca; color:#7f1d1d; }
.pill-low { background:#e2e8f0; color:#475569; }

#MainMenu, footer, header { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ── Data loading ──────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_data(path: str, n: int | None) -> pd.DataFrame:
    df = pd.read_csv(path, nrows=n)
    df = df[['ProductId', 'UserId', 'Score', 'Summary', 'Text']].dropna()
    df['Text']      = df['Text'].astype(str)
    df['Summary']   = df['Summary'].astype(str)
    # Binary sentiment: 4-5 stars = positive (1), 1-2 stars = negative (0)
    df['Sentiment'] = (df['Score'] >= 4).astype(int)
    return df


@st.cache_resource(show_spinner=False)
def get_extractor() -> AspectExtractor:
    return AspectExtractor(model=None)   # swap in trained model here


# ── Helpers ───────────────────────────────────────────────────────────────────
def recommendation_html(rec_text: str) -> str:
    if "RECOMMENDED" in rec_text and "NOT" not in rec_text:
        css = "rec-buy"
    elif "MIXED" in rec_text:
        css = "rec-mix"
    else:
        css = "rec-skip"
    return f'<div class="rec-box {css}">{rec_text}</div>'


def aspect_pill(aspect: str, score: float | None) -> str:
    if score is None:
        return f'<span class="pill pill-low">{aspect}: n/a</span>'
    css = "pill-pos" if score >= 60 else "pill-neg"
    return f'<span class="pill {css}">{aspect}: {score:.0f}%</span>'


def plot_aspects(aspect_scores: dict, product_id: str) -> plt.Figure:
    data = {k: v for k, v in aspect_scores.items() if v is not None}
    if not data:
        return None

    fig, ax = plt.subplots(figsize=(7, 3.5))
    colors = ['#22c55e' if v >= 70 else '#f59e0b' if v >= 50 else '#ef4444'
              for v in data.values()]
    bars = ax.barh(list(data.keys()), list(data.values()),
                   color=colors, height=0.5, edgecolor='white')
    ax.set_xlim(0, 110)
    ax.set_xlabel('Positive sentiment %', fontsize=9)
    ax.axvline(70, color='#94a3b8', linestyle='--', linewidth=1, label='70% threshold')
    ax.set_title(f'Aspect Breakdown — {product_id}', fontweight='bold', fontsize=10)
    for bar, val in zip(bars, data.values()):
        ax.text(val + 1.5, bar.get_y() + bar.get_height() / 2,
                f'{val:.0f}%', va='center', fontsize=9, fontweight='600')
    legend_patches = [
        mpatches.Patch(color='#22c55e', label='Strong (≥70%)'),
        mpatches.Patch(color='#f59e0b', label='Mixed (50-70%)'),
        mpatches.Patch(color='#ef4444', label='Weak (<50%)'),
    ]
    ax.legend(handles=legend_patches, fontsize=8, loc='lower right')
    fig.patch.set_facecolor('#f8fafc')
    ax.set_facecolor('#f8fafc')
    ax.spines[['top', 'right']].set_visible(False)
    plt.tight_layout()
    return fig


def plot_overall(pos_pct: float, total: int) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(3.5, 3.5))
    ax.pie(
        [pos_pct, 100 - pos_pct],
        labels=['Positive', 'Negative'],
        colors=['#22c55e', '#ef4444'],
        autopct='%1.1f%%',
        startangle=90,
        wedgeprops={'edgecolor': 'white', 'linewidth': 2}
    )
    ax.set_title(f'Overall Sentiment\n({total} reviews)',
                 fontweight='bold', fontsize=10)
    fig.patch.set_facecolor('#f8fafc')
    plt.tight_layout()
    return fig


def sample_reviews(df: pd.DataFrame, product_id: str,
                   sentiment: int, n: int = 3) -> list[str]:
    subset = df[(df['ProductId'] == product_id) &
                (df['Sentiment'] == sentiment)]
    if subset.empty:
        return []
    return subset['Text'].sample(min(n, len(subset)),
                                 random_state=42).tolist()


# ── UI ────────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <h1>🔍 ReviewIQ</h1>
  <p>AI-Powered Review Intelligence · Understand any Amazon product in seconds</p>
</div>
""", unsafe_allow_html=True)

st.divider()

# ── Load data ─────────────────────────────────────────────────────────────────
try:
    with st.spinner("Loading dataset…"):
        df = load_data(DATA_PATH, SAMPLE_N)
    extractor = get_extractor()
except FileNotFoundError:
    st.error(
        f"**Dataset not found** at `{DATA_PATH}`. "
        "Download `Reviews.csv` from Kaggle and place it in the project root."
    )
    st.stop()

# ── Sidebar — dataset info ────────────────────────────────────────────────────
with st.sidebar:
    st.header("📊 Dataset Info")
    st.metric("Reviews loaded", f"{len(df):,}")
    st.metric("Unique products", f"{df['ProductId'].nunique():,}")
    pos_pct_global = (df['Sentiment'] == 1).mean() * 100
    st.metric("Overall positive", f"{pos_pct_global:.1f}%")
    st.divider()
    st.caption("Amazon Fine Food Reviews · Kaggle")

# ── Search bar ────────────────────────────────────────────────────────────────
col_input, col_btn = st.columns([5, 1])
with col_input:
    product_id = st.text_input(
        "Enter a Product ID",
        placeholder="e.g.  B001E4KFG0",
        label_visibility="collapsed"
    )
with col_btn:
    search = st.button("Analyze", use_container_width=True, type="primary")

# Quick-pick popular products
popular = df['ProductId'].value_counts().head(6).index.tolist()
st.caption("**Popular products to try:**")
cols = st.columns(6)
for i, pid in enumerate(popular):
    if cols[i].button(pid[:10], key=f"pop_{i}"):
        product_id = pid
        search = True

st.divider()

# ── Analysis ──────────────────────────────────────────────────────────────────
if search and product_id.strip():
    pid = product_id.strip()

    with st.spinner(f"Analyzing {pid}…"):
        result = extractor.analyze_product(pid, df)

    if result is None:
        st.error(f"Product **{pid}** not found in the dataset. Try one of the popular IDs above.")
    else:
        # ── Header row ──
        st.subheader(f"📦 {result['product_id']}")
        st.markdown(recommendation_html(result['recommendation']),
                    unsafe_allow_html=True)

        # ── Metrics ──
        m1, m2, m3, m4 = st.columns(4)
        m1.markdown(f"""<div class="metric-card">
            <div class="value">{result['total_reviews']}</div>
            <div class="label">Total Reviews</div></div>""",
            unsafe_allow_html=True)
        m2.markdown(f"""<div class="metric-card">
            <div class="value">{result['overall_positive']}%</div>
            <div class="label">Positive Sentiment</div></div>""",
            unsafe_allow_html=True)
        avg_score = df[df['ProductId'] == pid]['Score'].mean()
        m3.markdown(f"""<div class="metric-card">
            <div class="value">{"⭐" * round(avg_score)}</div>
            <div class="label">Avg Star Rating ({avg_score:.1f})</div></div>""",
            unsafe_allow_html=True)
        aspects_found = sum(1 for v in result['aspect_scores'].values() if v is not None)
        m4.markdown(f"""<div class="metric-card">
            <div class="value">{aspects_found}/4</div>
            <div class="label">Aspects Detected</div></div>""",
            unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Charts ──
        chart_col, pie_col = st.columns([2, 1])
        with chart_col:
            fig_bar = plot_aspects(result['aspect_scores'], pid)
            if fig_bar:
                st.pyplot(fig_bar, use_container_width=True)
            else:
                st.info("No aspect keywords detected in reviews.")
        with pie_col:
            fig_pie = plot_overall(result['overall_positive'],
                                   result['total_reviews'])
            st.pyplot(fig_pie, use_container_width=True)

        # ── Aspect pills ──
        pills_html = " ".join(
            aspect_pill(asp, score)
            for asp, score in result['aspect_scores'].items()
        )
        st.markdown(pills_html, unsafe_allow_html=True)

        st.divider()

        # ── Sample reviews ──
        praise_col, complaint_col = st.columns(2)

        with praise_col:
            st.markdown("**👍 Top Praises**")
            praises = sample_reviews(df, pid, sentiment=1)
            if praises:
                for r in praises:
                    st.success(r[:300] + ("…" if len(r) > 300 else ""))
            else:
                st.info("No positive reviews found.")

        with complaint_col:
            st.markdown("**👎 Top Complaints**")
            complaints = sample_reviews(df, pid, sentiment=0)
            if complaints:
                for r in complaints:
                    st.error(r[:300] + ("…" if len(r) > 300 else ""))
            else:
                st.info("No negative reviews found.")

        st.divider()

        # ── Raw data expander ──
        with st.expander("📄 View raw reviews for this product"):
            show_df = df[df['ProductId'] == pid][
                ['Score', 'Sentiment', 'Summary', 'Text']
            ].reset_index(drop=True)
            st.dataframe(show_df, use_container_width=True, height=300)

elif search and not product_id.strip():
    st.warning("Please enter a Product ID first.")

else:
    st.markdown("""
    <div style="text-align:center; color:#94a3b8; padding: 3rem 0;">
        <p style="font-size:1.2rem">Enter a Product ID above to get started</p>
        <p style="font-size:.9rem">or click one of the popular products to try it out</p>
    </div>
    """, unsafe_allow_html=True)
