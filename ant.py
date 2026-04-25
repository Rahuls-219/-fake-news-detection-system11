"""
app.py
------
Streamlit frontend for the Fake News Detection System.

Run:
    streamlit run app.py
"""

from __future__ import annotations

import os
import time
import streamlit as st

from utils import predict_news, load_artifacts

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Fake News Detection System",
    page_icon="📰",
    layout="centered",
    initial_sidebar_state="collapsed",
)


# ---------------------------------------------------------------------------
# Theme (light / dark) — Streamlit-aware CSS
# ---------------------------------------------------------------------------

THEME_CSS = """
<style>
    /* ---------- Light defaults ---------- */
    :root {
        --bg: #ffffff;
        --text: #0e1117;
        --muted: #5b6473;
        --primary: #1f4e79;
        --card: #f7f9fc;
        --card-border: #e3e8ef;
        --fake: #d9534f;
        --real: #28a745;
        --bar-track: #e9ecf1;
    }

    /* ---------- Dark overrides ---------- */
    @media (prefers-color-scheme: dark) {
        :root {
            --bg: #0e1117;
            --text: #ffffff;
            --muted: #a8b0bd;
            --primary: #4ea3ff;
            --card: #1c1f26;
            --card-border: #2a2f3a;
            --bar-track: #262b35;
        }
    }

    /* Streamlit explicit dark theme */
    [data-theme="dark"], .stApp[data-theme="dark"] {
        --bg: #0e1117;
        --text: #ffffff;
        --muted: #a8b0bd;
        --primary: #4ea3ff;
        --card: #1c1f26;
        --card-border: #2a2f3a;
        --bar-track: #262b35;
    }

    .stApp { background: var(--bg); }

    .fnd-hero {
        text-align: center;
        padding: 1.25rem 0 1.5rem 0;
    }
    .fnd-hero h1 {
        color: var(--primary);
        font-size: 2.1rem;
        margin: 0 0 .35rem 0;
        font-weight: 700;
        letter-spacing: -.01em;
    }
    .fnd-hero p {
        color: var(--muted);
        margin: 0;
        font-size: 1rem;
    }

    .fnd-card {
        background: var(--card);
        border: 1px solid var(--card-border);
        border-radius: 14px;
        padding: 1.4rem 1.5rem;
        margin-top: 1rem;
        box-shadow: 0 4px 20px rgba(0,0,0,.04);
        transition: all .25s ease;
    }

    .fnd-label {
        display: inline-flex;
        align-items: center;
        gap: .55rem;
        font-size: 1.6rem;
        font-weight: 700;
        padding: .35rem .9rem;
        border-radius: 999px;
    }
    .fnd-label.fake { background: rgba(217,83,79,.12); color: var(--fake); }
    .fnd-label.real { background: rgba(40,167,69,.12); color: var(--real); }

    .fnd-conf-text {
        color: var(--text);
        font-size: 1.05rem;
        margin: .85rem 0 .35rem 0;
    }
    .fnd-conf-text b { color: var(--text); }

    .fnd-bar {
        width: 100%;
        height: 14px;
        background: var(--bar-track);
        border-radius: 999px;
        overflow: hidden;
        margin: .35rem 0 1rem 0;
    }
    .fnd-bar > div {
        height: 100%;
        border-radius: 999px;
        transition: width .6s cubic-bezier(.2,.8,.2,1);
    }
    .fnd-bar .fake { background: linear-gradient(90deg,#ff7a75,#d9534f); }
    .fnd-bar .real { background: linear-gradient(90deg,#5fd47e,#28a745); }

    .fnd-section-title {
        color: var(--muted);
        font-size: .8rem;
        text-transform: uppercase;
        letter-spacing: .08em;
        margin: .9rem 0 .4rem 0;
    }
    .fnd-keywords {
        display: flex; flex-wrap: wrap; gap: .4rem;
    }
    .fnd-chip {
        padding: .3rem .7rem;
        border-radius: 999px;
        background: rgba(31,78,121,.10);
        color: var(--primary);
        font-size: .85rem;
        font-weight: 600;
    }

    .fnd-insight {
        color: var(--text);
        line-height: 1.55;
        font-size: .98rem;
    }

    /* Buttons */
    .stButton > button {
        border-radius: 10px;
        font-weight: 600;
        padding: .55rem 1rem;
        border: 1px solid var(--card-border);
        transition: transform .08s ease, box-shadow .2s ease;
    }
    .stButton > button:hover { transform: translateY(-1px); }

    .fnd-footer {
        text-align: center;
        color: var(--muted);
        font-size: .8rem;
        margin-top: 2rem;
    }
</style>
"""

st.markdown(THEME_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------

if "input_text" not in st.session_state:
    st.session_state.input_text = ""
if "result" not in st.session_state:
    st.session_state.result = None

SAMPLE_FAKE = "Narendra Modi died in a tragic accident last night, sources confirm. Government secretly banning the internet nationwide starting tomorrow."
SAMPLE_REAL = "India launches new satellite mission to study the solar atmosphere. The government today announced a new education policy to improve school access."


def _set_sample(text: str) -> None:
    st.session_state.input_text = text
    st.session_state.result = None


def _reset() -> None:
    st.session_state.input_text = ""
    st.session_state.result = None


# ---------------------------------------------------------------------------
# Warm up model once (cached inside utils.load_artifacts)
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def _warmup():
    if not (os.path.exists("model.pkl") and os.path.exists("vectorizer.pkl")):
        return False
    load_artifacts()
    return True


model_ready = _warmup()


# ---------------------------------------------------------------------------
# Hero
# ---------------------------------------------------------------------------

st.markdown(
    """
    <div class="fnd-hero">
      <h1>📰 Fake News Detection System</h1>
      <p>Real-Time, Explainable News Verification</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if not model_ready:
    st.error(
        "Model not trained yet. Run `python train_model.py` once, "
        "then refresh this page."
    )
    st.stop()


# ---------------------------------------------------------------------------
# Input
# ---------------------------------------------------------------------------

st.text_area(
    "Paste a news headline or article",
    key="input_text",
    height=170,
    placeholder="e.g. Government secretly banning the internet nationwide starting tomorrow...",
)

c1, c2, c3, c4 = st.columns([1.2, 1.2, 1.2, 1])
with c1:
    if st.button("🧪 Try Sample Fake News", use_container_width=True):
        _set_sample(SAMPLE_FAKE)
        st.rerun()
with c2:
    if st.button("✅ Try Sample Real News", use_container_width=True):
        _set_sample(SAMPLE_REAL)
        st.rerun()
with c3:
    check = st.button("🔍 Check News", type="primary", use_container_width=True)
with c4:
    if st.button("✖ Clear", use_container_width=True):
        _reset()
        st.rerun()


# ---------------------------------------------------------------------------
# Predict
# ---------------------------------------------------------------------------

if check:
    text = st.session_state.input_text.strip()
    if not text:
        st.warning("Please enter some news text first.")
    else:
        with st.spinner("Analyzing news…"):
            t0 = time.time()
            st.session_state.result = predict_news(text)
            st.session_state.result["latency_ms"] = round((time.time() - t0) * 1000, 1)


# ---------------------------------------------------------------------------
# Output card
# ---------------------------------------------------------------------------

result = st.session_state.result
if result:
    is_fake = result["label"] == "FAKE"
    label_class = "fake" if is_fake else "real"
    icon = "🔴" if is_fake else "🟢"

    # Polarity per spec:
    # FAKE -> emphasize high fake confidence
    # REAL -> emphasize low fake probability  (i.e. high credibility)
    if is_fake:
        bar_pct = result["fake_confidence"]
        conf_line = (
            f"Fake confidence: <b>{result['fake_confidence']:.1f}%</b>"
        )
    else:
        bar_pct = result["credibility"]
        conf_line = (
            f"Fake probability: <b>{result['fake_confidence']:.1f}%</b> "
            f"&nbsp;·&nbsp; Credibility: <b>{result['credibility']:.1f}%</b>"
        )

    keywords_html = (
        "".join(f'<span class="fnd-chip">{k}</span>' for k in result["keywords"])
        or '<span class="fnd-chip" style="opacity:.6">no strong signals</span>'
    )

    st.markdown(
        f"""
        <div class="fnd-card">
            <span class="fnd-label {label_class}">{icon} {result['label']}</span>

            <div class="fnd-conf-text">{conf_line}</div>
            <div class="fnd-bar">
                <div class="{label_class}" style="width:{bar_pct:.1f}%"></div>
            </div>

            <div class="fnd-section-title">Key signals</div>
            <div class="fnd-keywords">{keywords_html}</div>

            <div class="fnd-section-title">Insight</div>
            <div class="fnd-insight">{result['insight']}</div>

            <div class="fnd-section-title">Performance</div>
            <div class="fnd-insight">Analyzed in {result['latency_ms']} ms</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown(
    '<div class="fnd-footer">Built with TF-IDF + Multinomial Naive Bayes · '
    'Offline · Explainable</div>',
    unsafe_allow_html=True,
)
