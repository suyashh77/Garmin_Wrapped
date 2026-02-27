"""
Garmin Wrapped - Stories UI
Instagram-style vertical story viewer built in Streamlit.
"""

import os
import sys
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

# =============================================================================
# PAGE CONFIG - must be first Streamlit call
# =============================================================================

st.set_page_config(
    page_title="Garmin Wrapped",
    page_icon=":running:",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# =============================================================================
# CSS - Dark mode, neon accents, story layout
# =============================================================================

st.markdown(
    """
<style>
/* Base theme and layout */
.stApp {
    background-color: #0a0a0f;
    color: #ffffff;
    font-family: 'Inter', 'SF Pro Display', -apple-system, sans-serif;
}

/* Hide Streamlit chrome */
#MainMenu, footer, header { visibility: hidden; }
.block-container { 
    padding: 0 !important; 
    max-width: 480px; 
    margin: 0 auto; 
}

/* Fade-in animation */
@keyframes fadeInUp {
    from { opacity: 0; transform: translateY(16px); }
    to   { opacity: 1; transform: translateY(0); }
}

/* Story card container */
.story-card {
    min-height: 85vh;
    display: flex;
    flex-direction: column;
    justify-content: center;
    align-items: center;
    text-align: center;
    padding: 2rem 1.5rem;
    background: linear-gradient(135deg, #0d0d1a 0%, #1a0d2e 100%);
    border-radius: 20px;
    margin: 1rem 0.5rem;
    border: 1px solid rgba(255,255,255,0.08);
    position: relative;
    overflow: hidden;
    animation: fadeInUp 0.35s ease both;
}

/* Animated gradient border */
.story-card::before {
    content: '';
    position: absolute;
    inset: 0;
    border-radius: 20px;
    padding: 1px;
    background: linear-gradient(135deg, #00d4aa33, #ff00cc33, #00d4aa33);
    -webkit-mask: linear-gradient(#fff 0 0) content-box, linear-gradient(#fff 0 0);
    mask-composite: exclude;
}

/* Typography */
.headline {
    font-size: clamp(3rem, 12vw, 5rem);
    font-weight: 900;
    letter-spacing: -2px;
    line-height: 1;
    background: linear-gradient(135deg, #00d4aa, #ffffff);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 0.5rem;
}

.personality-headline {
    font-size: clamp(2rem, 8vw, 3.5rem);
    font-weight: 900;
    letter-spacing: -1px;
    margin-bottom: 0.5rem;
}

.subtext {
    font-size: 1.05rem;
    color: rgba(255,255,255,0.75);
    line-height: 1.6;
    max-width: 360px;
    margin: 0 auto 1.5rem auto;
}

.slide-emoji {
    font-size: 3rem;
    margin-bottom: 1rem;
    display: block;
}

/* Progress indicators */
.progress-container {
    display: flex;
    gap: 4px;
    padding: 1rem 1rem 0.5rem;
    max-width: 480px;
    margin: 0 auto;
}

.progress-dot {
    flex: 1;
    height: 3px;
    border-radius: 3px;
    background: rgba(255,255,255,0.15);
}

.progress-dot.active {
    background: linear-gradient(90deg, #00d4aa, #ff00cc);
}

.progress-dot.done {
    background: rgba(255,255,255,0.4);
}

.slide-counter {
    text-align: center;
    color: rgba(255,255,255,0.3);
    font-size: 0.75rem;
    letter-spacing: 2px;
    padding: 0.25rem 0;
}

/* Navigation */
.nav-button {
    background: rgba(255,255,255,0.05) !important;
    border: 1px solid rgba(255,255,255,0.1) !important;
    color: white !important;
    border-radius: 50px !important;
    padding: 0.5rem 1.5rem !important;
    font-size: 0.9rem !important;
    cursor: pointer !important;
    transition: all 0.2s;
}

/* Badges and labels */
.tier-badge {
    position: absolute;
    top: 1rem;
    right: 1rem;
    background: rgba(255,255,255,0.08);
    border-radius: 20px;
    padding: 0.2rem 0.6rem;
    font-size: 0.65rem;
    letter-spacing: 1px;
    color: rgba(255,255,255,0.4);
    text-transform: uppercase;
}

/* Stats display */
.stat-pair {
    display: flex;
    gap: 2rem;
    justify-content: center;
    margin: 1rem 0;
}

.stat-item {
    text-align: center;
}

.stat-value {
    font-size: 1.8rem;
    font-weight: 800;
    color: #00d4aa;
}

.stat-label {
    font-size: 0.75rem;
    color: rgba(255,255,255,0.45);
    text-transform: uppercase;
    letter-spacing: 1px;
}

/* Visual elements */
.neon-divider {
    width: 60px;
    height: 2px;
    background: linear-gradient(90deg, #00d4aa, #ff00cc);
    margin: 1.2rem auto;
    border-radius: 1px;
}

/* Intro tile grid */
.intro-tiles {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 0.75rem;
    margin: 1rem 0 1.5rem;
    width: 100%;
}

.intro-tile {
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 12px;
    padding: 0.7rem 0.4rem;
    text-align: center;
}

.intro-tile-value {
    font-size: 1.4rem;
    font-weight: 800;
    color: #00d4aa;
    line-height: 1.1;
}

.intro-tile-label {
    font-size: 0.65rem;
    color: rgba(255,255,255,0.4);
    text-transform: uppercase;
    letter-spacing: 0.8px;
    margin-top: 0.2rem;
}
</style>
""",
    unsafe_allow_html=True,
)


# =============================================================================
# LOAD DATA
# =============================================================================


@st.cache_data
def load_year_coverage(db_path: str) -> list:
    """Cache per-year coverage stats for the year picker."""
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    from src.engine.generate_wrapped import get_year_coverage
    return get_year_coverage(db_path=db_path)


@st.cache_data
def load_wrapped(db_path: str, target_year: int | None) -> dict:
    """Load and cache wrapped data for a specific year (or all-time)."""
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    from src.engine.generate_wrapped import generate_wrapped
    return generate_wrapped(db_path=db_path, target_year=target_year)


def get_db_path() -> str:
    """Get DB path from environment or use default."""
    env_path = os.environ.get("GARMIN_DB_PATH")
    if env_path:
        return env_path

    file_path = Path(__file__).resolve()
    candidates = [
        file_path.parents[3]
        / "data"
        / "db"
        / "Garmin Data Cleaned.db",  # Garmin_Data/data/db
        file_path.parents[2]
        / "data"
        / "db"
        / "Garmin Data Cleaned.db",  # integrate/data/db
        Path.cwd() / "data" / "db" / "Garmin Data Cleaned.db",
    ]

    for candidate in candidates:
        if candidate.exists():
            return str(candidate)

    return str(candidates[0])


# =============================================================================
# SESSION STATE
# =============================================================================

if "current_slide" not in st.session_state:
    st.session_state.current_slide = 0
if "wrapped" not in st.session_state:
    st.session_state.wrapped = None
if "selected_year" not in st.session_state:
    st.session_state.selected_year = None  # None until the user picks
if "year_confirmed" not in st.session_state:
    st.session_state.year_confirmed = False


# =============================================================================
# CHART BUILDERS
# =============================================================================

CHART_STYLE = {
    "paper_bgcolor": "rgba(0,0,0,0)",
    "plot_bgcolor": "rgba(0,0,0,0)",
    "font_color": "rgba(255,255,255,0.6)",
    "height": 220,
}


def make_line_chart(dates, values, label, target=None, color="#00d4aa"):
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=values,
            mode="lines+markers",
            line=dict(color=color, width=2.5, shape="spline"),
            marker=dict(size=4, color=color),
            fill="tozeroy",
            fillcolor=f"{color}18",
            name=label,
            showlegend=False,
        )
    )
    if target is not None:
        fig.add_hline(
            y=target,
            line_dash="dash",
            line_color="#ff00cc",
            annotation_text=f"Target: {target}",
            annotation_font_color="#ff00cc",
        )
    fig.update_layout(
        paper_bgcolor=CHART_STYLE["paper_bgcolor"],
        plot_bgcolor=CHART_STYLE["plot_bgcolor"],
        height=CHART_STYLE["height"],
        margin=dict(l=20, r=20, t=10, b=30),
        xaxis=dict(
            showgrid=False, tickfont_color="rgba(255,255,255,0.35)", tickfont_size=10
        ),
        yaxis=dict(
            showgrid=True,
            gridcolor="rgba(255,255,255,0.06)",
            tickfont_color="rgba(255,255,255,0.35)",
            tickfont_size=10,
        ),
        font_color=CHART_STYLE["font_color"],
    )
    return fig


def make_bar_chart(dates, values, label, color="#00d4aa"):
    max_value = max(values) if values else 0
    colors = [
        f"rgba(0,212,170,{0.5 + 0.5 * (v / max_value if max_value > 0 else 0)})"
        for v in values
    ]
    fig = go.Figure(
        go.Bar(
            x=dates,
            y=values,
            marker_color=colors,
            showlegend=False,
        )
    )
    fig.update_layout(
        paper_bgcolor=CHART_STYLE["paper_bgcolor"],
        plot_bgcolor=CHART_STYLE["plot_bgcolor"],
        height=CHART_STYLE["height"],
        margin=dict(l=20, r=20, t=10, b=30),
        xaxis=dict(
            showgrid=False, tickfont_color="rgba(255,255,255,0.35)", tickfont_size=9
        ),
        yaxis=dict(
            showgrid=True,
            gridcolor="rgba(255,255,255,0.06)",
            tickfont_color="rgba(255,255,255,0.35)",
            tickfont_size=10,
        ),
    )
    return fig


def make_scatter_chart(x, y, threshold=None):
    fig = go.Figure()
    colors = ["#00d4aa" if xi >= (threshold or 0) else "#ff6b9d" for xi in x]
    fig.add_trace(
        go.Scatter(
            x=x,
            y=y,
            mode="markers",
            marker=dict(size=5, color=colors, opacity=0.7),
            showlegend=False,
        )
    )
    if threshold:
        fig.add_vline(x=threshold, line_dash="dash", line_color="rgba(255,255,255,0.3)")
    # Trendline
    if len(x) > 5:
        try:
            from src.engine.stats_utils import linregress

            regression = linregress(x, y)
            x_arr = sorted(x)
            y_arr = [regression.slope * xi + regression.intercept for xi in x_arr]
            fig.add_trace(
                go.Scatter(
                    x=x_arr,
                    y=y_arr,
                    mode="lines",
                    line=dict(color="#ff00cc", width=2, dash="dot"),
                    showlegend=False,
                )
            )
        except Exception:
            pass
    fig.update_layout(
        paper_bgcolor=CHART_STYLE["paper_bgcolor"],
        plot_bgcolor=CHART_STYLE["plot_bgcolor"],
        height=200,
        margin=dict(l=20, r=20, t=10, b=30),
        xaxis=dict(
            showgrid=False,
            tickfont_color="rgba(255,255,255,0.35)",
            tickfont_size=10,
            title_text="Sleep (hrs)",
            title_font_color="rgba(255,255,255,0.4)",
        ),
        yaxis=dict(
            showgrid=True,
            gridcolor="rgba(255,255,255,0.06)",
            tickfont_color="rgba(255,255,255,0.35)",
            tickfont_size=10,
            title_text="Steps",
            title_font_color="rgba(255,255,255,0.4)",
        ),
    )
    return fig


# =============================================================================
# SLIDE RENDERERS
# =============================================================================


def render_intro(slide: dict):
    data = slide.get("data", {}) or {}
    ctx  = slide.get("context", {}) or {}

    days_tracked    = ctx.get("days_tracked", data.get("days_tracked", 0))
    coverage_pct    = ctx.get("coverage_pct", 0)
    total_acts      = ctx.get("total_activities", 0)
    avg_steps       = ctx.get("avg_steps", 0)
    avg_rhr         = ctx.get("avg_rhr")
    avg_sleep       = ctx.get("avg_sleep")
    total_calories  = ctx.get("total_calories", 0)

    title = slide.get("title", slide.get("headline", "Your Health, Unwrapped."))
    body  = slide.get("body",  slide.get("subtext", ""))

    # Build tile rows — always show days + coverage, then up to 4 stats
    tiles = [
        (f"{days_tracked:,}",          "Days tracked"),
        (f"{coverage_pct}%",           "Coverage"),
    ]
    if total_acts:
        tiles.append((f"{total_acts:,}", "Activities"))
    if avg_steps:
        tiles.append((f"{int(avg_steps):,}", "Avg steps/day"))
    if avg_rhr:
        tiles.append((f"{avg_rhr}", "Resting HR (bpm)"))
    if avg_sleep:
        tiles.append((f"{avg_sleep}h", "Avg sleep"))

    tiles_html = "".join(
        f"""<div class="intro-tile">
              <div class="intro-tile-value">{v}</div>
              <div class="intro-tile-label">{l}</div>
            </div>"""
        for v, l in tiles[:6]
    )

    st.markdown(
        f"""
    <div class="story-card">
        <div class="headline" style="font-size:clamp(1.8rem,7vw,2.8rem);">{title}</div>
        <div class="neon-divider"></div>
        <div class="intro-tiles">{tiles_html}</div>
        <div class="subtext" style="font-size:0.9rem; margin-top:0.5rem;">{body}</div>
    </div>
    """,
        unsafe_allow_html=True,
    )



def render_stat(slide: dict):
    tier_labels = {0: "", 1: "HIGHLIGHT", 2: "YOUR TYPE", 3: "VS WORLD", 4: "FUTURE"}
    tier_label = tier_labels.get(slide.get("tier", 0), "")

    st.markdown(
        f"""
    <div class="story-card">
        <div class="tier-badge">{tier_label}</div>
        <div class="headline">{slide.get('title', slide.get('headline', ''))}</div>
        <div class="neon-divider"></div>
        <div class="subtext">{slide.get('body', slide.get('subtext', ''))}</div>
    </div>
    """,
        unsafe_allow_html=True,
    )


def render_stat_with_chart(slide: dict):
    data = slide.get("data", {})
    chart_type = data.get("chart_type", "line")

    tier_labels = {1: "HIGHLIGHT", 2: "YOUR TYPE", 3: "VS WORLD", 4: "FUTURE"}
    tier_label = tier_labels.get(slide.get("tier", 1), "INSIGHT")

    st.markdown(
        f"""
    <div class="story-card">
        <div class="tier-badge">{tier_label}</div>
        <div class="headline">{slide.get('title', slide.get('headline', ''))}</div>
        <div class="neon-divider"></div>
        <div class="subtext">{slide.get('body', slide.get('subtext', ''))}</div>
    </div>
    """,
        unsafe_allow_html=True,
    )

    # Chart rendered immediately below the card (visually grouped)
    with st.container():
        try:
            if chart_type in ("line", "line_with_target"):
                target = (
                    data.get("chart_target") if chart_type == "line_with_target" else None
                )
                fig = make_line_chart(
                    data["chart_dates"],
                    data["chart_values"],
                    data.get("chart_label", ""),
                    target=target,
                )
                st.plotly_chart(
                    fig, use_container_width=True, config={"displayModeBar": False}
                )
            elif chart_type == "bar":
                # Support chart_labels override (e.g. activity type names)
                dates = data.get("chart_labels") or data.get("chart_dates", [])
                fig = make_bar_chart(
                    dates, data["chart_values"], data.get("chart_label", "")
                )
                st.plotly_chart(
                    fig, use_container_width=True, config={"displayModeBar": False}
                )
        except Exception as e:
            st.caption(f"Chart unavailable: {e}")



def render_personality(slide: dict):
    data = slide.get("data", {})
    color = data.get("color", "#00d4aa")
    icon = data.get("icon", "")

    st.markdown(
        f"""
    <div class="story-card" style="background: linear-gradient(135deg, #0d0d1a 0%, {color}22 100%);">
        <div class="tier-badge">YOUR TYPE</div>
        <div class="personality-headline" style="color: {color};">{slide.get('title', slide.get('headline', ''))}</div>
        <div class="neon-divider" style="background: linear-gradient(90deg, {color}, #ff00cc);"></div>
        <div class="subtext">{slide.get('body', slide.get('subtext', ''))}</div>
    </div>
    """,
        unsafe_allow_html=True,
    )


def render_comparison(slide: dict):
    data = slide.get("data", {})

    st.markdown(
        f"""
    <div class="story-card">
        <div class="tier-badge">VS WORLD</div>
        <div class="headline">{slide.get('title', slide.get('headline', ''))}</div>
        <div class="neon-divider"></div>
        <div class="subtext">{slide.get('body', slide.get('subtext', ''))}</div>
    </div>
    """,
        unsafe_allow_html=True,
    )

    # Show chart if available
    data = slide.get("data", {})
    if data.get("chart_type") in ("line", "line_with_target", "bar"):
        try:
            target = data.get("chart_target")
            if data["chart_type"] in ("line", "line_with_target"):
                fig = make_line_chart(
                    data["chart_dates"],
                    data["chart_values"],
                    data.get("chart_label", ""),
                    target=target,
                )
            else:
                fig = make_bar_chart(
                    data["chart_dates"],
                    data["chart_values"],
                    data.get("chart_label", ""),
                )
            st.plotly_chart(
                fig, use_container_width=True, config={"displayModeBar": False}
            )
        except Exception:
            pass


def render_prediction(slide: dict):
    data = slide.get("data", {})

    st.markdown(
        f"""
    <div class="story-card" style="background: linear-gradient(135deg, #0d0d1a 0%, #1a1a2e 100%);">
        <div class="tier-badge">WHAT IF</div>
        <div class="headline">{slide.get('title', slide.get('headline', ''))}</div>
        <div class="neon-divider" style="background: linear-gradient(90deg, #ff00cc, #00d4aa);"></div>
        <div class="subtext">{slide.get('body', slide.get('subtext', ''))}</div>
    </div>
    """,
        unsafe_allow_html=True,
    )

    # Regression chart if available
    if (
        data.get("chart_type") == "regression"
        and data.get("chart_x")
        and data.get("chart_y")
    ):
        try:
            fig = make_scatter_chart(data["chart_x"], data["chart_y"])
            st.plotly_chart(
                fig, use_container_width=True, config={"displayModeBar": False}
            )
        except Exception:
            pass


def render_outro(slide: dict):
    data = slide.get("data", {})
    summary = slide.get("context", {})

    # Build shareable text from key stats
    avg_steps = summary.get("avg_steps", data.get("avg_steps", 0))
    slide_count = summary.get("slide_count", 0)
    share_text = (
        f"My Garmin Wrapped:\n"
        f"• {int(avg_steps):,} avg steps/day\n"
        f"• {slide_count} insights discovered\n"
        f"Built with Garmin Data Wrapped"
    )

    st.markdown(
        f"""
    <div class="story-card" style="background: linear-gradient(135deg, #0d0d1a 0%, #0d1f1a 100%);">
        <div class="headline" style="font-size: 2.5rem;">{slide.get('title', slide.get('headline', ''))}</div>
        <div class="neon-divider"></div>
        <div class="subtext">{slide.get('body', slide.get('subtext', ''))}</div>
        <div style="margin-top: 2rem; color: rgba(255,255,255,0.25); font-size: 0.75rem; letter-spacing: 2px;">
            GARMIN WRAPPED
        </div>
    </div>
    """,
        unsafe_allow_html=True,
    )

    # Share button
    st.text_area(
        "📋 Copy your summary",
        value=share_text,
        height=100,
        key="share_text_area",
        label_visibility="visible",
    )



# Dispatch table — maps card_type to renderer
RENDERERS = {
    "intro": render_intro,
    "stat": render_stat,
    "stat_with_chart": render_stat_with_chart,
    "personality": render_personality,
    "comparison": render_comparison,
    "prediction": render_prediction,
    "outro": render_outro,
}


# =============================================================================
# MAIN APP
# =============================================================================


def render_year_picker(db_path: str):
    """Full-screen year-picker shown before the story begins."""
    st.markdown(
        """
    <div style="text-align:center; padding: 3rem 1rem 1rem;">
        <div style="font-size:3rem; font-weight:900; background:linear-gradient(135deg,#00d4aa,#ff00cc);
                    -webkit-background-clip:text; -webkit-text-fill-color:transparent;
                    background-clip:text; letter-spacing:-2px;">
            Garmin Wrapped
        </div>
        <div style="color:rgba(255,255,255,0.5); font-size:1rem; margin-top:0.5rem;">
            Choose a year to unwrap your health story.
        </div>
    </div>
    """,
        unsafe_allow_html=True,
    )

    with st.spinner("Loading your data history..."):
        try:
            years_data = load_year_coverage(db_path)
        except Exception as e:
            st.error(f"Could not load data: {e}")
            return

    if not years_data:
        st.warning("No data found. Check your DB path.")
        return

    st.markdown("<div style='height:1.5rem'></div>", unsafe_allow_html=True)

    # Cards for each year
    for yr in years_data:
        year = yr["year"]
        days = yr["days"]
        pct = yr["coverage_pct"]
        avg_steps = yr["avg_steps"]
        avg_rhr = yr["avg_rhr"]
        avg_sleep = yr["avg_sleep"]

        # Coverage bar width
        bar_w = min(int(pct), 100)
        bar_color = "#00d4aa" if pct >= 80 else ("#ffd166" if pct >= 40 else "#ff6b6b")

        stat_html = f"<span style='color:#00d4aa'>{avg_steps:,} steps/day</span>"
        if avg_rhr:
            stat_html += f" &nbsp;·&nbsp; <span style='color:#ff6b9d'>{avg_rhr} bpm RHR</span>"
        if avg_sleep:
            stat_html += f" &nbsp;·&nbsp; <span style='color:#9b59b6'>{avg_sleep}h sleep</span>"

        st.markdown(
            f"""
        <div style="background:linear-gradient(135deg,#0d0d1a,#1a0d2e); border:1px solid rgba(255,255,255,0.08);
                    border-radius:16px; padding:1.2rem 1.5rem; margin:0.5rem 0; position:relative;">
            <div style="font-size:2rem; font-weight:900; color:#fff; letter-spacing:-1px;">{year}</div>
            <div style="font-size:0.85rem; color:rgba(255,255,255,0.5); margin:0.2rem 0;">
                {days} days tracked &nbsp;·&nbsp;
                <span style='color:{bar_color};font-weight:700;'>{pct}% of the year</span>
            </div>
            <div style="background:rgba(255,255,255,0.07); border-radius:4px; height:4px; margin:0.6rem 0;">
                <div style="width:{bar_w}%; background:{bar_color}; height:4px; border-radius:4px;"></div>
            </div>
            <div style="font-size:0.8rem; margin-top:0.3rem;">{stat_html}</div>
        </div>
        """,
            unsafe_allow_html=True,
        )

        if st.button(
            f"Unwrap {year} →",
            key=f"year_{year}",
            use_container_width=True,
        ):
            st.session_state.selected_year = year
            st.session_state.year_confirmed = True
            st.session_state.current_slide = 0
            st.session_state.wrapped = None
            st.rerun()

        st.markdown("<div style='height:0.3rem'></div>", unsafe_allow_html=True)

    # All-time option
    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
    if st.button("📊 Show All-Time Insights", use_container_width=True):
        st.session_state.selected_year = None
        st.session_state.year_confirmed = True
        st.session_state.current_slide = 0
        st.session_state.wrapped = None
        st.rerun()


def main():
    db_path = get_db_path()

    # Initialize session state variables if they don't exist
    if "year_confirmed" not in st.session_state:
        st.session_state.year_confirmed = False
    if "selected_year" not in st.session_state:
        st.session_state.selected_year = None
    if "current_slide" not in st.session_state:
        st.session_state.current_slide = 0
    if "wrapped" not in st.session_state:
        st.session_state.wrapped = None

    # ── Year picker screen ────────────────────────────────────────────────────
    if not st.session_state.year_confirmed:
        render_year_picker(db_path)
        return

    # ── Load insights for selected year ──────────────────────────────────────
    if st.session_state.wrapped is None:
        year_label = st.session_state.selected_year or "All-Time"
        with st.spinner(f"Analyzing {year_label}..."):
            try:
                st.session_state.wrapped = load_wrapped(
                    db_path, st.session_state.selected_year
                )
            except Exception as e:
                st.error(f"Failed to load data: {e}")
                st.info(f"Expected DB at: {db_path}")
                if st.button("← Pick a Different Year"):
                    st.session_state.year_confirmed = False
                    st.rerun()
                st.stop()

    wrapped = st.session_state.wrapped
    slides = wrapped.get("slides", [])
    total = len(slides)
    current = st.session_state.current_slide

    if total == 0:
        st.error("No slides generated. Check your data.")
        return

    current = max(0, min(current, total - 1))
    st.session_state.current_slide = current

    # ── Progress bar ──────────────────────────────────────────────────────────
    progress_html = '<div class="progress-container">'
    for i in range(total):
        if i < current:
            cls = "progress-dot done"
        elif i == current:
            cls = "progress-dot active"
        else:
            cls = "progress-dot"
        progress_html += f'<div class="{cls}"></div>'
    progress_html += "</div>"

    st.markdown(progress_html, unsafe_allow_html=True)
    st.markdown(
        f'<div class="slide-counter">{current + 1} / {total}</div>',
        unsafe_allow_html=True,
    )

    # Render current slide
    slide = slides[current]
    card_type = slide.get("card_type", "stat")
    renderer = RENDERERS.get(card_type, render_stat)
    renderer(slide)

    # Navigation
    col1, col2, col3 = st.columns([1, 1, 1])

    with col1:
        if current > 0:
            if st.button("← Prev", use_container_width=True):
                st.session_state.current_slide -= 1
                st.rerun()

    with col2:
        if st.button("↩ Restart", use_container_width=True):
            st.session_state.current_slide = 0
            st.rerun()

    with col3:
        if current < total - 1:
            if st.button("Next →", use_container_width=True):
                st.session_state.current_slide += 1
                st.rerun()

    # Sidebar
    with st.sidebar:
        year_label = st.session_state.selected_year or "All-Time"
        st.markdown(f"### {year_label} Stats")
        summary = wrapped.get("user_summary", {})

        st.metric("Total Steps", f"{summary.get('total_steps', 0):,}")
        st.metric("Days Tracked", f"{summary.get('days_tracked', 0):,}")
        st.metric("Avg Daily Steps", f"{summary.get('avg_daily_steps', 0):,.0f}")
        st.metric("Avg Sleep", f"{summary.get('avg_sleep_hrs', 0):.1f}h")
        st.metric("Avg Resting HR", f"{summary.get('avg_rhr', 0):.0f} bpm")

        st.divider()
        st.markdown(
            f"**{wrapped.get('available_insights_count', 0)}** insights computed"
        )

        if st.button("← Change Year"):
            st.session_state.year_confirmed = False
            st.session_state.wrapped = None
            st.session_state.current_slide = 0
            st.rerun()

        if st.button("Refresh Data"):
            st.cache_data.clear()
            st.session_state.wrapped = None
            st.session_state.current_slide = 0
            st.rerun()


if __name__ == "__main__":
    main()
