"""
config.py — All tunable parameters for the Insight Engine.
Load API keys from environment variables; never hardcode them here.
"""

import os

# =============================================================================
# LLM API
# =============================================================================
LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "openai")  # 'openai' | 'anthropic'
LLM_MODEL = os.environ.get("LLM_MODEL", "gpt-4o")  # override with LLM_MODEL env var
LLM_API_KEY = os.environ.get("OPENAI_API_KEY") or os.environ.get("ANTHROPIC_API_KEY")

# Sampling — higher temp for dry/witty voice
LLM_TEMPERATURE = 0.85
LLM_TOP_P = 0.95
LLM_MAX_TOKENS = 300  # ample for headline + 2-3 sentences per slide

# =============================================================================
# ANOMALY DETECTION
# =============================================================================
Z_THRESHOLD = 2.0  # |z| > 2.0 to flag anomaly (~outer 5%)
Z_MAX_SCORE = 4.0  # z-score at which anomaly_score = 1.0

# =============================================================================
# SURPRISE SCORE WEIGHTS (must sum to 1.0)
# =============================================================================
W_MAGNITUDE = 0.30
W_RELIABILITY = 0.20
W_PERSONAL_DELTA = 0.25
W_POPULATION_DELTA = 0.25

# =============================================================================
# MMR SELECTION
# =============================================================================
MMR_LAMBDA = 0.7  # quality vs diversity balance (1.0 = pure quality)
TARGET_SLIDES = 10

# =============================================================================
# NARRATIVE ORDERING
# =============================================================================
CLIMAX_SCORE_THRESHOLD = 0.75  # Tier 2 personality takes climax above this score

# =============================================================================
# EFFECT MAXIMA (for magnitude normalisation — from health science literature)
# =============================================================================
EFFECT_MAX = {
    "rhr_trend_bpm": 15.0,  # full sedentary-to-elite athlete RHR range
    "steps_z": 4.0,  # 4-sigma = 1-in-16,000 occurrence
    "sleep_hours": 3.0,  # exceeds full CDC recommended range width
    "correlation_r": 1.0,  # natural bound
    "streak_days": 30.0,  # practically maximal for sustained daily goals
    "activity_trend_pct": 0.50,  # 50% half-year change = practical ceiling
    "population_z": 3.0,  # 3-sigma population event scores 1.0
}

# =============================================================================
# QUALITY GATES (minimum conditions for available = True)
# =============================================================================
MIN_RHR_DAYS = 60  # days of RHR readings for trend insight
MIN_SLEEP_NIGHTS = 60  # confirmed nights for sleep stage insights
MIN_POP_DAYS = 180  # valid metric days for population comparison
MIN_STREAK_DAYS = 7  # consecutive days for streak insight
MIN_GRANGER_OBS = 90  # paired observations for Granger test
GRANGER_P_THRESH = 0.05  # Granger F-test significance threshold
CORR_P_THRESH = 0.10  # correlation test significance threshold

# =============================================================================
# PROPHET DECOMPOSITION
# =============================================================================
PROPHET_CHANGEPOINT_PRIOR = 0.05  # sparse prior — only detect real shifts
PROPHET_SEASONALITY_MODE = "additive"
