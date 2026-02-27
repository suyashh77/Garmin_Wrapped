# Garmin Wrapped 🏃‍♂️📊

> *Spotify Wrapped, but for your body.*

I've been wearing a Garmin since Black Friday 2022. Every year my friends post their Spotify Wrapped or Strava Year in Sport — Garmin gives me a step count bar chart. So I built my own.

**Garmin Wrapped** turns a year of raw health data into a 10-slide narrative story — dry wit, actual statistics, and zero filler motivational quotes.

---

## What It Does

Rather than showing you everything (a dashboard), it answers one question: **what are the most interesting things your data revealed this year?**

Every candidate insight passes two gates before reaching you:
1. **Data quality** — is there enough data to make this claim reliably?
2. **Surprise** — is this fact actually worth one of your 10 slides?

The pipeline then selects and orders the top insights into a Freytag dramatic arc: exposition → rising action → climax (usually the personality archetype) → denouement → outro.

---

## Features

- 📅 **Year picker** — select any year in your history; see coverage % before committing
- 🔍 **10 insight types** spanning 4 tiers (anomaly → personality → population → predictive)
- 🧠 **Prophet-based decomposition** — genuine anomaly detection, not just "low step day"
- 👤 **Personality archetypes** — Weekend Warrior, Steady Pacer, Cool Engine, etc.
- 🌍 **Population comparisons** — anchored in peer-reviewed epidemiological studies
- 🫁 **VO2 Max trend** — fitness category over time (average → excellent → elite)
- 🏆 **Best activity ever** — your longest/most impressive single workout
- 📊 **Activity type breakdown** — what kind of mover are you?
- 🤝 **Granger-gated cross-metric insights** — sleep × next-day activity, tested properly
- ✍️ **LLM-generated copy** — gpt-4o for climax slides, gpt-4o-mini for context slides
- 🎨 **Story UI** — fade-in animated cards, embedded charts, shareable outro

---

## Quick Start

### 1. Prerequisites

- Python 3.10+
- Your Garmin data in SQLite format (see [Data Setup](#data-setup))
- An OpenAI API key (optional — falls back to templates without it)

### 2. Install

```bash
git clone https://github.com/yourusername/garmin-wrapped
cd garmin-wrapped
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Configure

Create a `.env` file in the project root (never committed — see `.gitignore`):

```env
# Required
GARMIN_DB_PATH=data/db/Garmin Data Cleaned.db

# Optional — LLM narrative generation
LLM_PROVIDER=openai          # or: anthropic
LLM_API_KEY=sk-...
LLM_MODEL=gpt-4o             # overridden per-slide by tier
LLM_TEMPERATURE=0.75
LLM_TOP_P=0.95
LLM_MAX_TOKENS=600
```

### 4. Run

```bash
python run.py
```

Opens at `http://localhost:8501`.

---

## Data Setup

Garmin exports your full data history from [Garmin Connect → Data Management](https://www.garmin.com/en-US/account/datamanagement/). The export is a ZIP of `.fit` binary files.

### Option A — Use an existing SQLite database

Place your cleaned database at `data/db/Garmin Data Cleaned.db` or set `GARMIN_DB_PATH`.

The database must contain these tables: `wellness`, `sleep`, `activities`, `monitoring_hr`, `profile`.

### Option B — Parse raw FIT files

```bash
python src/etl/convert_all_garmin_data.py
```

This runs multiprocessing-parallelised FIT parsing (19 workers), handles schema evolution across old/new device firmware, and writes to SQLite. Processes 6,000+ files in minutes.

---

## Project Structure

```
garmin-wrapped/
├── run.py                        # Entry point — launches engine + Streamlit
├── app.py                        # Streamlit shim
├── requirements.txt
├── .env                          # (gitignored) API keys
├── garmin_wrapped_explained.md   # Full system explainer with citations
│
├── src/
│   ├── app/
│   │   └── wrapped_ui.py         # Story UI: cards, navigation, year picker
│   ├── engine/
│   │   ├── generate_wrapped.py   # Orchestrator: load → compute → order → render
│   │   ├── generate.py           # LLM generation layer
│   │   ├── insight.py            # Insight dataclass + scoring primitives
│   │   ├── ranker.py             # MMR selection algorithm
│   │   ├── tier1_anomaly.py      # Anomaly detection (Prophet residuals)
│   │   ├── tier1_seasonality.py  # Seasonality insights (from s(t))
│   │   ├── tier2_personality.py  # Archetype classification
│   │   ├── tier3_and_4.py        # Population comparisons + predictive
│   │   └── config.py             # LLM + path configuration
│   ├── etl/
│   │   └── convert_all_garmin_data.py   # FIT → SQLite ingestion
│   └── ingestion/
│       └── load_data.py          # DB queries → DataFrames
│
└── data/
    ├── db/                       # (gitignored) SQLite database
    └── raw/                      # (gitignored) FIT files
```

---

## The Statistics (for the curious)

| What | Method | Reference |
|------|--------|-----------|
| Anomaly detection | Prophet decomposition + z-score on residuals | Taylor & Letham (2018) |
| Cross-metric | First-differencing + Granger causality F-test | Granger (1969) |
| Insight ranking | Weighted geometric mean of M × R × D_p × D_pop | Silberschatz & Tuzhilin (1996) |
| Slide selection | Maximal Marginal Relevance (greedy, 0.7/0.3 split) | Carbonell & Goldstein (1998) |
| Narrative order | Freytag's dramatic arc (4-phase) | Bach et al. (2021) |
| HR norms | Age/gender-stratified population data | Reimers et al. (2018), ~3M participants |
| Sleep norms | AASM consensus clinical guidelines | Watson et al. (2015) |
| Step norms | Epidemiological normative data | Tudor-Locke et al. (2011) |

Full citations and methodology in [`garmin_wrapped_explained.md`](garmin_wrapped_explained.md).

---

## Without an API Key

All features work without an LLM key — insights fall back to auto-generated template copy. The statistical pipeline is unaffected.

---

## Limitations

- **Your data only** — this is not a multi-user app, it reads a single SQLite database
- **Personal data never leaves your machine** — the LLM receives only the computed statistics (numbers), not raw health records
- **Sleep staging** is directional only (~70% epoch accuracy vs clinical EEG)
- **VO2 Max** is Garmin's estimate, not a clinical measurement

---

## License

MIT. Built for personal use — please respect Garmin's terms of service when handling your exported data.
