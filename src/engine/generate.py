"""
generate.py — Layer 5 (narrative ordering) + Layer 6 (LLM generation).

Narrative ordering: Freytag four-phase dramatic arc.
LLM generation:     One API call PER SLIDE — dry, witty, Spotify Wrapped style.
                    Model: gpt-4o-mini (configurable via LLM_MODEL env var).
Post-gen verify:    Every number in generated text must appear in the payload +-1%.
Fallback:           After two failed attempts per slide, use template strings.
"""

from __future__ import annotations

import json
import re
import math
from typing import Any, Optional


from .insight import Insight
from .config import (
    LLM_PROVIDER,
    LLM_MODEL,
    LLM_API_KEY,
    LLM_TEMPERATURE,
    LLM_TOP_P,
    LLM_MAX_TOKENS,
    CLIMAX_SCORE_THRESHOLD,
)

# =============================================================================
# NARRATIVE ORDERING (Layer 5)
# =============================================================================


def _get_phase(slide_num: int) -> str:
    if slide_num == 1:
        return "exposition"
    elif 2 <= slide_num <= 4:
        return "rising_action"
    elif slide_num == 5:
        return "climax"
    elif 6 <= slide_num <= 9:
        return "denouement"
    else:
        return "outro"


def order_insights(
    selected: list[Insight],
    intro: Insight,
    outro: Insight,
) -> list[Insight]:
    """
    Arrange selected insights + structural cards into Freytag arc:
        Slide 1    : Exposition    — intro card
        Slides 2-4 : Rising Action — Tier 1 anomalies in ascending surprise order
        Slide 5    : Climax        — best personality or highest anomaly
        Slides 6-9 : Denouement   — Tier 3 comparisons, Tier 4 predictions
        Slide 10   : Outro        — closing card
    """
    tier1 = sorted(
        [f for f in selected if f.tier == 1],
        key=lambda f: f.surprise_score,  # ascending — builds tension
    )
    tier2 = [f for f in selected if f.tier == 2]
    tier3 = [f for f in selected if f.tier == 3]
    tier4 = [f for f in selected if f.tier == 4]

    best_t2 = max(tier2, key=lambda f: f.surprise_score) if tier2 else None

    if best_t2 and best_t2.surprise_score >= CLIMAX_SCORE_THRESHOLD:
        climax = best_t2
        tier2_rem = [f for f in tier2 if f is not climax]
        peak_t1 = tier1[-1] if tier1 else None
        rising = tier1[:-1] if tier1 else []
    else:
        climax = tier1[-1] if tier1 else (best_t2 or (tier3[0] if tier3 else intro))
        rising = tier1[:-1] if tier1 else []
        tier2_rem = tier2
        peak_t1 = None

    sequence: list[Insight] = []
    sequence += rising
    if peak_t1 and peak_t1 is not climax:
        sequence.append(peak_t1)
    sequence.append(climax)
    sequence += tier2_rem
    sequence += tier3
    sequence += tier4

    slides = [intro] + sequence[:8] + [outro]

    for i, slide in enumerate(slides, start=1):
        slide.slide_number = i
        slide.narrative_phase = _get_phase(i)

    return slides


# =============================================================================
# LLM GENERATION (Layer 6)
# =============================================================================

# ── System prompt ─────────────────────────────────────────────────────────────
_SYSTEM_PROMPT = """\
You are the voice behind a person's annual health recap — think Spotify Wrapped, but for their body.

YOUR VOICE
- Dry, witty, and self-aware. Like a friend who is also a statistician.
- Second person ("you", "your") always.
- Short punch first, context second. Never start with "In" or "This year".
- Observational, not cheerleader-y. You notice things; you don't hype.
- OK to be slightly sarcastic at extreme numbers (e.g. "48K steps in one day. On purpose?").
- Scale the drama to the surprise_score: 0.0 = deadpan, 1.0 = actually impressed.

COPY STRUCTURE
- HEADLINE: 4-8 words. The punchy summary — a number, a contrast, or a wry observation.
  Examples: "48,376 steps. On a Sunday." / "Your heart slowed down." / "195 bpm. For fun, apparently."
- BODY: 2-3 sentences. Give the insight, give the context, land a wry kicker.
  Do NOT pad with filler like "This is impressive!" or "Keep it up!".
  The last sentence should have a dry twist or observation, not motivation.

EPISTEMIC RULES (non-negotiable)
1. Every number you write MUST appear verbatim in the JSON payload I give you.
   Do NOT invent, round differently, or extrapolate any statistic.
2. For slides where causal_language_prohibited is true:
   - PROHIBITED: "X causes Y", "because of X, Y happened", "X led to Y"
   - REQUIRED:  "in your data, X is followed by Y", "X is associated with Y"

OUTPUT FORMAT — return ONLY valid JSON, nothing else:
{"headline": "...", "body": "..."}
"""


# ── Model routing by tier ─────────────────────────────────────────────────────
def _model_for_slide(slide: Insight) -> str:
    """Use full gpt-4o for high-surprise T1/T2 slides; mini for context/prediction."""
    try:
        import openai as _oai  # noqa: check import only
    except ImportError:
        return LLM_MODEL
    if slide.tier in (1, 2) or slide.surprise_score >= 0.6:
        return "gpt-4o"
    return "gpt-4o-mini"



# ── Per-slide user prompt builder ─────────────────────────────────────────────
_PHASE_HINT = {
    "exposition": "This is the opening slide — set the scene, introduce the person gently.",
    "rising_action": "Build tension. Each slide should feel slightly more intense than the last.",
    "climax": "This is the peak moment. The biggest reveal. Make it land.",
    "denouement": "Wind down. Contextualise. Draw meaning from the data.",
    "outro": "Close it out. Brief, punchy, final. Something that sticks.",
}


def _build_slide_prompt(slide: Insight, user_summary: dict) -> str:
    """Build a focused per-slide user message for the LLM."""
    age = user_summary.get("age", "unknown")
    gender = user_summary.get("gender", "unknown").lower()
    avg_steps = user_summary.get("avg_daily_steps", 0)
    avg_rhr = user_summary.get("avg_rhr", 0)
    avg_sleep = user_summary.get("avg_sleep_hrs", 0)
    days = user_summary.get("days_tracked", 0)

    phase = getattr(slide, "narrative_phase", "denouement")
    phase_hint = _PHASE_HINT.get(phase, "")
    causal_ok = not (slide.language_constraints or {}).get(
        "causal_language_prohibited", False
    )

    slide_data = {
        "slide_number": getattr(slide, "slide_number", 0),
        "narrative_phase": phase,
        "tier": slide.tier,
        "insight_type": slide.id,
        "surprise_score": round(slide.surprise_score, 3),
        "headline_stat": slide.headline_stat or {},
        "context": slide.context or {},
    }

    return f"""\
USER CONTEXT
- Age: {age} | Gender: {gender}
- Avg daily steps: {avg_steps:,.0f} | Avg resting HR: {avg_rhr:.1f} bpm | Avg sleep: {avg_sleep:.1f}h/night
- Days tracked: {days}

NARRATIVE POSITION
- Phase: {phase} ({phase_hint})
- Causal language allowed: {causal_ok}

SLIDE DATA
{json.dumps(slide_data, indent=2, default=str)}

Write exactly one SLIDE block for slide {getattr(slide, 'slide_number', '?')}.
"""


# ── LLM call ─────────────────────────────────────────────────────────────────
def _call_llm(system: str, user_message: str, model: str | None = None) -> str:
    """Provider-agnostic LLM call. Returns raw text."""
    _model = model or LLM_MODEL
    if LLM_PROVIDER == "anthropic":
        import anthropic
        client = anthropic.Anthropic(api_key=LLM_API_KEY)
        response = client.messages.create(
            model=_model,
            max_tokens=LLM_MAX_TOKENS,
            system=system,
            messages=[{"role": "user", "content": user_message}],
            temperature=LLM_TEMPERATURE,
        )
        return response.content[0].text
    else:
        import openai
        client = openai.OpenAI(api_key=LLM_API_KEY)
        response = client.chat.completions.create(
            model=_model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user_message},
            ],
            temperature=LLM_TEMPERATURE,
            top_p=LLM_TOP_P,
            max_tokens=LLM_MAX_TOKENS,
            response_format={"type": "json_object"},
        )
        return response.choices[0].message.content



# ── Number verification ───────────────────────────────────────────────────────
def _extract_numbers_from_text(text: str) -> list[float]:
    tokens = re.findall(r"\b\d+(?:[,.]\d+)?\b", text)
    result = []
    for t in tokens:
        try:
            result.append(float(t.replace(",", "")))
        except ValueError:
            pass
    return result


def _extract_numbers_from_obj(obj: Any, result: Optional[set] = None) -> set:
    if result is None:
        result = set()
    if isinstance(obj, (int, float)) and not isinstance(obj, bool):
        if math.isfinite(obj):
            result.add(float(obj))
    elif isinstance(obj, dict):
        for v in obj.values():
            _extract_numbers_from_obj(v, result)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _extract_numbers_from_obj(v, result)
    elif isinstance(obj, str):
        for m in re.findall(r"\b\d+(?:\.\d+)?\b", obj):
            try:
                result.add(float(m))
            except ValueError:
                pass
    return result


def _number_in_payload(n: float, payload_numbers: set, tolerance: float = 0.01) -> bool:
    for p in payload_numbers:
        if p == 0:
            if n == 0:
                return True
        elif abs(n - p) / abs(p) <= tolerance:
            return True
    return False


def _verify_slide_numbers(
    headline: str, body: str, slide: Insight, user_summary: dict
) -> bool:
    """Check that every number in the generated text appears in the slide payload."""
    payload_obj = {
        "headline_stat": slide.headline_stat or {},
        "context": slide.context or {},
        "user_summary": user_summary,
    }
    payload_numbers = _extract_numbers_from_obj(payload_obj)
    full_text = headline + " " + body
    gen_numbers = _extract_numbers_from_text(full_text)

    for n in gen_numbers:
        if not _number_in_payload(n, payload_numbers):
            return False
    return True


# ── Parse a single SLIDE block ────────────────────────────────────────────────
_SLIDE_PATTERN = re.compile(
    r"SLIDE\s+\d+\s*\nHEADLINE:\s*(.+?)\s*\nBODY:\s*(.+?)(?=\nSLIDE\s+\d+|\Z)",
    re.DOTALL | re.IGNORECASE,
)


def _parse_one_slide(text: str) -> tuple[str, str] | None:
    """Parse JSON {headline, body} response. Falls back to SLIDE block format."""
    # Try JSON first (new format)
    try:
        stripped = text.strip()
        # Extract JSON object if embedded in text
        json_match = re.search(r'\{[^{}]*"headline"[^{}]*\}', stripped, re.DOTALL)
        raw_json = json_match.group(0) if json_match else stripped
        obj = json.loads(raw_json)
        headline = str(obj.get("headline", "")).strip()
        body = " ".join(str(obj.get("body", "")).strip().split())
        if headline and body:
            return headline, body
    except Exception:
        pass

    # Fallback: original SLIDE N / HEADLINE / BODY format
    m = _SLIDE_PATTERN.search(text)
    if not m:
        return None
    headline = m.group(1).strip()
    body = " ".join(m.group(2).strip().split())
    return headline, body



# ── Correction prompt for numerical violations ────────────────────────────────
_CORRECTION_SUFFIX = """

CORRECTION REQUIRED: Your previous response contained numbers not present
in the slide data JSON. Rewrite the SLIDE block using ONLY numbers that
appear verbatim in the JSON above. Do not round, extrapolate, or invent."""


# ── Main entry point ──────────────────────────────────────────────────────────
def generate_slides_llm(
    slides: list[Insight], user_summary: dict
) -> dict[int, dict[str, str]]:
    """
    Generate slide copy via LLM with three optimizations:
      1. Skip intro / outro — use template copy directly (saves 2 API calls)
      2. Route by tier: gpt-4o for T1/T2 climax slides; gpt-4o-mini for T3/T4
      3. JSON output schema — eliminates free-text parsing failures
    Falls back to template strings after 2 failed attempts per slide.
    Returns {slide_number: {'headline': str, 'body': str}}.
    """
    print(f"[debug] generate_slides_llm called. API KEY present: {bool(LLM_API_KEY)}")
    if not LLM_API_KEY:
        print("[generate] No LLM API key — using template strings.")
        return _template_fallback(slides)

    # Structural slides (intro / outro) always use template — no LLM needed
    SKIP_IDS = {"intro", "outro"}

    content_slides = [s for s in slides if s.id not in SKIP_IDS]
    print(f"[generate] {len(content_slides)} content slides → LLM | {len(slides) - len(content_slides)} structural → template")

    result: dict[int, dict[str, str]] = {}
    total = len(slides)

    # Pre-fill structural slides with template copy
    for slide in slides:
        if slide.id in SKIP_IDS:
            num = getattr(slide, "slide_number", 0)
            result[num] = {"headline": slide.headline or "", "body": slide.subtext or ""}

    for slide in content_slides:
        num = getattr(slide, "slide_number", 0)
        slide_label = f"Slide {num}/{total} [{slide.id}]"
        model = _model_for_slide(slide)

        user_prompt = _build_slide_prompt(slide, user_summary)
        payload_obj = {
            "headline_stat": slide.headline_stat or {},
            "context": slide.context or {},
            "user_summary": user_summary,
        }

        success = False
        for attempt in range(2):
            correction = (
                "\n\nCORRECTION: Your previous response contained numbers not in the payload. "
                "Return ONLY valid JSON {\"headline\": \"...\", \"body\": \"...\"} "
                "using ONLY numbers that appear verbatim in the JSON data above."
            )
            prompt = user_prompt if attempt == 0 else user_prompt + correction
            try:
                raw = _call_llm(_SYSTEM_PROMPT, prompt, model=model)
                pair = _parse_one_slide(raw)

                if pair is None:
                    print(f"  [{slide_label}] parse failed (attempt {attempt+1}) — raw: {raw[:120]!r}")
                    continue

                headline, body = pair

                if _verify_slide_numbers(headline, body, slide, user_summary):
                    result[num] = {"headline": headline, "body": body}
                    print(f"  [{slide_label}] OK [{model}]  {headline!r}")
                    success = True
                    break
                else:
                    print(f"  [{slide_label}] numerical mismatch (attempt {attempt+1}) — retrying")

            except Exception as e:
                print(f"  [{slide_label}] API error (attempt {attempt+1}): {e}")

        if not success:
            result[num] = {"headline": slide.headline or "", "body": slide.subtext or ""}
            print(f"  [{slide_label}] FALLBACK to template")

    return result



# ── Template fallback ─────────────────────────────────────────────────────────
def _template_fallback(slides: list[Insight]) -> dict[int, dict[str, str]]:
    """Generate slide copy directly from Insight fields (no LLM)."""
    result = {}
    for slide in slides:
        num = getattr(slide, "slide_number", 0)
        result[num] = {
            "headline": slide.headline or "",
            "body": slide.subtext or "",
        }
    return result
