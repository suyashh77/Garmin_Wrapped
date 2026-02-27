"""
Insight dataclasses used by the wrapped engine.

Spec-compliant fields (Section 5.1):
  - insight_id, tier, insight_type, topic_tag
  - available, surprise_score
  - magnitude, reliability, personal_delta, population_delta  (scoring components)
  - headline_stat, context, language_constraints               (LLM payload)
  - slide_number, narrative_phase                              (set by generate.order_insights)

Backward-compatible aliases kept so existing tier files don't need
simultaneous updates:
  id         → insight_id
  card_type  → insight_type
  headline   → headline (display label, separate from headline_stat)
  subtext    → subtext
"""

from dataclasses import dataclass, field


@dataclass
class Insight:
    #  Identity
    id: str  # unique slug e.g. 'anomaly_steps_2024-03-14'
    tier: int  # 1=anomaly | 2=personality | 3=context | 4=predictive
    card_type: str  # 'stat' | 'stat_with_chart' | 'personality' | 'comparison' | 'prediction' | 'intro' | 'outro'
    headline: str  # short display label (rendered by UI)
    subtext: str  # supporting interpretation (rendered by UI / fallback copy)

    #  Quality gate
    available: bool = True

    #  Surprise score
    surprise_score: float = 0.0  # final score in [0, 1]
    magnitude: float = 0.0  # M component
    reliability: float = 0.0  # R component
    personal_delta: float = 0.0  # D_p component
    population_delta: float = 0.0  # D_pop component

    #  Deduplication
    topic_tag: str = ""  # MMR dedup key e.g. 'sleep', 'steps', 'hr'
    emoji: str = ""

    #  Chart / visual payload
    data: dict = field(default_factory=dict)

    #  LLM payload (spec Section 9.5)
    headline_stat: dict = field(default_factory=dict)
    # e.g. {'metric': 'weekend_vs_weekday_step_ratio', 'value': 1.74, 'unit': 'ratio', 'direction': 'high'}

    context: dict = field(default_factory=dict)
    # e.g. {'personal_baseline': 1.31, 'population_percentile': 88.0, ...}

    language_constraints: dict = field(default_factory=dict)
    # e.g. {'causal_language_prohibited': False, 'suggested_framing': 'identity'}

    #  Narrative ordering (set by generate.order_insights)
    slide_number: int = 0
    narrative_phase: str = ""


@dataclass
class PersonalityInsight(Insight):
    """Specialized insight for personality / archetype slides."""

    archetype: str = ""
    archetype_color: str = "#00d4aa"
    archetype_icon: str = ""
    archetype_ratio: float = 0.0  # raw value determining classification
    archetype_boundary: float = 0.0  # threshold the ratio crossed
