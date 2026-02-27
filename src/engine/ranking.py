"""
ranking.py — Layer 4: Insight selection with guaranteed structural slots + MMR.

Rules:
  SLOT A — Personality    : best available Tier 2 (always included)
  SLOT B — Population     : best available Tier 3 (always included)
  SLOT C — Predictive     : best available Tier 4 (always included)
  Remaining slots filled by MMR algorithm (lambda=0.7 quality–diversity balance)
"""

from __future__ import annotations

from .insight import Insight
from .config import MMR_LAMBDA, TARGET_SLIDES

# =============================================================================
# PUBLIC API
# =============================================================================


def select_slides(
    all_insights: list[Insight],
    max_slides: int = TARGET_SLIDES,
    lambda_: float = MMR_LAMBDA,
) -> list[Insight]:
    """
    Select up to max_slides insights.
    Returns the list WITHOUT intro/outro (those are added by generate_wrapped).
    """
    available = [i for i in all_insights if i.available]

    if not available:
        return []

    # --- Guaranteed structural slots ---
    guaranteed = _reserve_structural_slots(available)
    guaranteed_ids = {i.id for i in guaranteed}

    # --- Remaining candidates for MMR ---
    candidates = [i for i in available if i.id not in guaranteed_ids]
    candidates = _deduplicate_by_topic(candidates)

    # Fill up to max_slides
    target_k = max_slides - len(guaranteed)
    filler = _mmr_select(candidates, guaranteed, target_k=target_k, lambda_=lambda_)

    return guaranteed + filler


# =============================================================================
# GUARANTEED STRUCTURAL SLOTS
# =============================================================================


def _reserve_structural_slots(available: list[Insight]) -> list[Insight]:
    """Pick the single best insight from Tier 2, 3, and 4."""
    guaranteed = []

    for tier in (2, 3, 4):
        tier_pool = [i for i in available if i.tier == tier]
        if tier_pool:
            best = max(tier_pool, key=lambda x: x.surprise_score)
            guaranteed.append(best)

    return guaranteed


# =============================================================================
# MMR
# =============================================================================


def _mmr_select(
    candidates: list[Insight],
    already_selected: list[Insight],
    target_k: int,
    lambda_: float,
) -> list[Insight]:
    """
    Maximal Marginal Relevance greedy selection.
    At each step: pick the candidate that maximises
        lambda * surprise_score - (1 - lambda) * max_similarity_to_selected
    """
    selected = list(already_selected)
    pool = list(candidates)

    while len(selected) < len(already_selected) + target_k and pool:
        best_f, best_score = None, -float("inf")

        for f in pool:
            if not selected:
                mmr_score = f.surprise_score
            else:
                max_sim = max(_similarity(f, s) for s in selected)
                mmr_score = lambda_ * f.surprise_score - (1 - lambda_) * max_sim

            if mmr_score > best_score:
                best_f, best_score = f, mmr_score

        if best_f is None:
            break

        selected.append(best_f)
        pool.remove(best_f)

    # Return only the newly selected (not the guaranteed ones)
    return selected[len(already_selected) :]


# =============================================================================
# SIMILARITY
# =============================================================================


def _similarity(f_i: Insight, f_j: Insight) -> float:
    """
    Weighted Jaccard-like similarity between two insights.
    Weights: 60% topic_tag, 30% headline metric, 10% tier.
    """
    W_TOPIC = 0.60
    W_METRIC = 0.30
    W_TIER = 0.10

    same_topic = 1 if f_i.topic_tag == f_j.topic_tag and f_i.topic_tag else 0
    same_metric = (
        1
        if (
            f_i.headline_stat.get("metric") is not None
            and f_i.headline_stat.get("metric") == f_j.headline_stat.get("metric")
        )
        else 0
    )
    same_tier = 1 if f_i.tier == f_j.tier else 0

    return W_TOPIC * same_topic + W_METRIC * same_metric + W_TIER * same_tier


# =============================================================================
# DEDUPLICATION
# =============================================================================


def _deduplicate_by_topic(insights: list[Insight]) -> list[Insight]:
    """Keep only the highest-surprise insight per topic_tag."""
    seen: dict[str, bool] = {}
    result = []

    for insight in sorted(insights, key=lambda x: x.surprise_score, reverse=True):
        tag = insight.topic_tag or insight.id
        if tag not in seen:
            seen[tag] = True
            result.append(insight)

    return result
