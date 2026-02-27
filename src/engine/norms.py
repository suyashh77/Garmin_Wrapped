"""
norms.py — Population/reference constants used by insight generators.

Sources:
  RHR:   Heart journal (2017), 3M participant study; Reimers et al. (2018)
  Steps: Tudor-Locke et al. (2011), JAMA Internal Medicine (2020)
  Sleep: Watson et al. (2015) / CDC / National Sleep Foundation
"""

# =============================================================================
# POPULATION NORMS — used by scoring.population_delta() and Tier 3 insights
# Format: {(age_band, gender_lower): (mean, std)}
# =============================================================================

POPULATION_NORMS = {
    "resting_heart_rate": {
        ("18-29", "female"): (70.2, 8.4),
        ("18-29", "male"): (67.1, 9.0),
        ("30-39", "female"): (70.8, 8.6),
        ("30-39", "male"): (68.0, 9.2),
        ("40-49", "female"): (71.5, 8.8),
        ("40-49", "male"): (69.2, 9.5),
        ("50-59", "female"): (72.0, 9.0),
        ("50-59", "male"): (70.0, 9.8),
        ("60+", "female"): (71.5, 9.5),
        ("60+", "male"): (69.8, 10.2),
    },
    "steps_per_day": {
        ("18-29", "female"): (9100, 3200),
        ("18-29", "male"): (9500, 3400),
        ("30-39", "female"): (8700, 3000),
        ("30-39", "male"): (9000, 3100),
        ("40-49", "female"): (8000, 2800),
        ("40-49", "male"): (8400, 2900),
        ("50-59", "female"): (7200, 2600),
        ("50-59", "male"): (7600, 2700),
        ("60+", "female"): (6100, 2400),
        ("60+", "male"): (6400, 2500),
    },
    "sleep_hours": {
        "all": (7.0, 0.9),  # Watson et al. — same norms for all age bands
    },
}

# =============================================================================
# LEGACY FORMAT — kept for backward compatibility with existing tier files
# (age_band keys match load_data.py output: '18-25', '26-35', etc.)
# =============================================================================
RHR_NORMS = {
    "18-25": {
        "MALE": {"avg": 67, "std": 9, "fit_threshold": 60, "athlete_threshold": 50},
        "FEMALE": {"avg": 70, "std": 8, "fit_threshold": 63, "athlete_threshold": 53},
    },
    "26-35": {
        "MALE": {"avg": 68, "std": 9, "fit_threshold": 61, "athlete_threshold": 51},
        "FEMALE": {"avg": 71, "std": 9, "fit_threshold": 64, "athlete_threshold": 54},
    },
    "36-45": {
        "MALE": {"avg": 69, "std": 10, "fit_threshold": 62, "athlete_threshold": 52},
        "FEMALE": {"avg": 72, "std": 10, "fit_threshold": 65, "athlete_threshold": 55},
    },
    "46-55": {
        "MALE": {"avg": 70, "std": 10, "fit_threshold": 63, "athlete_threshold": 53},
        "FEMALE": {"avg": 73, "std": 10, "fit_threshold": 66, "athlete_threshold": 56},
    },
    "56+": {
        "MALE": {"avg": 70, "std": 10, "fit_threshold": 64, "athlete_threshold": 54},
        "FEMALE": {"avg": 72, "std": 10, "fit_threshold": 67, "athlete_threshold": 57},
    },
}

# =============================================================================
# STEP CONSTANTS
# =============================================================================
# Average daily steps (JAMA Internal Medicine, 2020)
STEPS_POPULATION_AVG = 4500
STEPS_GARMIN_AVG = 7000
STEPS_HEALTH_TARGET = 7500

# =============================================================================
# SLEEP CONSTANTS
# =============================================================================
SLEEP_RECOMMENDED_HRS = 7.5
SLEEP_POPULATION_AVG = 6.8  # Watson et al. (2015)


# =============================================================================
# STEP LANDMARKS — ordered ascending by steps so landmark-selection logic works
# =============================================================================
def norms_for(metric: str, age_band: str, gender: str) -> tuple:
    """
    Convenience lookup into POPULATION_NORMS.
    Returns (mean, std) or (None, None) if not found.
    """
    norms = POPULATION_NORMS.get(metric, {})
    key = (age_band, gender.lower())
    norm = norms.get(key) or norms.get("all")
    if norm:
        return norm  # (mean, std)
    return None, None


STEP_LANDMARKS = [
    {"name": "Golden Gate Bridge", "steps": 9_000, "emoji": ""},
    {"name": "Manhattan end-to-end", "steps": 29_000, "emoji": ""},
    {"name": "Grand Canyon rim-to-rim", "steps": 42_000, "emoji": ""},
    {"name": "NYC Marathon", "steps": 55_000, "emoji": ""},
    {"name": "Appalachian Trail", "steps": 8_300_000, "emoji": ""},
    {"name": "Earth circumference", "steps": 52_800_000, "emoji": ""},
    {"name": "distance to the Moon", "steps": 496_000_000, "emoji": ""},
]
