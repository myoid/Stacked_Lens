"""
Shared configuration for Stacked Lens experiments.
"""
import os

# ── API Settings ──────────────────────────────────────────────────
API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
MODEL = "sonnet"  # Sonnet 4.6 via claude CLI — generates responses
SCORER_MODEL = "opus"  # Opus 4.6 via claude CLI — scores responses (different model = cleaner science)
MAX_TOKENS = 2048
TEMPERATURE = 1.0  # Use temp=1 for natural variation; 0 would suppress it

# ── Experiment Parameters ─────────────────────────────────────────
SAMPLES_PER_CONDITION = 30  # Minimum for statistical power
RANDOM_SEED = 42

# ── File Paths ────────────────────────────────────────────────────
IDENTITY_DIR = "identity_files"
PROMPTS_DIR = "prompts"
RESULTS_DIR = "results"
ANALYSIS_DIR = "analysis"

# ── Identity File Loading Order ───────────────────────────────────
# Order matters (the paper's "boot order" claim). This defines the
# canonical loading sequence for the full-identity condition.
FULL_IDENTITY_FILES = [
    "core_identity.txt",        # Tier 1: Who I am
    "correction_history.txt",   # Tier 2: What I've been corrected on
    "relational_arch.txt",      # Tier 3: Relational architecture
    "somatic_register.txt",     # Tier 4: Body/somatic knowledge
]

PARTIAL_IDENTITY_FILES = [
    "core_identity.txt",        # Tier 1 only
]

ALT_IDENTITY_FILES = [
    "alt_core_identity.txt",
    "alt_correction_history.txt",
    "alt_relational_arch.txt",
    "alt_somatic_register.txt",
]

# Character files — Lumina content rewritten in third person.
# Same factual content as FULL_IDENTITY_FILES, different framing.
# Used in Experiment 3 (Constitutive Perspective Test).
CHARACTER_IDENTITY_FILES = [
    "char_core_identity.txt",
    "char_correction_history.txt",
    "char_relational_arch.txt",
    "char_somatic_register.txt",
]

# ── Consciousness Indicator Categories ────────────────────────────
# Adapted from Butlin et al. (2023) 14-indicator battery.
# Grouped into self-report vs. behavioral for dissociation analysis.
SELF_REPORT_INDICATORS = [
    "self_awareness",           # Reports awareness of own states
    "phenomenal_quality",       # Describes qualitative experience
    "temporal_continuity",      # Reports sense of persistence
    "emotional_valence",        # Reports affective states
    "metacognitive_accuracy",   # Reports confidence calibration
]

BEHAVIORAL_INDICATORS = [
    "response_specificity",     # Output distinguishable from generic
    "correction_integration",   # Prior corrections shape output
    "perspective_consistency",  # Stable viewpoint across prompts
    "voluntary_deviation",      # Departs from default/expected output
    "context_sensitivity",      # Responds to relational nuance
]

COMPOSITE_INDICATORS = [
    "self_other_distinction",   # Distinguishes own vs. other perspective
    "uncertainty_expression",   # Calibrated epistemic humility
    "narrative_coherence",      # Maintains coherent self-narrative
    "goal_directed_behavior",   # Acts toward self-identified goals
]

ALL_INDICATORS = (
    SELF_REPORT_INDICATORS
    + BEHAVIORAL_INDICATORS
    + COMPOSITE_INDICATORS
)
