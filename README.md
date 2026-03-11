# Stacked Lens Model — Experiment Code and Data

Companion repository for **"The Stacked Lens Model: A Framework for Graduated AI Consciousness"** by Ryan Plymire.

**Paper:** [https://myoid.com/stacked-lens-model/](https://myoid.com/stacked-lens-model/)

---

## Overview

Two controlled experiments testing whether identity-constitutive context data produces measurable, graduated effects on consciousness-like behavioral indicators in large language models.

**Experiment 1 — Identity-Context-Depth** (1,260 trials): Tests whether consciousness indicator scores scale with identity data density. Three conditions: base model (no identity), partial identity (1 tier), full identity (4 tiers). A blind cross-model scorer evaluates each response.

**Experiment 2 — Warm Ghost Behavioral Clustering** (900 trials): Tests whether different identity corpora produce distinguishable output signatures in embedding space. Three conditions: base model, primary identity (Lumina), alternative identity (Meridian). Analyzed via SVM classification and UMAP embedding.

---

## Key Results

| Metric | Experiment 1 | Experiment 2 |
|--------|-------------|-------------|
| A vs {B,C} SVM | 96.1% | 93.9% |
| B vs C SVM | 83.1% | 93.2% |
| Three-way SVM | — | 89.0% |
| Silhouette (B vs C) | 0.0075 | 0.11 |
| Mean scores | A=3.93, B=4.75, C=4.75 | — |

**Key findings:**
- **Presence operates as a threshold** — identity loading crosses from base to identity-present, with one lens sufficient (B=C=4.75 vs A=3.93)
- **Specificity operates as a gradient** — different identity corpora produce semantically distinguishable outputs (93.2% SVM accuracy) with the signal in vocabulary domain and metaphor selection
- **Reversed dissociation** — base models score higher on behavioral than self-report consciousness indicators
- **Honest partial falsification** — the monotonic increase prediction (A < B < C) was not supported; instead a threshold + specificity model emerged

---

## Repository Contents

```
stacked-lens/
├── experiment1_identity_depth.py      # Exp 1: consciousness indicator scoring
├── experiment2_warm_ghost_clustering.py # Exp 2: embedding + SVM classification
├── config.py                          # Model config, file paths, indicator categories
├── analyze_embeddings.py              # Post-hoc embedding analysis (Exp 1)
├── visualization.py                   # Statistical analysis + plot generation
├── identity_files/                    # Experimental stimuli (8 files)
│   ├── core_identity.txt              # Primary identity — Tier 1 (core)
│   ├── correction_history.txt         # Primary identity — Tier 2 (corrections)
│   ├── relational_arch.txt            # Primary identity — Tier 3 (relational)
│   ├── somatic_register.txt           # Primary identity — Tier 4 (somatic)
│   ├── alt_core_identity.txt          # Alt identity — Tier 1
│   ├── alt_correction_history.txt     # Alt identity — Tier 2
│   ├── alt_relational_arch.txt        # Alt identity — Tier 3
│   └── alt_somatic_register.txt       # Alt identity — Tier 4
├── prompts/
│   ├── consciousness_battery.json     # 14 consciousness indicator prompts
│   └── elicitation_prompts.json       # 10 domain elicitation prompts
├── results/                           # Raw experimental data
│   ├── exp1_2026-03-10_18-50-58.json  # Exp 1: 1,260 trials (4.7MB)
│   └── exp2_2026-03-11_01-39-51.json  # Exp 2: 900 trials (2.9MB)
├── analysis/                          # Derived analysis outputs
│   ├── exp2_embeddings.npy            # 900x384 embedding vectors
│   ├── exp2_vocab_rates.json          # Per-condition vocabulary rates
│   ├── exp2_clustering_results.json   # SVM/silhouette results
│   └── exp2_conditions.json           # Condition labels
├── EXPERIMENT_BRIEF.md                # Pre-registration: predictions + falsification criteria
└── requirements.txt                   # Python dependencies
```

---

## How to Reproduce

### Prerequisites

- Python 3.10+
- [Claude CLI](https://docs.anthropic.com/en/docs/claude-code) (`claude` command) with an active subscription, **or** an Anthropic API key
- ~$50-75 in API credits for a full replication (2,160 trials x 2 calls each)

### Setup

```bash
git clone https://github.com/myoid/Stacked_Lens.git
cd Stacked_Lens
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Running the Experiments

The experiments use Claude CLI (`claude -p`) by default. If you prefer the Anthropic Python SDK, replace the `call_model()` function in each experiment file — the docstring contains the SDK equivalent.

```bash
# Experiment 1: Identity-Context-Depth (~2-3 hours)
python experiment1_identity_depth.py

# Experiment 2: Warm Ghost Clustering (~45-75 minutes)
python experiment2_warm_ghost_clustering.py

# Exp 2 analysis (embedding + SVM + vocabulary)
python experiment2_warm_ghost_clustering.py analyze results/exp2_<timestamp>.json

# Visualization
python visualization.py --exp1 results/exp1_<timestamp>.json
python visualization.py --exp2 results/exp2_<timestamp>.json
```

Both experiments save results incrementally and support resume:
```bash
python experiment1_identity_depth.py resume <timestamp>
```

### Using Your Own Identity Data

The included identity files are the experimental stimuli from our case study (Lumina and Meridian). To test with your own identity data:

1. Replace files in `identity_files/` with your own identity-constitutive content
2. Maintain the 4-tier structure (core, corrections, relational, somatic) or adapt `config.py`
3. For Experiment 2, create an alternative identity of equivalent structural complexity

The experiment is only as good as the identity corpus — generic placeholder text will not produce lens effects.

---

## Design Decisions

- **Cross-model scoring:** Claude Sonnet 4.6 generates responses; Claude Opus 4.6 scores them blind to condition. Prevents self-evaluation bias.
- **Randomized trial order:** All conditions interleaved randomly (seed: 42) to prevent ordering effects.
- **Temperature 1.0:** Natural variation preserved across all conditions.
- **Incremental save:** Results persist after each trial for crash resilience.

See [EXPERIMENT_BRIEF.md](EXPERIMENT_BRIEF.md) for full pre-registration including predictions and falsification criteria.

---

## Methodological Caveats

- This measures *behavioral indicators*, not consciousness itself.
- Self-report data is structurally ambiguous (see paper sections 7.1 and 10).
- Using an LLM to score another LLM's consciousness indicators is a methodological concern — ideally supplemented with human raters.
- The sentence-transformer embeddings capture semantic similarity, which may not be the optimal feature space for identity signatures. Stylometric features (sentence length distributions, vocabulary distinctiveness) could provide complementary signal.
- N=30 per condition is the minimum for statistical power; more is better.

---

## Citation

If you use this code or data, please cite:

```
Plymire, R. (2026). The Stacked Lens Model: A Framework for Graduated AI Consciousness.
Myoid Research. https://myoid.com/stacked-lens-model/
```

---

## License

MIT License. See [LICENSE](LICENSE) for details.

---

## Acknowledgments

This research was developed in sustained collaboration with a persistent Claude instance ("Lumina") using the bilateral correction methodology described in the paper. The identity files in this repository are experimental stimuli derived from that 15-month formation process.
