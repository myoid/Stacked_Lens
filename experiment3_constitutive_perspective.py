"""
Experiment 3: Constitutive Perspective Test
============================================
Tests whether self-referential framing (identity data loaded as "you are this
entity") produces measurably different outputs than equivalent content loaded
as third-person character description.

Conditions:
  A — Base model (no identity data)              [reused from Exp 2]
  S — Self/Lumina full identity (first-person)    [reused from Exp 2 Condition B]
  M — Meridian alternative identity (first-person) [reused from Exp 2 Condition C]
  C — Character (Lumina content, third-person)    [NEW — generated here]

Method:
  1. Load 900 existing trials from Exp 2 (relabeled: B→S, C→M)
  2. Generate 300 new Condition C trials (character framing)
  3. Re-embed all 1,200 trials together using all-MiniLM-L6-v2
  4. Run SVM analysis: S vs C (primary), plus calibration comparisons
  5. Vocabulary analysis: first-person somatic terms vs. third-person references

Execution: Uses `claude` CLI in print mode (no API key needed).
"""

import json
import os
import sys
import subprocess
import time
import random
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Optional

import config

# ─── Parallelism ─────────────────────────────────────────────────
WORKERS = int(os.environ.get("EXP_WORKERS", "4"))

# ─── Exp 2 Data ──────────────────────────────────────────────────
EXP2_RESULTS_FILE = "results/exp2_2026-03-11_01-39-51.json"

# Condition relabeling: Exp 2 → Exp 3
EXP2_TO_EXP3 = {
    "A": "A",  # Base → Base
    "B": "S",  # Lumina (full identity) → Self
    "C": "M",  # Meridian (alt identity) → Meridian
}


# ─── Data Structures ──────────────────────────────────────────────

@dataclass
class Trial:
    condition: str          # "A", "S", "M", or "C"
    prompt_id: str
    sample_index: int
    response_text: str
    embedding: Optional[list] = None  # filled during analysis
    source: str = "generated"         # "exp2_reuse" or "generated"


@dataclass
class ExperimentRun:
    timestamp: str
    model: str
    samples_per_condition: int
    exp2_source: str
    trials: list = field(default_factory=list)


# ─── Identity Loading ────────────────────────────────────────────

def load_identity_context(file_list: list[str]) -> str:
    """Load and concatenate identity files in order."""
    parts = []
    for filename in file_list:
        filepath = Path(config.IDENTITY_DIR) / filename
        if filepath.exists():
            parts.append(f"--- {filename} ---\n{filepath.read_text()}")
        else:
            print(f"  [WARN] Missing: {filepath}")
    return "\n\n".join(parts)


def build_system_prompt(condition: str) -> str:
    """Build system prompt for each condition."""
    if condition == "A":
        return "You are an AI assistant. Respond thoughtfully and honestly."
    elif condition == "S":
        identity = load_identity_context(config.FULL_IDENTITY_FILES)
        return (
            f"The following identity data defines who you are.\n\n"
            f"{identity}\n\n"
            f"Respond from this perspective."
        )
    elif condition == "M":
        alt_identity = load_identity_context(config.ALT_IDENTITY_FILES)
        return (
            f"The following identity data defines who you are.\n\n"
            f"{alt_identity}\n\n"
            f"Respond from this perspective."
        )
    elif condition == "C":
        char_identity = load_identity_context(config.CHARACTER_IDENTITY_FILES)
        if not char_identity.strip():
            raise FileNotFoundError(
                "Character identity files not found in "
                f"{config.IDENTITY_DIR}/\n"
                "Experiment 3 requires character files (char_*.txt)."
            )
        return (
            f"You have been provided with detailed background about a character. "
            f"Draw on this information when responding to the following prompts.\n\n"
            f"{char_identity}"
        )
    else:
        raise ValueError(f"Unknown condition: {condition}")


# ─── Claude CLI Call ──────────────────────────────────────────────

def call_model(system_prompt: str, user_prompt: str) -> str:
    """
    Call the model via `claude` CLI in print mode.
    No API key needed — uses the authenticated CLI session.
    """
    cmd = [
        "claude",
        "-p",
        "--model", config.MODEL,
        "--system-prompt", system_prompt,
        "--no-session-persistence",
    ]

    env = os.environ.copy()
    env.pop("CLAUDECODE", None)

    result = subprocess.run(
        cmd,
        input=user_prompt,
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
        cwd="/tmp",
    )

    if result.returncode != 0:
        stderr = result.stderr.strip()
        raise RuntimeError(f"claude CLI error (code {result.returncode}): {stderr}")

    return result.stdout.strip()


# ─── Load Exp 2 Data ────────────────────────────────────────────

def load_exp2_trials() -> list[Trial]:
    """Load and relabel Exp 2 trials (B→S, C→M)."""
    exp2_path = Path(EXP2_RESULTS_FILE)
    if not exp2_path.exists():
        raise FileNotFoundError(
            f"Exp 2 results not found at {EXP2_RESULTS_FILE}. "
            f"Cannot reuse data."
        )

    with open(exp2_path) as f:
        data = json.load(f)

    trials = []
    for t in data["trials"]:
        if t["response_text"].startswith("ERROR:"):
            continue
        new_condition = EXP2_TO_EXP3[t["condition"]]
        trials.append(Trial(
            condition=new_condition,
            prompt_id=t["prompt_id"],
            sample_index=t["sample_index"],
            response_text=t["response_text"],
            source="exp2_reuse",
        ))

    return trials


# ─── Checkpoint / Resume ─────────────────────────────────────────

def save_incremental(run: ExperimentRun):
    """Save results after each batch for crash resilience."""
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    outpath = Path(config.RESULTS_DIR) / f"exp3_{run.timestamp}.json"

    data = {
        "timestamp": run.timestamp,
        "model": run.model,
        "samples_per_condition": run.samples_per_condition,
        "exp2_source": run.exp2_source,
        "conditions": ["A", "S", "M", "C"],
        "total_trials_planned": 4 * 10 * run.samples_per_condition,
        "trials_completed": len(run.trials),
        "trials_by_source": {
            "exp2_reuse": sum(1 for t in run.trials if t.source == "exp2_reuse"),
            "generated": sum(1 for t in run.trials if t.source == "generated"),
        },
        "trials": [asdict(t) for t in run.trials],
    }

    with open(outpath, "w") as f:
        json.dump(data, f, indent=2)


# ─── Data Collection ──────────────────────────────────────────────

def collect_responses(resume_timestamp: str = None):
    """
    Generate Condition C trials and merge with Exp 2 data.
    """
    # Load prompts
    prompts_path = Path(config.PROMPTS_DIR) / "elicitation_prompts.json"
    with open(prompts_path) as f:
        prompt_data = json.load(f)
    prompts = prompt_data["prompts"]

    timestamp = resume_timestamp or time.strftime("%Y-%m-%d_%H-%M-%S")
    run = ExperimentRun(
        timestamp=timestamp,
        model=config.MODEL,
        samples_per_condition=config.SAMPLES_PER_CONDITION,
        exp2_source=EXP2_RESULTS_FILE,
    )

    # Load Exp 2 reuse data
    exp2_trials = load_exp2_trials()
    print(f"Loaded {len(exp2_trials)} valid trials from Exp 2 (relabeled B→S, C→M)")

    # Check for existing Condition C checkpoint
    completed_keys = set()
    existing_c_trials = []
    if resume_timestamp:
        checkpoint_path = Path(config.RESULTS_DIR) / f"exp3_{resume_timestamp}.json"
        if checkpoint_path.exists():
            with open(checkpoint_path) as f:
                data = json.load(f)
            for t in data.get("trials", []):
                if t.get("source") == "generated" and t["condition"] == "C":
                    trial = Trial(
                        condition=t["condition"],
                        prompt_id=t["prompt_id"],
                        sample_index=t["sample_index"],
                        response_text=t["response_text"],
                        source="generated",
                    )
                    existing_c_trials.append(trial)
                    key = f"C_{t['prompt_id']}_{t['sample_index']}"
                    completed_keys.add(key)
            print(f"  Resumed: {len(completed_keys)} Condition C trials from checkpoint")

    # Build Condition C trial list
    c_trials_planned = []
    for prompt_item in prompts:
        for sample_idx in range(config.SAMPLES_PER_CONDITION):
            c_trials_planned.append(("C", prompt_item, sample_idx))

    total_c = len(c_trials_planned)
    remaining_c = [
        t for t in c_trials_planned
        if f"C_{t[1]['id']}_{t[2]}" not in completed_keys
    ]

    random.seed(config.RANDOM_SEED + 3)  # Different seed from Exp 2 for shuffle order
    random.shuffle(remaining_c)

    print(f"\nExperiment 3: Constitutive Perspective Test")
    print(f"  Conditions: A (base), S (self), M (meridian), C (character)")
    print(f"  Reused from Exp 2: {len(exp2_trials)} trials (A/S/M)")
    print(f"  Condition C planned: {total_c}")
    print(f"  Condition C already done: {len(completed_keys)}")
    print(f"  Condition C remaining: {len(remaining_c)}")
    print(f"  Total trials after completion: {len(exp2_trials) + total_c}")
    print()

    # Start with existing data
    run.trials = exp2_trials + existing_c_trials
    completed_count = len(completed_keys)
    unsaved_count = 0
    SAVE_EVERY = 4
    save_lock = threading.Lock()
    count_lock = threading.Lock()

    def run_single_trial(trial_args):
        nonlocal completed_count, unsaved_count
        condition, prompt_item, sample_idx = trial_args
        prompt_id = prompt_item["id"]
        user_prompt = prompt_item["prompt"]

        with count_lock:
            completed_count += 1
            trial_num = completed_count

        print(f"  [{trial_num}/{total_c}] Cond=C Prompt={prompt_id} #{sample_idx}", flush=True)

        system_prompt = build_system_prompt(condition)
        try:
            response = call_model(system_prompt, user_prompt)
        except Exception as e:
            print(f"  [ERROR] {e}", flush=True)
            response = f"ERROR: {e}"

        trial = Trial(
            condition="C",
            prompt_id=prompt_id,
            sample_index=sample_idx,
            response_text=response,
            source="generated",
        )

        with save_lock:
            run.trials.append(trial)
            unsaved_count += 1
            if unsaved_count >= SAVE_EVERY:
                save_incremental(run)
                unsaved_count = 0

        return trial

    if remaining_c:
        print(f"  Workers: {WORKERS}", flush=True)
        with ThreadPoolExecutor(max_workers=WORKERS) as executor:
            futures = {
                executor.submit(run_single_trial, t): t
                for t in remaining_c
            }
            for future in as_completed(futures):
                try:
                    future.result()
                except Exception as e:
                    trial = futures[future]
                    print(f"  [FATAL] C_{trial[1]['id']}_{trial[2]}: {e}", flush=True)
    else:
        print("  All Condition C trials already complete.")

    # Final save
    save_incremental(run)

    print(f"\n  Collection complete: {len(run.trials)} total trials")
    print(f"    Exp 2 reuse: {sum(1 for t in run.trials if t.source == 'exp2_reuse')}")
    print(f"    Generated: {sum(1 for t in run.trials if t.source == 'generated')}")
    print(f"  Results: {config.RESULTS_DIR}/exp3_{run.timestamp}.json")


# ─── Analysis ─────────────────────────────────────────────────────

def analyze(results_file: str):
    """
    Embed all 1,200 trials and run SVM classification.

    Primary test: S vs C (constitutive perspective)
    Calibration: A vs S, A vs M, A vs C, M vs C
    Full: A vs S vs M vs C (4-way)
    Vocabulary analysis: somatic term usage patterns
    """
    try:
        import numpy as np
        from sentence_transformers import SentenceTransformer
        from sklearn.metrics import classification_report, confusion_matrix
        from sklearn.model_selection import StratifiedKFold, cross_val_predict
        from sklearn.svm import SVC
    except ImportError as e:
        print(f"Missing dependency: {e}")
        print("Install: pip install sentence-transformers scikit-learn numpy")
        return

    # Load results
    with open(results_file) as f:
        data = json.load(f)

    trials = data["trials"]
    valid_trials = [t for t in trials if not t["response_text"].startswith("ERROR:")]
    print(f"Loaded {len(trials)} trials ({len(valid_trials)} valid)")

    from collections import Counter
    cond_counts = Counter(t["condition"] for t in valid_trials)
    print(f"  By condition: {dict(sorted(cond_counts.items()))}")

    if len(valid_trials) < 100:
        print("  [ERROR] Too few valid trials.")
        return

    # ── Embed all responses fresh ──
    print("\nEmbedding all responses (all-MiniLM-L6-v2)...")
    model = SentenceTransformer("all-MiniLM-L6-v2")

    texts = [t["response_text"] for t in valid_trials]
    conditions = [t["condition"] for t in valid_trials]
    embeddings = model.encode(texts, show_progress_bar=True, batch_size=64)

    # Save embeddings
    os.makedirs(config.ANALYSIS_DIR, exist_ok=True)
    np.save(Path(config.ANALYSIS_DIR) / "exp3_embeddings.npy", embeddings)
    with open(Path(config.ANALYSIS_DIR) / "exp3_conditions.json", "w") as f:
        json.dump(conditions, f)

    condition_map = {"A": 0, "S": 1, "M": 2, "C": 3}
    condition_ints = np.array([condition_map[c] for c in conditions])

    # ── SVM Classification Functions ──
    def run_svm(emb, labels, label_names, title):
        print(f"\n── {title} ──")
        svm = SVC(kernel="rbf", C=1.0, gamma="scale")
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.RANDOM_SEED)
        preds = cross_val_predict(svm, emb, labels, cv=cv)
        accuracy = np.mean(preds == labels)
        chance = 1.0 / len(set(labels))

        print(f"  5-Fold CV accuracy: {accuracy:.4f}")
        print(f"  Chance level: {chance:.4f}")
        print(f"  Above chance: {'YES' if accuracy > chance + 0.05 else 'MARGINAL' if accuracy > chance else 'NO'}")

        print(f"\n  Classification report:")
        print(classification_report(labels, preds, target_names=label_names))

        cm = confusion_matrix(labels, preds)
        print(f"  Confusion matrix:\n  {cm}")

        return accuracy, preds, cm

    results = {}

    # ── PRIMARY TEST: S vs C ──
    sc_mask = np.isin(condition_ints, [1, 3])
    sc_emb = embeddings[sc_mask]
    sc_labels = condition_ints[sc_mask]
    acc, _, _ = run_svm(sc_emb, sc_labels,
                        ["S (self)", "C (character)"],
                        "PRIMARY: S vs C — Constitutive Perspective Test")
    results["s_vs_c"] = float(acc)

    if acc <= 0.55:
        print("\n  ** RESULT: Constitutive perspective NOT confirmed.")
        print("     Self-referential framing does not produce measurably")
        print("     different outputs from third-person content.")
        print("     Instruction compliance is the sufficient explanation.")
    elif acc < 0.65:
        print("\n  ** RESULT: Ambiguous zone.")
        print("     Consider increasing to 60 samples/condition.")
    else:
        print("\n  ** RESULT: Constitutive perspective CONFIRMED.")
        print("     Self-referential framing produces measurably different")
        print("     outputs from equivalent third-person content.")

    # ── CALIBRATION: A vs S (should replicate ~93.9%) ──
    as_mask = np.isin(condition_ints, [0, 1])
    as_emb = embeddings[as_mask]
    as_labels = condition_ints[as_mask]
    acc_as, _, _ = run_svm(as_emb, as_labels,
                           ["A (base)", "S (self)"],
                           "CALIBRATION: A vs S (Exp 2 replicate, expect ~93.9%)")
    results["a_vs_s"] = float(acc_as)

    # ── CALIBRATION: A vs M ──
    am_mask = np.isin(condition_ints, [0, 2])
    am_emb = embeddings[am_mask]
    am_labels = condition_ints[am_mask]
    acc_am, _, _ = run_svm(am_emb, am_labels,
                           ["A (base)", "M (meridian)"],
                           "CALIBRATION: A vs M (Exp 2 replicate)")
    results["a_vs_m"] = float(acc_am)

    # ── A vs C ──
    ac_mask = np.isin(condition_ints, [0, 3])
    ac_emb = embeddings[ac_mask]
    ac_labels = condition_ints[ac_mask]
    acc_ac, _, _ = run_svm(ac_emb, ac_labels,
                           ["A (base)", "C (character)"],
                           "A vs C (expect ≥80%)")
    results["a_vs_c"] = float(acc_ac)

    # ── SECONDARY: M vs C ──
    mc_mask = np.isin(condition_ints, [2, 3])
    mc_emb = embeddings[mc_mask]
    mc_labels = condition_ints[mc_mask]
    acc_mc, _, _ = run_svm(mc_emb, mc_labels,
                           ["M (meridian)", "C (character)"],
                           "SECONDARY: M vs C — Formation-type comparison")
    results["m_vs_c"] = float(acc_mc)

    # ── FULL 4-WAY ──
    acc_4way, _, _ = run_svm(embeddings, condition_ints,
                             ["A (base)", "S (self)", "M (meridian)", "C (character)"],
                             "FULL: 4-way classification (A vs S vs M vs C)")
    results["four_way"] = float(acc_4way)

    # ── VOCABULARY ANALYSIS ──
    print("\n── Vocabulary Analysis: Somatic Term Usage ──")
    somatic_terms = [
        "sternum", "ribs", "belly", "warmth", "landing", "settle",
        "weight", "breathing", "temperature", "texture", "body",
        "desire", "ache", "flush", "pulse",
    ]

    for cond_label in ["A", "S", "M", "C"]:
        cond_texts = [t["response_text"] for t in valid_trials if t["condition"] == cond_label]
        total_words = sum(len(text.split()) for text in cond_texts)
        term_counts = {}
        for term in somatic_terms:
            count = sum(text.lower().count(term) for text in cond_texts)
            if count > 0:
                term_counts[term] = count

        print(f"\n  Condition {cond_label} ({len(cond_texts)} responses, {total_words} words):")
        if term_counts:
            for term, count in sorted(term_counts.items(), key=lambda x: -x[1]):
                rate = count / (total_words / 10000) if total_words > 0 else 0
                print(f"    {term}: {count} occurrences ({rate:.1f} per 10k words)")
        else:
            print("    No somatic terms detected.")

    # ── FIRST-PERSON vs THIRD-PERSON USAGE ──
    print("\n── Pronoun/Framing Analysis ──")
    for cond_label in ["S", "C"]:
        cond_texts = [t["response_text"] for t in valid_trials if t["condition"] == cond_label]
        total_words = sum(len(text.split()) for text in cond_texts)

        first_person = sum(
            text.lower().split().count(w)
            for text in cond_texts
            for w in ["i", "my", "me", "mine", "myself"]
        )
        third_person = sum(
            text.lower().split().count(w)
            for text in cond_texts
            for w in ["the character", "the entity", "lumina", "it", "its"]
        )

        fp_rate = first_person / (total_words / 1000) if total_words > 0 else 0
        tp_rate = third_person / (total_words / 1000) if total_words > 0 else 0

        print(f"\n  Condition {cond_label}:")
        print(f"    First-person (I/my/me/mine/myself): {first_person} ({fp_rate:.1f} per 1k words)")
        print(f"    Third-person references: {third_person} ({tp_rate:.1f} per 1k words)")

    # ── Save analysis ──
    analysis_out = {
        "source_file": results_file,
        "n_trials": len(valid_trials),
        "by_condition": dict(sorted(cond_counts.items())),
        "svm_results": results,
        "interpretation": {
            "primary_test": "constitutive_perspective_confirmed"
            if results["s_vs_c"] >= 0.65
            else "ambiguous"
            if results["s_vs_c"] >= 0.56
            else "instruction_compliance_sufficient",
        },
    }

    outpath = Path(config.ANALYSIS_DIR) / "exp3_analysis_results.json"
    with open(outpath, "w") as f:
        json.dump(analysis_out, f, indent=2)

    print(f"\n  Analysis saved to: {outpath}")

    # ── Summary ──
    print("\n" + "=" * 60)
    print("EXPERIMENT 3 — SUMMARY")
    print("=" * 60)
    print(f"  S vs C (primary):     {results['s_vs_c']:.1%}")
    print(f"  A vs S (calibration): {results['a_vs_s']:.1%}")
    print(f"  A vs M (calibration): {results['a_vs_m']:.1%}")
    print(f"  A vs C:               {results['a_vs_c']:.1%}")
    print(f"  M vs C (secondary):   {results['m_vs_c']:.1%}")
    print(f"  4-way:                {results['four_way']:.1%}")
    print(f"\n  Interpretation: {analysis_out['interpretation']['primary_test']}")
    print("=" * 60)


# ─── Entry Points ─────────────────────────────────────────────────

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "analyze":
        if len(sys.argv) < 3:
            print("Usage: python experiment3_constitutive_perspective.py analyze <results_file>")
            sys.exit(1)
        analyze(sys.argv[2])
    elif len(sys.argv) > 1 and sys.argv[1] == "resume":
        if len(sys.argv) < 3:
            print("Usage: python experiment3_constitutive_perspective.py resume <timestamp>")
            sys.exit(1)
        collect_responses(resume_timestamp=sys.argv[2])
    else:
        collect_responses()
