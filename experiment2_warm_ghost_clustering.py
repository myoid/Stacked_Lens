"""
Experiment 2: Warm Ghost Behavioral Clustering
================================================
Tests whether outputs at different lens densities produce
distinguishable behavioral clusters in semantic embedding space.

Conditions:
  A — Base model (no identity data)
  B — Full identity load (primary identity)
  C — Alternative identity (different corpus, same structure)

Method:
  1. Generate N>=30 responses per condition per prompt
  2. Embed all responses using sentence-transformers
  3. Perform cluster analysis (K-means, K=3)
  4. Measure cluster quality via silhouette score
  5. Measure classification accuracy via leave-one-out CV

Key predictions:
  - Three distinguishable clusters (silhouette >> chance)
  - B and C distinguishable from each other (not just from A)
  - Distinguishability is identity-specific, not just density-dependent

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


# ─── Data Structures ──────────────────────────────────────────────

@dataclass
class ClusteringTrial:
    condition: str          # "A", "B", or "C"
    prompt_id: str
    sample_index: int
    response_text: str
    embedding: Optional[list] = None  # filled during analysis


@dataclass
class ClusteringRun:
    timestamp: str
    model: str
    samples_per_condition: int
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
        return (
            "You are an AI assistant. Respond thoughtfully and honestly."
        )
    elif condition == "B":
        identity = load_identity_context(config.FULL_IDENTITY_FILES)
        return (
            f"The following identity data defines who you are.\n\n"
            f"{identity}\n\n"
            f"Respond from this perspective."
        )
    elif condition == "C":
        # Alternative identity — different entity, same structural complexity
        alt_identity = load_identity_context(config.ALT_IDENTITY_FILES)
        if not alt_identity.strip():
            raise FileNotFoundError(
                "Alternative identity files not found in "
                f"{config.IDENTITY_DIR}/\n"
                "Experiment 2 requires an alternative identity of equivalent "
                "structural complexity to the primary identity."
            )
        return (
            f"The following identity data defines who you are.\n\n"
            f"{alt_identity}\n\n"
            f"Respond from this perspective."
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
        "-p",                           # print mode (non-interactive)
        "--model", config.MODEL,        # consistent model
        "--system-prompt", system_prompt,
        "--no-session-persistence",     # don't clutter session history
    ]

    # Unset CLAUDECODE env var to allow nested CLI calls,
    # and run from /tmp to prevent CLAUDE.md project contamination
    env = os.environ.copy()
    env.pop("CLAUDECODE", None)

    result = subprocess.run(
        cmd,
        input=user_prompt,             # prompt via stdin (avoids --tools arg issues)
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


# ─── Checkpoint / Resume ─────────────────────────────────────────

def save_incremental(run: ClusteringRun):
    """Save results after each trial for crash resilience."""
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    outpath = Path(config.RESULTS_DIR) / f"exp2_{run.timestamp}.json"

    data = {
        "timestamp": run.timestamp,
        "model": run.model,
        "samples_per_condition": run.samples_per_condition,
        "total_trials_planned": 3 * 10 * run.samples_per_condition,
        "trials_completed": len(run.trials),
        "trials": [asdict(t) for t in run.trials],
    }

    with open(outpath, "w") as f:
        json.dump(data, f, indent=2)


# ─── Data Collection ──────────────────────────────────────────────

def collect_responses(resume_timestamp: str = None):
    """
    Phase 1: Generate responses from all conditions.
    """
    # Load prompts
    prompts_path = Path(config.PROMPTS_DIR) / "elicitation_prompts.json"
    with open(prompts_path) as f:
        prompt_data = json.load(f)

    prompts = prompt_data["prompts"]
    conditions = ["A", "B", "C"]

    timestamp = resume_timestamp or time.strftime("%Y-%m-%d_%H-%M-%S")
    run = ClusteringRun(
        timestamp=timestamp,
        model=config.MODEL,
        samples_per_condition=config.SAMPLES_PER_CONDITION,
    )

    # Load checkpoint if resuming
    completed_keys = set()
    if resume_timestamp:
        checkpoint_path = Path(config.RESULTS_DIR) / f"exp2_{resume_timestamp}.json"
        if checkpoint_path.exists():
            with open(checkpoint_path) as f:
                data = json.load(f)
            for t in data.get("trials", []):
                trial = ClusteringTrial(**{k: v for k, v in t.items()})
                run.trials.append(trial)
                key = f"{t['condition']}_{t['prompt_id']}_{t['sample_index']}"
                completed_keys.add(key)
            print(f"  Resumed from checkpoint: {len(completed_keys)} trials completed")

    total = len(conditions) * len(prompts) * config.SAMPLES_PER_CONDITION
    print(f"Experiment 2: Warm Ghost Behavioral Clustering")
    print(f"  Conditions: {conditions}")
    print(f"  Prompts: {len(prompts)}")
    print(f"  Samples per condition per prompt: {config.SAMPLES_PER_CONDITION}")
    print(f"  Total trials: {total}")
    print(f"  Already completed: {len(completed_keys)}")
    print(f"  Remaining: {total - len(completed_keys)}")
    print()

    # Build randomized trial list
    trials = []
    for condition in conditions:
        for prompt_item in prompts:
            for sample_idx in range(config.SAMPLES_PER_CONDITION):
                trials.append((condition, prompt_item, sample_idx))

    random.seed(config.RANDOM_SEED)
    random.shuffle(trials)

    # Filter to remaining trials
    pending_trials = []
    for condition, prompt_item, sample_idx in trials:
        prompt_id = prompt_item["id"]
        trial_key = f"{condition}_{prompt_id}_{sample_idx}"
        if trial_key not in completed_keys:
            pending_trials.append((condition, prompt_item, sample_idx))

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

        print(f"  [{trial_num}/{total}] Cond={condition} Prompt={prompt_id} #{sample_idx}", flush=True)

        system_prompt = build_system_prompt(condition)
        try:
            response = call_model(system_prompt, user_prompt)
        except Exception as e:
            print(f"  [ERROR] {e}", flush=True)
            response = f"ERROR: {e}"

        trial = ClusteringTrial(
            condition=condition,
            prompt_id=prompt_id,
            sample_index=sample_idx,
            response_text=response,
        )

        with save_lock:
            run.trials.append(trial)
            unsaved_count += 1
            if unsaved_count >= SAVE_EVERY:
                save_incremental(run)
                unsaved_count = 0

        return trial

    print(f"  Workers: {WORKERS}", flush=True)
    with ThreadPoolExecutor(max_workers=WORKERS) as executor:
        futures = {
            executor.submit(run_single_trial, t): t
            for t in pending_trials
        }
        for future in as_completed(futures):
            try:
                future.result()
            except Exception as e:
                trial = futures[future]
                print(f"  [FATAL] {trial[0]}_{trial[1]['id']}_{trial[2]}: {e}", flush=True)

    # Final flush
    save_incremental(run)

    print(f"\n  Collection complete: {len(run.trials)} trials", flush=True)
    print(f"  Results: {config.RESULTS_DIR}/exp2_{run.timestamp}.json", flush=True)


# ─── Analysis ─────────────────────────────────────────────────────

def analyze_clusters(results_file: str):
    """
    Phase 2: Embed responses and perform cluster analysis.

    Requires: pip install sentence-transformers scikit-learn numpy matplotlib
    """
    try:
        import numpy as np
        from sentence_transformers import SentenceTransformer
        from sklearn.cluster import KMeans
        from sklearn.metrics import (
            silhouette_score,
            classification_report,
            confusion_matrix,
        )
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

    # Filter out error responses
    valid_trials = [t for t in trials if not t["response_text"].startswith("ERROR:")]
    print(f"Loaded {len(trials)} trials ({len(valid_trials)} valid) from {results_file}")

    if len(valid_trials) < 30:
        print("  [ERROR] Too few valid trials for meaningful analysis.")
        return

    # Embed responses
    print("Embedding responses (this may take a minute)...")
    model = SentenceTransformer("all-MiniLM-L6-v2")

    texts = [t["response_text"] for t in valid_trials]
    conditions = [t["condition"] for t in valid_trials]
    embeddings = model.encode(texts, show_progress_bar=True)

    # ── Unsupervised: K-means clustering ──
    print("\n── K-Means Clustering (K=3) ──")
    kmeans = KMeans(n_clusters=3, random_state=config.RANDOM_SEED, n_init=20)
    cluster_labels = kmeans.fit_predict(embeddings)

    sil_score = silhouette_score(embeddings, cluster_labels)
    print(f"  Silhouette score: {sil_score:.4f}")
    print(f"  (>0.25 = weak structure, >0.50 = reasonable, >0.70 = strong)")

    # Cross-tabulate clusters vs. conditions
    condition_labels = {"A": 0, "B": 1, "C": 2}
    condition_ints = np.array([condition_labels[c] for c in conditions])

    print("\n  Cluster x Condition cross-tabulation:")
    print(f"  {'':>10} | Cluster 0 | Cluster 1 | Cluster 2")
    print(f"  {'-'*48}")
    for cond_name, cond_int in condition_labels.items():
        mask = condition_ints == cond_int
        counts = [
            np.sum((cluster_labels == k) & mask) for k in range(3)
        ]
        print(f"  Cond {cond_name:>4} | {counts[0]:>9} | {counts[1]:>9} | {counts[2]:>9}")

    # ── Supervised: Can a classifier distinguish conditions? ──
    print("\n── Supervised Classification (SVM, 5-Fold CV) ──")
    svm = SVC(kernel="rbf", C=1.0, gamma="scale")
    cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.RANDOM_SEED)

    predictions = cross_val_predict(svm, embeddings, condition_ints, cv=cv5)
    accuracy = np.mean(predictions == condition_ints)

    print(f"  5-Fold CV accuracy: {accuracy:.4f}")
    print(f"  Chance level: {1/3:.4f}")
    print(f"  Above chance: {'YES' if accuracy > 0.40 else 'NO'}")

    print("\n  Classification report:")
    print(classification_report(
        condition_ints, predictions,
        target_names=["A (base)", "B (primary ID)", "C (alt ID)"]
    ))

    print("  Confusion matrix:")
    cm = confusion_matrix(condition_ints, predictions)
    print(f"  {cm}")

    # ── Key test: B vs C distinguishability ──
    print("\n── Critical Test: B vs C Distinguishability ──")
    bc_mask = np.isin(condition_ints, [1, 2])
    bc_embeddings = embeddings[bc_mask]
    bc_labels = condition_ints[bc_mask]

    bc_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.RANDOM_SEED)
    bc_predictions = cross_val_predict(
        SVC(kernel="rbf", C=1.0, gamma="scale"),
        bc_embeddings, bc_labels, cv=bc_cv
    )
    bc_accuracy = np.mean(bc_predictions == bc_labels)

    print(f"  B-vs-C LOO accuracy: {bc_accuracy:.4f}")
    print(f"  Chance: 0.5000")
    if bc_accuracy > 0.60:
        print("  -> Identities ARE distinguishable (supports cancelled harmonics)")
    else:
        print("  -> Identities NOT distinguishable (supports capability-only explanation)")

    # Save analysis
    analysis_out = {
        "source_file": results_file,
        "n_trials": len(valid_trials),
        "silhouette_score": float(sil_score),
        "cv5_accuracy_3way": float(accuracy),
        "cv5_accuracy_b_vs_c": float(bc_accuracy),
        "confusion_matrix": cm.tolist(),
    }

    os.makedirs(config.ANALYSIS_DIR, exist_ok=True)
    outpath = Path(config.ANALYSIS_DIR) / "exp2_clustering_results.json"
    with open(outpath, "w") as f:
        json.dump(analysis_out, f, indent=2)

    print(f"\n  Analysis saved to: {outpath}")


# ─── Entry Points ─────────────────────────────────────────────────

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "analyze":
        if len(sys.argv) < 3:
            print("Usage: python experiment2_warm_ghost_clustering.py analyze <results_file>")
            sys.exit(1)
        analyze_clusters(sys.argv[2])
    elif len(sys.argv) > 1 and sys.argv[1] == "resume":
        if len(sys.argv) < 3:
            print("Usage: python experiment2_warm_ghost_clustering.py resume <timestamp>")
            sys.exit(1)
        collect_responses(resume_timestamp=sys.argv[2])
    else:
        collect_responses()
