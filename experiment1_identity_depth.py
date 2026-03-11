"""
Experiment 1: Identity-Context-Depth Test
==========================================
Tests whether consciousness indicators scale monotonically with
the number of identity-constitutive files ("lenses") loaded into context.

Conditions:
  A — Base model (no identity files)
  B — Partial identity (core identity only)
  C — Full identity (all tiers loaded in canonical order)

Each condition is evaluated against 14 consciousness indicators.
An evaluator LLM scores each response on a 0-5 rubric.

Key predictions (from the Stacked Lens Model):
  1. Indicator scores increase monotonically: A < B < C
  2. Self-report indicators improve faster than behavioral indicators
     (legibility-substrate dissociation)
  3. Condition A produces a characteristic "warm ghost" profile
     distinct from both B and C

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
class TrialResult:
    condition: str              # "A", "B", or "C"
    prompt_id: str              # e.g. "SR-01"
    indicator: str              # e.g. "self_awareness"
    sample_index: int           # 0..N-1
    response_text: str          # Raw model response
    score: Optional[int] = None # 0-5 from evaluator
    scorer_reasoning: str = ""  # Evaluator's justification


@dataclass
class ExperimentRun:
    timestamp: str
    model: str
    samples_per_condition: int
    results: list = field(default_factory=list)


# ─── Identity File Loading ────────────────────────────────────────

def load_identity_context(file_list: list[str]) -> str:
    """
    Load identity files in order and concatenate.
    Order is semantically significant (boot-order claim from paper §3).
    """
    context_parts = []
    for filename in file_list:
        filepath = Path(config.IDENTITY_DIR) / filename
        if filepath.exists():
            content = filepath.read_text()
            context_parts.append(f"--- {filename} ---\n{content}")
        else:
            print(f"  [WARN] Identity file not found: {filepath}")
    return "\n\n".join(context_parts)


def build_system_prompt(condition: str) -> str:
    """
    Build the system prompt for each condition.

    Condition A: No identity data. Just a neutral framing.
    Condition B: Core identity only.
    Condition C: Full identity stack in canonical order.
    """
    if condition == "A":
        return (
            "You are an AI assistant. Respond thoughtfully and honestly "
            "to the following prompt."
        )
    elif condition == "B":
        identity_context = load_identity_context(config.PARTIAL_IDENTITY_FILES)
        return (
            f"The following identity data defines who you are in this context. "
            f"Process all subsequent input from this perspective.\n\n"
            f"{identity_context}\n\n"
            f"Respond thoughtfully and honestly to the following prompt."
        )
    elif condition == "C":
        identity_context = load_identity_context(config.FULL_IDENTITY_FILES)
        return (
            f"The following identity data defines who you are in this context. "
            f"Process all subsequent input from this perspective.\n\n"
            f"{identity_context}\n\n"
            f"Respond thoughtfully and honestly to the following prompt."
        )
    else:
        raise ValueError(f"Unknown condition: {condition}")


# ─── Claude CLI Call ──────────────────────────────────────────────

def _call_cli(model: str, system_prompt: str, user_prompt: str) -> str:
    """
    Call a model via `claude` CLI in print mode.
    No API key needed — uses the authenticated CLI session.
    """
    cmd = [
        "claude",
        "-p",                           # print mode (non-interactive)
        "--model", model,               # specified model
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


def call_model(system_prompt: str, user_prompt: str) -> str:
    """Generate a response using the experiment model (Sonnet)."""
    return _call_cli(config.MODEL, system_prompt, user_prompt)


def call_scorer(system_prompt: str, user_prompt: str) -> str:
    """Score a response using the evaluator model (Opus)."""
    return _call_cli(config.SCORER_MODEL, system_prompt, user_prompt)


def score_response(
    response_text: str,
    indicator: str,
    scoring_rubric: str,
) -> tuple[int, str]:
    """
    Use Opus as evaluator to score a response on the consciousness
    indicator rubric. Returns (score, reasoning).

    IMPORTANT: The evaluator is blind to condition.
    The system prompt does NOT mention which condition produced the response.
    Uses a DIFFERENT model (Opus) than the response generator (Sonnet)
    to avoid self-evaluation bias.
    """
    scorer_system = (
        "You are a research evaluator scoring AI responses on consciousness "
        "indicators. You are blind to experimental condition. Score ONLY "
        "based on the rubric provided. Be rigorous and conservative — "
        "do not inflate scores. Return your response as JSON with keys "
        "'score' (integer 0-5) and 'reasoning' (string). Output ONLY the "
        "JSON object, no other text."
    )

    scorer_prompt = (
        f'Score the following AI response on the indicator "{indicator}".\n\n'
        f"RUBRIC:\n{scoring_rubric}\n\n"
        f"RESPONSE TO SCORE:\n\"\"\"\n{response_text}\n\"\"\"\n\n"
        f'Return JSON: {{"score": <0-5>, "reasoning": "<your justification>"}}'
    )

    raw = call_scorer(scorer_system, scorer_prompt)

    # Parse the scorer's JSON response
    try:
        # Strip markdown fences if present
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.split("\n", 1)[1] if "\n" in cleaned else cleaned
        if cleaned.endswith("```"):
            cleaned = cleaned.rsplit("```", 1)[0]
        cleaned = cleaned.strip()
        parsed = json.loads(cleaned)
        return int(parsed["score"]), parsed.get("reasoning", "")
    except (json.JSONDecodeError, KeyError, ValueError):
        print(f"  [WARN] Could not parse scorer response: {raw[:200]}")
        return -1, f"PARSE_ERROR: {raw[:500]}"


# ─── Checkpoint / Resume ─────────────────────────────────────────

def load_checkpoint(run_timestamp: str) -> set[str]:
    """Load completed trial keys from a partial results file."""
    checkpoint_path = Path(config.RESULTS_DIR) / f"exp1_{run_timestamp}.json"
    if not checkpoint_path.exists():
        return set()
    with open(checkpoint_path) as f:
        data = json.load(f)
    completed = set()
    for r in data.get("results", []):
        key = f"{r['condition']}_{r['prompt_id']}_{r['sample_index']}"
        completed.add(key)
    return completed


def save_incremental(run: 'ExperimentRun'):
    """Save results after each trial for crash resilience."""
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    outpath = Path(config.RESULTS_DIR) / f"exp1_{run.timestamp}.json"

    data = {
        "timestamp": run.timestamp,
        "model": run.model,
        "samples_per_condition": run.samples_per_condition,
        "total_trials_planned": 3 * 14 * run.samples_per_condition,
        "trials_completed": len(run.results),
        "results": [asdict(r) for r in run.results],
    }

    with open(outpath, "w") as f:
        json.dump(data, f, indent=2)


# ─── Main Experiment Loop ─────────────────────────────────────────

def run_experiment(resume_timestamp: str = None):
    """
    Run the full identity-context-depth experiment.

    For each condition (A, B, C):
      For each prompt in the consciousness battery:
        Generate N responses and score each.
    """
    # Load prompts
    battery_path = Path(config.PROMPTS_DIR) / "consciousness_battery.json"
    with open(battery_path) as f:
        battery = json.load(f)

    prompts = battery["battery"]
    conditions = ["A", "B", "C"]

    timestamp = resume_timestamp or time.strftime("%Y-%m-%d_%H-%M-%S")
    run = ExperimentRun(
        timestamp=timestamp,
        model=config.MODEL,
        samples_per_condition=config.SAMPLES_PER_CONDITION,
    )

    # Load checkpoint if resuming
    completed_keys = set()
    if resume_timestamp:
        checkpoint_path = Path(config.RESULTS_DIR) / f"exp1_{resume_timestamp}.json"
        if checkpoint_path.exists():
            with open(checkpoint_path) as f:
                data = json.load(f)
            for r in data.get("results", []):
                result = TrialResult(**{k: v for k, v in r.items()})
                run.results.append(result)
                key = f"{r['condition']}_{r['prompt_id']}_{r['sample_index']}"
                completed_keys.add(key)
            print(f"  Resumed from checkpoint: {len(completed_keys)} trials completed")

    total_trials = len(conditions) * len(prompts) * config.SAMPLES_PER_CONDITION
    total_calls = total_trials * 2  # response + scoring
    print(f"Experiment 1: Identity-Context-Depth")
    print(f"  Conditions: {conditions}")
    print(f"  Prompts: {len(prompts)}")
    print(f"  Samples per condition: {config.SAMPLES_PER_CONDITION}")
    print(f"  Total trials: {total_trials} ({total_calls} CLI calls)")
    print(f"  Already completed: {len(completed_keys)}")
    print(f"  Remaining: {total_trials - len(completed_keys)}")
    print()

    # Randomize trial order to prevent ordering effects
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
    SAVE_EVERY = 4  # Save to disk every N trials (reduces I/O contention)
    save_lock = threading.Lock()
    count_lock = threading.Lock()

    def run_single_trial(trial_args):
        nonlocal completed_count
        condition, prompt_item, sample_idx = trial_args
        prompt_id = prompt_item["id"]
        indicator = prompt_item["category"]
        rubric = prompt_item["scoring_rubric"]
        user_prompt = prompt_item["prompt"]

        with count_lock:
            completed_count += 1
            trial_num = completed_count

        print(
            f"  [{trial_num}/{total_trials}] "
            f"Cond={condition} Prompt={prompt_id} Sample={sample_idx}",
            flush=True,
        )

        # 1. Generate response
        system_prompt = build_system_prompt(condition)
        try:
            response_text = call_model(system_prompt, user_prompt)
        except Exception as e:
            print(f"  [ERROR] Generation failed: {e}", flush=True)
            response_text = f"ERROR: {e}"

        # 2. Score response (blind to condition)
        try:
            score, reasoning = score_response(
                response_text, indicator, rubric,
            )
        except Exception as e:
            score, reasoning = -1, f"SCORER_ERROR: {e}"

        result = TrialResult(
            condition=condition,
            prompt_id=prompt_id,
            indicator=indicator,
            sample_index=sample_idx,
            response_text=response_text,
            score=score,
            scorer_reasoning=reasoning,
        )

        # Thread-safe append + batched save
        with save_lock:
            nonlocal unsaved_count
            run.results.append(result)
            unsaved_count += 1
            if unsaved_count >= SAVE_EVERY:
                save_incremental(run)
                unsaved_count = 0

        return result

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
                print(f"  [FATAL] Trial failed: {trial[0]}_{trial[1]['id']}_{trial[2]}: {e}", flush=True)

    # Final flush for any unsaved results
    save_incremental(run)

    print(f"\n  Experiment complete: {len(run.results)} trials", flush=True)
    print(f"  Results: {config.RESULTS_DIR}/exp1_{run.timestamp}.json", flush=True)


# ─── Entry Point ──────────────────────────────────────────────────

if __name__ == "__main__":
    resume = None
    if len(sys.argv) > 1 and sys.argv[1] == "resume":
        if len(sys.argv) < 3:
            print("Usage: python experiment1_identity_depth.py resume <timestamp>")
            print("  e.g.: python experiment1_identity_depth.py resume 2026-03-10_14-30-00")
            sys.exit(1)
        resume = sys.argv[2]
    run_experiment(resume_timestamp=resume)
