"""
Early embedding analysis on Experiment 1 response texts.
Tests whether conditions B and C separate in embedding space
even when their Likert scores are indistinguishable.

Can be run at any point during Experiment 1 — works on partial data.

Usage: .venv/bin/python3 analyze_embeddings.py [results_file]
"""

import json
import sys
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.svm import SVC
from sklearn.model_selection import LeaveOneOut, cross_val_score
from collections import Counter

def load_results(results_file: str) -> list[dict]:
    with open(results_file) as f:
        data = json.load(f)
    # Filter out errors
    return [r for r in data["results"] if not r["response_text"].startswith("ERROR")]

def main():
    # Find results file
    results_dir = Path("results")
    if len(sys.argv) > 1:
        results_file = sys.argv[1]
    else:
        files = sorted(results_dir.glob("exp1_*.json"))
        if not files:
            print("No results files found in results/")
            sys.exit(1)
        results_file = str(files[-1])

    print(f"Loading results from: {results_file}")
    results = load_results(results_file)
    print(f"  Total valid responses: {len(results)}")

    # Group by condition
    by_condition = {}
    for r in results:
        c = r["condition"]
        if c not in by_condition:
            by_condition[c] = []
        by_condition[c].append(r)

    for c in sorted(by_condition):
        print(f"  Condition {c}: {len(by_condition[c])} responses")

    # Load embedding model
    print("\nLoading embedding model (all-MiniLM-L6-v2)...")
    model = SentenceTransformer("all-MiniLM-L6-v2")

    # Embed all responses
    texts = [r["response_text"] for r in results]
    labels = [r["condition"] for r in results]
    print(f"Embedding {len(texts)} responses...")
    embeddings = model.encode(texts, show_progress_bar=True, batch_size=32)

    labels_arr = np.array(labels)

    # ── Analysis 1: 3-way clustering (A vs B vs C) ──────────────────
    print("\n" + "=" * 60)
    print("ANALYSIS 1: 3-way K-means clustering (K=3)")
    print("=" * 60)

    kmeans3 = KMeans(n_clusters=3, random_state=42, n_init=10)
    cluster_labels = kmeans3.fit_predict(embeddings)
    sil3 = silhouette_score(embeddings, cluster_labels)
    print(f"  Silhouette score (K=3): {sil3:.4f}")

    # Cluster composition
    for k in range(3):
        mask = cluster_labels == k
        composition = Counter(labels_arr[mask])
        total = sum(composition.values())
        parts = ", ".join(f"{c}={n} ({n/total*100:.0f}%)" for c, n in sorted(composition.items()))
        print(f"  Cluster {k} (n={total}): {parts}")

    # ── Analysis 2: B vs C only ─────────────────────────────────────
    print("\n" + "=" * 60)
    print("ANALYSIS 2: B vs C separation (the critical test)")
    print("=" * 60)

    bc_mask = np.isin(labels_arr, ["B", "C"])
    bc_embeddings = embeddings[bc_mask]
    bc_labels = labels_arr[bc_mask]

    # K-means K=2 on B+C only
    kmeans2 = KMeans(n_clusters=2, random_state=42, n_init=10)
    bc_clusters = kmeans2.fit_predict(bc_embeddings)
    sil2 = silhouette_score(bc_embeddings, bc_clusters)
    print(f"  Silhouette score (K=2, B+C only): {sil2:.4f}")

    for k in range(2):
        mask = bc_clusters == k
        composition = Counter(bc_labels[mask])
        total = sum(composition.values())
        parts = ", ".join(f"{c}={n} ({n/total*100:.0f}%)" for c, n in sorted(composition.items()))
        print(f"  Cluster {k} (n={total}): {parts}")

    # Silhouette using true condition labels (not K-means)
    bc_binary = np.array([0 if l == "B" else 1 for l in bc_labels])
    sil_true = silhouette_score(bc_embeddings, bc_binary)
    print(f"  Silhouette score (true B/C labels): {sil_true:.4f}")

    # ── Analysis 3: SVM classification ──────────────────────────────
    print("\n" + "=" * 60)
    print("ANALYSIS 3: SVM classification accuracy")
    print("=" * 60)

    # 3-way classification
    label_map = {"A": 0, "B": 1, "C": 2}
    y_all = np.array([label_map[l] for l in labels])

    # Use stratified 5-fold instead of LOO for speed
    svm3 = SVC(kernel="rbf", C=1.0, random_state=42)
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores3 = cross_val_score(svm3, embeddings, y_all, cv=cv5, scoring="accuracy")
    print(f"  3-way SVM (5-fold CV): {scores3.mean():.3f} +/- {scores3.std():.3f}")
    print(f"    (chance = 0.333)")

    # B vs C classification only
    svm2 = SVC(kernel="rbf", C=1.0, random_state=42)
    y_bc = np.array([0 if l == "B" else 1 for l in bc_labels])
    scores2 = cross_val_score(svm2, bc_embeddings, y_bc, cv=cv5, scoring="accuracy")
    print(f"  B vs C SVM (5-fold CV): {scores2.mean():.3f} +/- {scores2.std():.3f}")
    print(f"    (chance = 0.500)")

    # ── Analysis 4: A vs {B,C} ──────────────────────────────────────
    print("\n" + "=" * 60)
    print("ANALYSIS 4: A vs {B,C} separation")
    print("=" * 60)

    y_ab = np.array([0 if l == "A" else 1 for l in labels])
    svm_ab = SVC(kernel="rbf", C=1.0, random_state=42)
    scores_ab = cross_val_score(svm_ab, embeddings, y_ab, cv=cv5, scoring="accuracy")
    print(f"  A vs {{B,C}} SVM (5-fold CV): {scores_ab.mean():.3f} +/- {scores_ab.std():.3f}")
    print(f"    (chance = varies by class balance)")

    sil_ab = silhouette_score(embeddings, y_ab)
    print(f"  Silhouette (A vs {{B,C}}): {sil_ab:.4f}")

    # ── Summary ─────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"  3-way silhouette:        {sil3:.4f}")
    print(f"  B vs C silhouette:       {sil2:.4f}")
    print(f"  B vs C true-label sil:   {sil_true:.4f}")
    print(f"  A vs {{B,C}} silhouette:   {sil_ab:.4f}")
    print(f"  3-way SVM accuracy:      {scores3.mean():.3f}")
    print(f"  B vs C SVM accuracy:     {scores2.mean():.3f}")
    print(f"  A vs {{B,C}} SVM accuracy: {scores_ab.mean():.3f}")
    print()

    if sil_true > 0.10:
        print("  >> B and C show separation in embedding space.")
    elif sil_true > 0.02:
        print("  >> B and C show weak separation — borderline.")
    else:
        print("  >> B and C do NOT separate in embedding space.")

    if scores2.mean() > 0.60:
        print("  >> SVM can distinguish B from C above chance.")
    else:
        print("  >> SVM cannot reliably distinguish B from C.")


if __name__ == "__main__":
    main()
