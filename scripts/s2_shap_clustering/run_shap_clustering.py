#!/usr/bin/env python3
"""
Metis Stage 2 — first-pass DBSCAN clustering + per-device SHAP profiling.

For each device:
  1. Trains a DBSCAN model on `idle-train-std.csv` over all 22 features.
  2. Filters `idle-test-std.csv`, `train-std.csv`, and `test-std.csv` by
     proximity to learned core points (periodic vs. non-periodic).
  3. Repeats the SHAP Sampling Explainer over `--folds` cross-validation
     runs and saves per-fold SHAP values, beeswarm and bar plots.
  4. Aggregates per-fold SHAP across folds into
     `mean_abs_shap_across_runs_{device}.csv` (Feature, Mean_Absolute_SHAP,
     Relative_Importance), which is the input expected by stage 3.

Usage (single device):
    python3 run_shap_clustering.py --device echoshow5

Usage (all configured devices):
    python3 run_shap_clustering.py
"""

import argparse
import os
import sys
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA

# Make `scripts/config.py` importable regardless of CWD.
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
import config  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning, module="matplotlib")


# Datasets to filter after the model is trained on idle-train.
INPUT_FILES = [
    ("idle-test-std.csv", "idle-test-std-filtered.csv"),
    ("train-std.csv",     "train-std-filtered.csv"),
    ("test-std.csv",      "test-std-filtered.csv"),
]


# ----------------------------------------------------------------------------
# Feature handling
# ----------------------------------------------------------------------------

def extract_features(df, feature_cols):
    """Pull a 22-column float matrix out of a standardized CSV."""
    for col in feature_cols:
        if col not in df.columns:
            df[col] = -1
    try:
        return df[feature_cols].fillna(-1).astype(float).values
    except ValueError as e:
        raise ValueError(f"Non-numeric data found in feature columns: {e}")


# ----------------------------------------------------------------------------
# DBSCAN training and periodic-membership test
# ----------------------------------------------------------------------------

def train_dbscan(idle_train_csv, eps, min_samples, feature_cols, out_dir):
    """Train DBSCAN on idle traffic and return its core-point matrix."""
    df = pd.read_csv(idle_train_csv)
    print(f"[OK] Loaded {len(df)} flowbursts from {idle_train_csv}")

    X = extract_features(df, feature_cols)
    print(f"[OK] Feature shape: {X.shape}")

    db = DBSCAN(eps=eps, min_samples=min_samples, metric="euclidean").fit(X)
    labels = db.labels_
    core_points = X[db.core_sample_indices_]
    print(f"[OK] DBSCAN: {len(set(labels)) - (1 if -1 in labels else 0)} "
          f"clusters, {len(core_points)} core samples")

    model_txt = os.path.join(out_dir, "model_all.txt")
    with open(model_txt, "w", encoding="utf-8") as f:
        f.write(f"Total clusters: {len(set(labels)) - (1 if -1 in labels else 0)}\n")
        f.write(f"Total core samples: {len(core_points)}\n\n")
        for p in core_points:
            f.write("  " + ",".join(f"{x:.4f}" for x in p) + "\n")

    # PCA scatter for sanity-checking
    try:
        X_2d = PCA(n_components=2).fit_transform(X)
        plt.figure(figsize=(7, 6))
        for lbl in set(labels):
            m = labels == lbl
            plt.scatter(X_2d[m, 0], X_2d[m, 1], alpha=0.6,
                        label=("Noise" if lbl == -1 else f"Cluster {lbl}"))
        plt.title("First-pass DBSCAN clustering")
        plt.xlabel("PCA 1"); plt.ylabel("PCA 2")
        plt.legend(); plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "cluster_all.png"))
        plt.close()
    except Exception as e:
        print(f"[WARN] Could not plot PCA clusters: {e}")

    return core_points


def is_periodic(sample, core_points, eps):
    return any(np.linalg.norm(sample - c) < eps for c in core_points)


def make_predictor(core_points, eps):
    """Return a closure usable as the SHAP model: 0 = periodic, 1 = event."""
    def predict(Xtest):
        Xtest = np.array(Xtest, dtype=float)
        return np.array([[0 if is_periodic(x, core_points, eps) else 1]
                         for x in Xtest])
    return predict


# ----------------------------------------------------------------------------
# Filtering + SHAP per fold
# ----------------------------------------------------------------------------

def apply_filter_and_shap(input_csv, output_csv, core_points, eps,
                          feature_cols, out_dir, fold):
    """Filter periodic flowbursts and compute SHAP for one CV fold."""
    df = pd.read_csv(input_csv)
    X = extract_features(df, feature_cols)

    keep = [i for i in range(len(df))
            if not is_periodic(X[i], core_points, eps)]
    filtered = df.iloc[keep]
    filtered.to_csv(os.path.join(out_dir, f"{fold}{output_csv}"), index=False)
    print(f"[OK] {os.path.basename(input_csv)} -> {output_csv} "
          f"({len(df)} -> {len(filtered)}) [fold {fold}]")

    background  = shap.sample(X, 100)
    test_sample = shap.sample(X, 50)

    explainer   = shap.explainers.Sampling(make_predictor(core_points, eps),
                                           background)
    shap_values = explainer(test_sample)
    shap_values.feature_names = feature_cols

    pd.DataFrame(shap_values.values, columns=feature_cols).to_csv(
        os.path.join(out_dir, f"shap_values_{output_csv}_{fold}.csv"),
        index=False,
    )

    plt.figure(constrained_layout=True)
    shap.plots.beeswarm(shap_values, max_display=22, show=False)
    plt.savefig(os.path.join(out_dir,
                             f"SHAP_beeswarm_plot_{output_csv}_{fold}.png"))
    plt.close()

    plt.figure(constrained_layout=True)
    shap.plots.bar(shap_values, max_display=22, show=False)
    plt.savefig(os.path.join(out_dir,
                             f"SHAP_bar_plot_{output_csv}_{fold}.png"))
    plt.close()


# ----------------------------------------------------------------------------
# Cross-fold aggregation
# ----------------------------------------------------------------------------

def aggregate_shap_across_folds(device, feature_cols, out_dir):
    """
    Combine per-fold `shap_values_*.csv` into one device-level summary.

    Produces `mean_abs_shap_across_runs_{device}.csv` with columns
    Feature, Mean_Absolute_SHAP, Relative_Importance — the file consumed
    by stages 1.2 and 3.
    """
    fold_files = []
    for _, out_csv in INPUT_FILES:
        fold_files += [
            os.path.join(out_dir, f)
            for f in os.listdir(out_dir)
            if f.startswith(f"shap_values_{out_csv}_") and f.endswith(".csv")
        ]

    if not fold_files:
        print(f"[WARN] No per-fold SHAP files found in {out_dir}; "
              "skipping aggregation")
        return

    abs_means = []
    for f in fold_files:
        df = pd.read_csv(f)
        df = df.reindex(columns=feature_cols, fill_value=0.0)
        abs_means.append(df.abs().mean(axis=0))

    mean_abs = pd.concat(abs_means, axis=1).mean(axis=1)
    rel_imp  = mean_abs / mean_abs.max() if mean_abs.max() > 0 else mean_abs

    summary = pd.DataFrame({
        "Feature":             feature_cols,
        "Mean_Absolute_SHAP":  mean_abs.values,
        "Relative_Importance": rel_imp.values,
    }).sort_values("Mean_Absolute_SHAP", ascending=False)

    out_csv = os.path.join(out_dir, f"mean_abs_shap_across_runs_{device}.csv")
    summary.to_csv(out_csv, index=False)
    print(f"[OK] Aggregated {len(fold_files)} fold files -> {out_csv}")

    # Bar plot of relative importance
    try:
        plt.figure(figsize=(7, 6))
        plt.barh(summary["Feature"][::-1], summary["Relative_Importance"][::-1])
        plt.xlabel("Relative Importance")
        plt.title(f"Mean |SHAP| (relative) — {device}")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"mean_abs_shap_bar_{device}.png"))
        plt.close()
    except Exception as e:
        print(f"[WARN] Could not plot SHAP bar: {e}")


# ----------------------------------------------------------------------------
# Per-device driver
# ----------------------------------------------------------------------------

def run_device(device, data_root, out_root, folds, eps, min_samples):
    print(f"\n{'='*60}\nDEVICE: {device}\n{'='*60}")
    data_dir = os.path.join(data_root, device)
    out_dir  = os.path.join(out_root, device)
    os.makedirs(out_dir, exist_ok=True)

    idle_train = os.path.join(data_dir, "idle-train-std.csv")
    if not os.path.isfile(idle_train):
        print(f"[SKIP] {idle_train} not found")
        return

    eps_used = eps if eps is not None else config.first_pass_eps(device)
    print(f"[CFG] eps={eps_used}, min_samples={min_samples}, folds={folds}")

    feature_cols = [c for c in config.FULL_FEATURE_COLS]
    core_points  = train_dbscan(idle_train, eps_used, min_samples,
                                feature_cols, out_dir)

    for fold in range(folds):
        for in_name, out_name in INPUT_FILES:
            in_csv = os.path.join(data_dir, in_name)
            if not os.path.isfile(in_csv):
                print(f"[SKIP] {in_csv} not found")
                continue
            apply_filter_and_shap(in_csv, out_name, core_points, eps_used,
                                  feature_cols, out_dir, fold)

    aggregate_shap_across_folds(device, feature_cols, out_dir)


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", type=str, default=None,
                   help="Run for a single device; omit to run for all configured devices.")
    p.add_argument("--data-root", default="data/standardized",
                   help="Root holding `{device}/idle-train-std.csv` etc.")
    p.add_argument("--out-root", default="results/separation-SHAP",
                   help="Root for per-device outputs.")
    p.add_argument("--folds", type=int, default=10,
                   help="Number of CV folds for SHAP (default: 10).")
    p.add_argument("--eps", type=float, default=None,
                   help="Override first-pass DBSCAN eps "
                        "(default: per-device value from config.py).")
    p.add_argument("--min-samples", type=int,
                   default=config.FIRST_PASS_MIN_SAMPLES,
                   help=f"DBSCAN min_samples "
                        f"(default: {config.FIRST_PASS_MIN_SAMPLES}).")
    args = p.parse_args()

    devices = [args.device] if args.device else config.all_devices()
    for dev in devices:
        run_device(dev, args.data_root, args.out_root,
                   args.folds, args.eps, args.min_samples)


if __name__ == "__main__":
    main()
