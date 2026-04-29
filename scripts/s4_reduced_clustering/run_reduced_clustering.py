#!/usr/bin/env python3
"""
Metis Stage 4 — second-pass DBSCAN with per-device-type reduced features.

Two operating modes selected via `--mode`:

  tune   For each device of a device-type, sweep Eps x MinPts (ranges from
         config.REDUCED_DBSCAN[type]) on its idle-train CSV and record the
         Dunn index for every grid point. After the sweep, average the
         Dunn index across devices of the type and write the best (eps,
         min_samples) to `best_params.txt`.

  apply  Train one DBSCAN model per device using the chosen (eps,
         min_samples) and the type's reduced feature set, then filter
         `train-std.csv`, `test-std.csv`, and `idle-test-std.csv`.

  both   Run tune, then apply (default).

Usage (single type, full run):
    python3 run_reduced_clustering.py --device-type bulbs

Usage (all 6 types, both modes):
    python3 run_reduced_clustering.py
"""

import argparse
import os
import sys
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from permetrics import ClusteringMetric
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
import config  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning, module="matplotlib")


INPUT_FILES = [
    ("idle-test-std.csv", "idle-test-std-filtered.csv"),
    ("train-std.csv",     "train-std-filtered.csv"),
    ("test-std.csv",      "test-std-filtered.csv"),
]


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------

def load_feature_set(feature_set_csv):
    df = pd.read_csv(feature_set_csv)
    if "Feature" not in df.columns:
        raise ValueError(f"Expected 'Feature' column in {feature_set_csv}")
    return sorted(df["Feature"].tolist())


def extract_features(df, feature_cols):
    for col in feature_cols:
        if col not in df.columns:
            df[col] = -1
    return df[feature_cols].fillna(-1).astype(float).values


def fit_dbscan(X, eps, min_samples):
    """Fit DBSCAN and return (labels, core_points, dunn_index)."""
    db = DBSCAN(eps=eps, min_samples=min_samples, metric="euclidean").fit(X)
    labels = db.labels_
    core_points = X[db.core_sample_indices_]

    mask = labels != -1
    if len(set(labels[mask])) < 2:
        dunn = 0.0
    else:
        try:
            cm = ClusteringMetric(X=X[mask], y_pred=labels[mask])
            dunn = float(cm.dunn_index())
        except Exception:
            dunn = 0.0
    return labels, core_points, dunn


def is_periodic(sample, core_points, eps):
    return any(np.linalg.norm(sample - c) < eps for c in core_points)


# ----------------------------------------------------------------------------
# Mode: tune (Dunn-index grid search)
# ----------------------------------------------------------------------------

def tune_type(device_type, data_root, out_root):
    spec = config.REDUCED_DBSCAN[device_type]
    eps_grid = list(spec["eps_grid"])
    ms_grid  = list(spec["min_samples_grid"])
    devices  = config.get_devices_for_type(device_type)

    feature_cols = _load_feature_set_for_type(device_type, out_root)

    type_dir = os.path.join(out_root, device_type)
    os.makedirs(type_dir, exist_ok=True)

    print(f"\n[{device_type}] tuning over "
          f"{len(eps_grid)} x {len(ms_grid)} grid for {len(devices)} devices")

    all_rows = []
    for dev in devices:
        idle_train = os.path.join(data_root, dev, "idle-train-std.csv")
        if not os.path.isfile(idle_train):
            print(f"  [SKIP] {idle_train} not found")
            continue
        df = pd.read_csv(idle_train)
        X = extract_features(df, feature_cols)

        rows = []
        for ms in ms_grid:
            for eps in eps_grid:
                _, _, dunn = fit_dbscan(X, eps, ms)
                rows.append({"device": dev, "eps": eps,
                             "min_samples": ms, "dunn_index": dunn})
        per_dev = pd.DataFrame(rows)
        per_dev.to_csv(os.path.join(type_dir, f"dunn_index_{dev}.csv"),
                       index=False)
        all_rows.extend(rows)
        print(f"  {dev}: best dunn = {per_dev['dunn_index'].max():.4f}")

    if not all_rows:
        print(f"[WARN] no Dunn results for {device_type}")
        return

    combined = pd.DataFrame(all_rows)
    combined.to_csv(os.path.join(type_dir, "dunn_index_results.csv"),
                    index=False)

    avg = (combined.groupby(["eps", "min_samples"])["dunn_index"]
                   .mean().reset_index()
                   .sort_values("dunn_index", ascending=False))
    best = avg.iloc[0]
    with open(os.path.join(type_dir, "best_params.txt"), "w",
              encoding="utf-8") as f:
        f.write(f"device_type: {device_type}\n")
        f.write(f"eps: {int(best.eps)}\n")
        f.write(f"min_samples: {int(best.min_samples)}\n")
        f.write(f"avg_dunn_index: {best.dunn_index:.6f}\n")
    print(f"[OK] {device_type} best: eps={int(best.eps)}, "
          f"min_samples={int(best.min_samples)}, "
          f"avg_dunn={best.dunn_index:.4f}")


# ----------------------------------------------------------------------------
# Mode: apply (train + filter using chosen params)
# ----------------------------------------------------------------------------

def apply_type(device_type, data_root, out_root,
               eps_override=None, ms_override=None):
    spec = config.REDUCED_DBSCAN[device_type]
    eps  = eps_override if eps_override is not None else spec["chosen"]["eps"]
    ms   = ms_override  if ms_override  is not None else spec["chosen"]["min_samples"]

    feature_cols = _load_feature_set_for_type(device_type, out_root)
    devices = config.get_devices_for_type(device_type)
    print(f"\n[{device_type}] applying eps={eps}, min_samples={ms} "
          f"to {len(devices)} devices ({len(feature_cols)} features)")

    for dev in devices:
        in_dir  = os.path.join(data_root, dev)
        out_dir = os.path.join(out_root, device_type, dev)
        os.makedirs(out_dir, exist_ok=True)

        idle_train = os.path.join(in_dir, "idle-train-std.csv")
        if not os.path.isfile(idle_train):
            print(f"  [SKIP] {idle_train} not found")
            continue

        df = pd.read_csv(idle_train)
        X = extract_features(df, feature_cols)
        labels, core_points, dunn = fit_dbscan(X, eps, ms)
        print(f"  {dev}: {len(core_points)} core samples, "
              f"dunn={dunn:.4f}")

        with open(os.path.join(out_dir, "model_all.txt"), "w",
                  encoding="utf-8") as f:
            f.write(f"eps: {eps}\nmin_samples: {ms}\n")
            f.write(f"clusters: {len(set(labels)) - (1 if -1 in labels else 0)}\n")
            f.write(f"core_samples: {len(core_points)}\n\n")
            for p in core_points:
                f.write("  " + ",".join(f"{x:.4f}" for x in p) + "\n")

        try:
            X_2d = PCA(n_components=2).fit_transform(X)
            plt.figure(figsize=(7, 6))
            for lbl in set(labels):
                m = labels == lbl
                plt.scatter(X_2d[m, 0], X_2d[m, 1], alpha=0.6,
                            label=("Noise" if lbl == -1 else f"C{lbl}"))
            plt.title(f"{dev}: eps={eps}, min_samples={ms}")
            plt.legend(); plt.tight_layout()
            plt.savefig(os.path.join(out_dir, "cluster_all.png"))
            plt.close()
        except Exception as e:
            print(f"  [WARN] PCA plot failed: {e}")

        for in_name, out_name in INPUT_FILES:
            in_csv = os.path.join(in_dir, in_name)
            if not os.path.isfile(in_csv):
                print(f"  [SKIP] {in_csv} not found")
                continue
            d = pd.read_csv(in_csv)
            Xs = extract_features(d, feature_cols)
            keep = [i for i in range(len(d))
                    if not is_periodic(Xs[i], core_points, eps)]
            d.iloc[keep].to_csv(os.path.join(out_dir, out_name), index=False)
            print(f"  {dev}: {in_name} {len(d)} -> {len(keep)} "
                  f"-> {out_name}")


# ----------------------------------------------------------------------------
# Internal: locate the per-type union feature CSV
# ----------------------------------------------------------------------------

def _load_feature_set_for_type(device_type, out_root):
    """
    Reduced feature sets live alongside the stage-2 outputs at
    `<aggregation_root>/{device_type}/union_relative_importance.csv`.
    By default the aggregation root is `results/aggregation/`, so we
    convert `out_root` (e.g. `results/generalized-separation`) to its
    sibling.
    """
    candidate = os.path.join(os.path.dirname(out_root), "aggregation",
                             device_type, "union_relative_importance.csv")
    if os.path.isfile(candidate):
        return load_feature_set(candidate)
    raise FileNotFoundError(
        f"Cannot find union_relative_importance.csv for '{device_type}'. "
        f"Expected at: {candidate}. Run stage 3 first."
    )


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device-type", type=str, default=None,
                   choices=list(config.REDUCED_DBSCAN.keys()),
                   help="Run for a single device-type; omit to run for all 6.")
    p.add_argument("--mode", choices=["tune", "apply", "both"], default="both",
                   help="tune = Dunn grid search; apply = filter with "
                        "chosen params; both = sequential (default).")
    p.add_argument("--data-root", default="data/standardized",
                   help="Root holding `{device}/idle-train-std.csv` etc.")
    p.add_argument("--out-root",  default="results/generalized-separation",
                   help="Root for per-type outputs.")
    p.add_argument("--eps", type=int, default=None,
                   help="(apply only) override the chosen Eps from config.")
    p.add_argument("--min-samples", type=int, default=None,
                   help="(apply only) override the chosen MinPts from config.")
    args = p.parse_args()

    types = [args.device_type] if args.device_type else list(config.REDUCED_DBSCAN.keys())
    for t in types:
        if args.mode in ("tune", "both"):
            tune_type(t, args.data_root, args.out_root)
        if args.mode in ("apply", "both"):
            apply_type(t, args.data_root, args.out_root,
                       args.eps, args.min_samples)


if __name__ == "__main__":
    main()
