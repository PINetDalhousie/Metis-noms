#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Single-folder BehavIoT classifier (MULTICLASS RandomForest, flow-level metrics only)
+ multiclass confusion matrices (CSV + PNG) and report #events in test.

Reads FOUR CSVs from the SAME folder as this script. Accepts common variants:
  - train-filtered-std.csv   OR   train-std-filtered.csv
  - test-filtered-std.csv    OR   test-std-filtered.csv
  - idle-2021-train-std.csv  OR   idle-train-std.csv
  - idle-2021-test-filtered-std.csv  OR  idle-test-filtered-std.csv  OR  idle-test-std-filtered.csv

Outputs (relative to the script folder):
  - ./output/result_rf.txt
  - ./output/flow_confusion_counts_no000.csv
  - ./output/flow_confusion_rownorm_no000.csv
  - ./output/<DEVICE_NAME>_flow_confusion_counts_no000.png
  - ./output/<DEVICE_NAME>_flow_confusion_rownorm_no000.png
  - ./rf/rf_multiclass.model
  - ./rf/label_list.txt

Insertion experiment (22-feature RF, SHAP vs Random baseline):
  - ./output/insertion_auc_vs_features_<DEVICE_NAME>.csv
  - ./output/insertion_auc_shap_vs_random_<DEVICE_NAME>.png
"""

import os
import pickle
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    roc_auc_score,
)

DEVICE_NAME = "smartthings-hub"

# only used to save PNG heatmaps; CSVs are always written.
try:
    import matplotlib.pyplot as plt

    MATPLOTLIB_OK = True
except Exception:
    MATPLOTLIB_OK = False

# =========================
# Config
# =========================
RANDOM_STATE = 100
N_ESTIMATORS = 100
MIN_IDLE_NEG = 30   # minimum idle negatives sampled into training (undersampling cap)
NON_FEATURE_COLS = ["device", "state", "event", "start_time", "protocol", "hosts"]

# All 22 candidate flow-level features present in the CSVs (numeric only).
FULL_FEATURE_COLS_22 = [
    "meanBytes",
    "minBytes",
    "maxBytes",
    "medAbsDev",
    "skewLength",
    "kurtosisLength",
    "meanTBP",
    "varTBP",
    "medianTBP",
    "kurtosisTBP",
    "skewTBP",
    "network_total",
    "network_in",
    "network_out",
    "network_external",
    "network_local",
    "network_in_local",
    "network_out_local",
    "meanBytes_out_external",
    "meanBytes_in_external",
    "meanBytes_out_local",
    "meanBytes_in_local",
]

# SHAP ranking of the 22 features (high -> low mean |SHAP|),

SHAP_ORDER_22 = [
    "skewTBP",
    "meanBytes",
    "meanBytes_in_external",
    "skewLength",
    "network_in",
    "meanBytes_out_external",
    "network_out",
    "kurtosisTBP",
    "medAbsDev",
    "network_total",
    "meanTBP",
    "network_external",
    "kurtosisLength",
    "maxBytes",
    "minBytes",
    "varTBP",
    "medianTBP",
    "network_out_local",
    "network_local",
    "meanBytes_out_local",
    "meanBytes_in_local",
    "network_in_local",
]

# Toggle whether to run the insertion AUC-vs-features experiment.
RUN_INSERTION_TEST = True

# Fixed 19-feature schema for the main classifier
FEATURE_COLS = [
    "skewTBP",
    'meanBytes',
    'meanBytes_in_external',
    'skewLength',
    'network_in',
    'meanBytes_out_external',
    'network_out',
    'kurtosisTBP',
    'medAbsDev',
    'network_total',
    'meanTBP',
    'network_external',
    'kurtosisLength',
    'maxBytes',
    'minBytes',
    'varTBP',
    'medianTBP',
    'network_out_local',
    'meanBytes_out_local', 
]

# Label to exclude from confusion matrices
IGNORE_LABEL_IN_CM = "000"

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)


# -----------------------------
# Helpers
# -----------------------------
def here(*parts):
    """Path relative to this script."""
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), *parts)


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path


def find_first_existing(candidates):
    """Return the first existing path from a list of filenames (relative to script dir)."""
    for name in candidates:
        p = here(name)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"None of the candidate files exist: {candidates}")


def normalize_cols_to_str(df):
    """Ensure all column names are strings."""
    df = df.copy()
    df.columns = [str(c) for c in df.columns]
    return df


def infer_feature_cols_from_train(train_df):
    """Infer feature columns by dropping NON_FEATURE_COLS if FEATURE_COLS is empty."""
    return [c for c in train_df.columns if c not in NON_FEATURE_COLS]


def safe_feature_matrix(df, feature_cols):
    """Return df[feature_cols] as a numpy array, filling missing cols with 0."""
    df = df.copy()
    for c in feature_cols:
        if c not in df.columns:
            df[c] = 0.0
    return df[feature_cols].to_numpy(dtype=float)


def multiclass_per_label_binary_stats(y_true, y_pred, labels):
    """
    For each class L in labels, treat L vs non-L as a binary problem and compute:
      - F1 (binary)
      - accuracy (binary)
      - FNR rate and FN count (based on confusion matrix).
    Returns dict[label] -> {f1, acc, fnr_rate, fn_count}
    """
    stats = {}
    for L in labels:
        y_true_bin = (y_true == L).astype(int)
        y_pred_bin = (y_pred == L).astype(int)

        f1 = precision_recall_fscore_support(
            y_true_bin,
            y_pred_bin,
            average="binary",
            zero_division=0,
        )[2]

        acc = accuracy_score(y_true_bin, y_pred_bin)

        cm = confusion_matrix(y_true_bin, y_pred_bin, labels=[1, 0])
        TP = cm[0, 0]
        FN = cm[0, 1]
        if TP + FN > 0:
            fnr_rate = FN / float(TP + FN)
        else:
            fnr_rate = 0.0

        stats[L] = {
            "f1": float(f1),
            "acc": float(acc),
            "fnr_rate": float(fnr_rate),
            "fn_count": int(FN),
        }
    return stats


def save_confusion_matrices_no000(y_true, y_pred, labels, out_dir, device_name):
    """
    Build and save confusion matrices (counts + row-normalized) EXCLUDING the
    IGNORE_LABEL_IN_CM label from both axes and from the sample set.
    """
    labels_no000 = [L for L in labels if L != IGNORE_LABEL_IN_CM]

    mask = np.isin(y_true, labels_no000) & np.isin(y_pred, labels_no000)
    y_true_f = y_true[mask]
    y_pred_f = y_pred[mask]

    if len(y_true_f) == 0:
        print("[WARN] No samples left after removing label", IGNORE_LABEL_IN_CM)
        return

    cm_counts = confusion_matrix(y_true_f, y_pred_f, labels=labels_no000)
    counts_df = pd.DataFrame(cm_counts, index=labels_no000, columns=labels_no000)
    counts_csv = os.path.join(out_dir, "flow_confusion_counts_no000.csv")
    counts_df.to_csv(counts_csv)

    row_sums = cm_counts.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    cm_row_norm = cm_counts / row_sums
    rownorm_df = pd.DataFrame(cm_row_norm, index=labels_no000, columns=labels_no000)
    rownorm_csv = os.path.join(out_dir, "flow_confusion_rownorm_no000.csv")
    rownorm_df.to_csv(rownorm_csv)

    if MATPLOTLIB_OK:
        # Counts heatmap
        fig1, ax1 = plt.subplots(figsize=(8, 6))
        im1 = ax1.imshow(cm_counts, aspect="auto")
        ax1.set_xticks(np.arange(len(labels_no000)))
        ax1.set_yticks(np.arange(len(labels_no000)))
        ax1.set_xticklabels(labels_no000, rotation=45, ha="right")
        ax1.set_yticklabels(labels_no000)
        ax1.set_title(f"{device_name} flow confusion (counts), no '{IGNORE_LABEL_IN_CM}'")
        for i in range(cm_counts.shape[0]):
            for j in range(cm_counts.shape[1]):
                ax1.text(j, i, cm_counts[i, j], ha="center", va="center", color="black")
        fig1.colorbar(im1, ax=ax1)
        fig1.tight_layout()
        fig1.savefig(
            os.path.join(out_dir, f"{device_name}_flow_confusion_counts_no000.png"),
            dpi=300,
        )
        plt.close(fig1)

        # Row-normalized heatmap
        fig2, ax2 = plt.subplots(figsize=(8, 6))
        im2 = ax2.imshow(cm_row_norm, aspect="auto", vmin=0.0, vmax=1.0)
        ax2.set_xticks(np.arange(len(labels_no000)))
        ax2.set_yticks(np.arange(len(labels_no000)))
        ax2.set_xticklabels(labels_no000, rotation=45, ha="right")
        ax2.set_yticklabels(labels_no000)
        ax2.set_title(
            f"{device_name} flow confusion (row-normalized)"
        )
        for i in range(cm_row_norm.shape[0]):
            for j in range(cm_row_norm.shape[1]):
                ax2.text(
                    j,
                    i,
                    f"{cm_row_norm[i, j]:.2f}",
                    ha="center",
                    va="center",
                    color="black",
                )
        fig2.colorbar(im2, ax=ax2)
        fig2.tight_layout()
        fig2.savefig(
            os.path.join(out_dir, f"{device_name}_flow_confusion_rownorm_no000.png"),
            dpi=300,
        )
        plt.close(fig2)


# -----------------------------
# Insertion-test helpers
# -----------------------------
def run_insertion_auc_curve(
    model,
    X_train_all,
    X_test_all,
    y_test_labels,
    feature_cols,
    feature_order,
    ignore_label=None,
):
    """Compute insertion curve for a given feature order.

    Returns a DataFrame with columns: num_features, macro_ovr_auc, micro_acc.
    """
    feature_cols = list(feature_cols)
    feat_to_idx = {name: i for i, name in enumerate(feature_cols)}

    clean_order = [f for f in feature_order if f in feat_to_idx]
    n_total = len(clean_order)
    if n_total == 0:
        raise ValueError("feature_order contains no valid features from feature_cols")

    X_train_all = np.asarray(X_train_all, dtype=float)
    X_test_all = np.asarray(X_test_all, dtype=float)
    y_test_labels = np.asarray(y_test_labels)

    baseline_vec = X_train_all.mean(axis=0)

    if ignore_label is not None:
        mask_eval = y_test_labels != ignore_label
        y_eval = y_test_labels[mask_eval]
        X_eval = X_test_all[mask_eval]
    else:
        y_eval = y_test_labels
        X_eval = X_test_all

    labels_for_auc = sorted(set(y_eval.tolist()))
    results = []

    class_to_idx = {c: i for i, c in enumerate(model.classes_)}

    for k in range(0, n_total + 1):
        X_masked = np.tile(baseline_vec, (X_eval.shape[0], 1))
        if k > 0:
            for fname in clean_order[:k]:
                idx = feat_to_idx[fname]
                X_masked[:, idx] = X_eval[:, idx]

        proba = model.predict_proba(X_masked)

        # Probabilities over non-idle labels, then renormalize rows
        P = np.zeros((X_masked.shape[0], len(labels_for_auc)))
        for j, lab in enumerate(labels_for_auc):
            if lab in class_to_idx:
                P[:, j] = proba[:, class_to_idx[lab]]

        row_sums = P.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        P = P / row_sums

        # --- ADDED: handle binary vs multiclass ROC-AUC correctly ---
        # sklearn's roc_auc_score expects a 1D score vector for binary problems,
        # but a 2D score matrix for multiclass. With only 2 labels in y_eval, the previous
        # multiclass call raises and we silently produced NaNs across the whole curve.
        try:
            n_cls = len(labels_for_auc)
            if n_cls <= 1:
                # AUC is undefined if only one class is present in the eval set
                auc_macro = np.nan
            elif n_cls == 2:
                # Binary AUC: use probability of the "positive" class (choose 2nd label deterministically)
                pos_label = labels_for_auc[1]
                pos_idx = labels_for_auc.index(pos_label)  # should be 1
                y_bin = (y_eval == pos_label).astype(int)
                auc_macro = roc_auc_score(y_bin, P[:, pos_idx])
            else:
                # Multiclass OvR macro AUC (keeps the previously working behavior)
                auc_macro = roc_auc_score(
                    y_eval,
                    P,
                    labels=labels_for_auc,
                    multi_class="ovr",
                    average="macro",
                )
        except Exception:
            auc_macro = np.nan

        y_pred_k = model.predict(X_masked)
        micro_acc = accuracy_score(y_eval, y_pred_k)

        results.append(
            {
                "num_features": k,
                "macro_ovr_auc": float(auc_macro),
                "micro_acc": float(micro_acc),
            }
        )

    return pd.DataFrame(results)


def run_random_baseline_insertion(
    model,
    X_train_all,
    X_test_all,
    y_test_labels,
    feature_cols,
    shap_order,
    ignore_label=None,
    n_runs=20,
    seed=RANDOM_STATE,
):
    """Run insertion test for multiple random feature orders.

    Ensures no random feature order is identical to the given SHAP order.

    Returns:
        num_features, mean_macro_auc, std_macro_auc, mean_micro_acc,
        min_macro_auc, max_macro_auc
    """
    rng = np.random.RandomState(seed)
    feature_cols = list(feature_cols)

    # Clean SHAP order to match the feature schema
    shap_clean = [f for f in shap_order if f in feature_cols]

    all_macro = []
    all_micro = []

    for _ in range(n_runs):
        # Keep shuffling until we get an order that is NOT identical to the SHAP order
        while True:
            rand_order = feature_cols.copy()
            rng.shuffle(rand_order)
            if len(rand_order) != len(shap_clean) or rand_order != shap_clean:
                break

        df_r = run_insertion_auc_curve(
            model=model,
            X_train_all=X_train_all,
            X_test_all=X_test_all,
            y_test_labels=y_test_labels,
            feature_cols=feature_cols,
            feature_order=rand_order,
            ignore_label=ignore_label,
        )

        all_macro.append(df_r["macro_ovr_auc"].values)
        all_micro.append(df_r["micro_acc"].values)

    all_macro = np.stack(all_macro, axis=0)
    all_micro = np.stack(all_micro, axis=0)

    mean_macro = np.nanmean(all_macro, axis=0)
    std_macro = np.nanstd(all_macro, axis=0)
    mean_micro = np.nanmean(all_micro, axis=0)

    # For min/max bars per k (ignore NaNs if any)
    min_macro = np.nanmin(all_macro, axis=0)
    max_macro = np.nanmax(all_macro, axis=0)

    num_features = df_r["num_features"].values
    return num_features, mean_macro, std_macro, mean_micro, min_macro, max_macro

def run_insertion_experiment_22features(
    train_df, test_df, idle_tr, idle_te, n_random_runs=20
):
    """Train a 22-feature RF and run insertion tests for SHAP and Random baseline."""
    feature_cols_full = FULL_FEATURE_COLS_22

    # Build matrices aligned to the full feature schema
    X_train_act_full = safe_feature_matrix(train_df, feature_cols_full)
    y_train_act_full = train_df["state"].astype(str).values
    X_idle_tr_full = safe_feature_matrix(idle_tr, feature_cols_full)

    # same idle undersampling strategy as in main()
    rng = np.random.RandomState(RANDOM_STATE)
    max_idle_full = min(len(X_idle_tr_full), len(X_train_act_full))
    idle_take_full = max(
        MIN_IDLE_NEG if max_idle_full < 100 else max_idle_full,
        MIN_IDLE_NEG,
    )
    idle_take_full = min(idle_take_full, len(X_idle_tr_full))

    X_idle_tr_copy_full = X_idle_tr_full.copy()
    rng.shuffle(X_idle_tr_copy_full)

    X_train_full = np.concatenate(
        [X_train_act_full, X_idle_tr_copy_full[:idle_take_full]], axis=0
    )
    y_train_full = np.concatenate(
        [
            y_train_act_full,
            np.array([IGNORE_LABEL_IN_CM] * idle_take_full, dtype=str),
        ],
        axis=0,
    )

    rf_full = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        random_state=RANDOM_STATE,
    )
    rf_full.fit(X_train_full, y_train_full)

    X_test_full = safe_feature_matrix(test_df, feature_cols_full)
    y_test_full = test_df["state"].astype(str).values

    # SHAP order curve
    shap_df = run_insertion_auc_curve(
        model=rf_full,
        X_train_all=X_train_full,
        X_test_all=X_test_full,
        y_test_labels=y_test_full,
        feature_cols=feature_cols_full,
        feature_order=SHAP_ORDER_22,
        ignore_label=IGNORE_LABEL_IN_CM,
    )

    # Random baseline (mean over runs), guaranteed different from SHAP order
    (
        num_features_rand,
        rand_macro_mean,
        rand_macro_std,
        rand_micro_mean,
        rand_macro_min,
        rand_macro_max,
    ) = run_random_baseline_insertion(
        model=rf_full,
        X_train_all=X_train_full,
        X_test_all=X_test_full,
        y_test_labels=y_test_full,
        feature_cols=feature_cols_full,
        shap_order=SHAP_ORDER_22,
        ignore_label=IGNORE_LABEL_IN_CM,
        n_runs=n_random_runs,
        seed=RANDOM_STATE,
    )

    num_features = shap_df["num_features"].values
    if not np.array_equal(num_features, num_features_rand):
        raise RuntimeError("Mismatch in num_features between SHAP and RANDOM curves")

    # Curve AUCs over fraction of features
    x_frac = num_features / float(num_features[-1])
    # SHAP curve shown from k=1..N (exclude baseline k=0)
    shap_curve_auc = float(np.trapz(shap_df["macro_ovr_auc"].values[1:], x_frac[1:]))
    rand_curve_auc = float(np.trapz(rand_macro_mean, x_frac))

    # Save combined CSV
    out_dir = here("output")
    os.makedirs(out_dir, exist_ok=True)
    combined = pd.DataFrame(
        {
            "num_features": num_features,
            "macro_ovr_auc_shap": shap_df["macro_ovr_auc"].values,
            "micro_acc_shap": shap_df["micro_acc"].values,
            "macro_ovr_auc_random_mean": rand_macro_mean,
            "macro_ovr_auc_random_std": rand_macro_std,
            "micro_acc_random_mean": rand_micro_mean,
        }
    )
    csv_path = os.path.join(out_dir, f"insertion_auc_vs_features_{DEVICE_NAME}.csv")
    combined.to_csv(csv_path, index=False)

    # Two-line shaded plot
    if MATPLOTLIB_OK:
        plt.figure(figsize=(8, 5))
        y_shap_full = shap_df["macro_ovr_auc"].values * 100.0
        y_rand = rand_macro_mean * 100.0
        y_rand_min = rand_macro_min * 100.0
        y_rand_max = rand_macro_max * 100.0

        # Blue curve should start at k=1 (not 0)
        x_shap = num_features[1:]
        y_shap = y_shap_full[1:]

        plt.plot(
            x_shap,
            y_shap,
            marker="o",
            label=f"SHAP (curve AUC={shap_curve_auc:.3f})",
        )
        plt.plot(
            num_features,
            y_rand,
            marker="o",
            linestyle="--",
            label=f"Random (curve AUC={rand_curve_auc:.3f})",
        )

        yerr=[y_rand - y_rand_min, y_rand_max - y_rand]
        yerr= np.array(yerr)
        yerr= np.abs(yerr)

        # Min/Max bars for Random across runs (per k)
        plt.errorbar(
            num_features,
            y_rand,
            yerr,
            color = "orange",
            fmt="none",
            capsize=3,
            label=f"AUC score range over {n_random_runs} random runs",
        )

        plt.fill_between(x_shap, y_shap, alpha=0.15)
        plt.fill_between(num_features, y_rand, alpha=0.15)
        plt.title(
            f"Insertion Test: {DEVICE_NAME}"
        )
        plt.xlabel("Number of Features Inserted")
        plt.ylabel("Macro OvR ROC-AUC (%)")
        plt.ylim(0, 100)
        plt.grid(alpha=0.3)
        plt.legend()
        plt.tight_layout()
        png_path = os.path.join(
            out_dir, f"insertion_auc_shap_vs_random_{DEVICE_NAME}.png"
        )
        plt.savefig(png_path, dpi=300)
        plt.close()

    print(
        f"Insertion curves done for {DEVICE_NAME}: "
        f"SHAP curve AUC={shap_curve_auc:.3f}, "
        f"Random mean curve AUC={rand_curve_auc:.3f}"
    )


# -----------------------------
# main
# -----------------------------
def main():
    out_dir = ensure_dir(here("output"))
    ensure_dir(here("rf"))

    # Resolve files (variants)
    train_path = find_first_existing(
        ["train-filtered-std.csv", "train-std-filtered.csv"]
    )
    test_path = find_first_existing(
        ["test-filtered-std.csv", "test-std-filtered.csv"]
    )
    idle_tr_path = find_first_existing(
        ["idle-2021-train-std.csv", "idle-train-std.csv"]
    )
    idle_te_path = find_first_existing(
        [
            "idle-2021-test-filtered-std.csv",
            "idle-test-filtered-std.csv",
            "idle-test-std-filtered.csv",
        ]
    )

    # Load & normalize
    train_df = normalize_cols_to_str(pd.read_csv(train_path))
    test_df = normalize_cols_to_str(pd.read_csv(test_path))
    idle_tr = normalize_cols_to_str(pd.read_csv(idle_tr_path))
    idle_te = normalize_cols_to_str(pd.read_csv(idle_te_path))

    # Ensure 'event' column exists
    if "event" not in train_df.columns:
        train_df["event"] = np.arange(len(train_df))
    if "event" not in test_df.columns:
        test_df["event"] = np.arange(len(test_df))

    train_df["state"] = train_df["state"].astype(str)
    test_df["state"] = test_df["state"].astype(str)

    # Feature schema for main 16-feature classifier
    if FEATURE_COLS:
        feature_cols = [str(c) for c in FEATURE_COLS]
    else:
        feature_cols = infer_feature_cols_from_train(train_df)

    # Build matrices
    X_train_act = safe_feature_matrix(train_df, feature_cols)
    y_train_act = train_df["state"].astype(str).values

    X_test = safe_feature_matrix(test_df, feature_cols)
    y_test = test_df["state"].astype(str).values

    X_idle_tr = safe_feature_matrix(idle_tr, feature_cols)
    X_idle_te = safe_feature_matrix(idle_te, feature_cols)

    # Activity + undersampled idle
    rng = np.random.RandomState(RANDOM_STATE)
    max_idle = min(len(X_idle_tr), len(X_train_act))
    idle_take = max(MIN_IDLE_NEG if max_idle < 100 else max_idle, MIN_IDLE_NEG)
    idle_take = min(idle_take, len(X_idle_tr))

    X_idle_tr_copy = X_idle_tr.copy()
    rng.shuffle(X_idle_tr_copy)

    X_train = np.concatenate([X_train_act, X_idle_tr_copy[:idle_take]], axis=0)
    y_train = np.concatenate(
        [y_train_act, np.array([IGNORE_LABEL_IN_CM] * idle_take, dtype=str)],
        axis=0,
    )

    # Train main RF
    rf = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        random_state=RANDOM_STATE,
    )
    rf.fit(X_train, y_train)

    # Save model + label order
    with open(here("rf", "rf_multiclass.model"), "wb") as mf:
        pickle.dump(rf, mf)
    with open(here("rf", "label_list.txt"), "w", encoding="utf-8") as lf:
        lf.write("\n".join(sorted(np.unique(y_train).tolist())) + "\n")

    # Predict on activity test
    y_pred = rf.predict(X_test)

    label_list = sorted(np.unique(np.concatenate([y_train, y_test])))
    per_label = multiclass_per_label_binary_stats(y_test, y_pred, label_list)

    save_confusion_matrices_no000(y_test, y_pred, label_list, out_dir, DEVICE_NAME)

    # possible fix test for the idle test having zero samples
    if X_idle_te.shape[0] > 0:
        idle_pred = rf.predict(X_idle_te)
        idle_fp_count = int(np.sum(idle_pred != IGNORE_LABEL_IN_CM))
        idle_total = int(len(idle_pred))
    
    else:
        print("[WARN] No idle test samples available for prediction. Skipping idle test evaluation.")
        idle_fp_count = 0
        idle_total = 0

    micro_acc = accuracy_score(y_test, y_pred)
    macro_f1 = precision_recall_fscore_support(
        y_test,
        y_pred,
        average="macro",
        zero_division=0,
    )[2]

    events_in_test = int(pd.Series(test_df["event"]).nunique())

    result_txt = here("output", "result_rf.txt")
    with open(result_txt, "a", encoding="utf-8") as f:
        f.write("\n--- Device run (multiclass RF, flow-level only) ---\n")
        for L in label_list:
            f1 = per_label[L]["f1"]
            acc = per_label[L]["acc"]
            fnr_rate = per_label[L]["fnr_rate"]
            fn_count = per_label[L]["fn_count"]
            f.write(
                f"{L}, flow-level f1: {f1:.2f}, flow-level acc: {acc:.2f}, "
                f"flow-level FNR: {fnr_rate:.2f}, flow-level FN count: {fn_count}\n"
            )
        f.write(f"overall micro-acc: {micro_acc:.3f}, macro-F1: {macro_f1:.3f}\n")
        f.write(f"idle-FP (flows): {idle_fp_count}/{idle_total}\n")
        f.write(f"events in test (unique event IDs): {events_in_test}\n")

    # Insertion experiment (SHAP vs Random) on 22 features
    if RUN_INSERTION_TEST:
        try:
            run_insertion_experiment_22features(
                train_df=train_df,
                test_df=test_df,
                idle_tr=idle_tr,
                idle_te=idle_te,
                n_random_runs=20,
            )
        except Exception as e:
            print(f"[WARN] Insertion test failed: {e}")

    print(" - ./output/result_rf.txt")
    print(" - ./output/flow_confusion_counts_no000.csv  &  ./output/flow_confusion_rownorm_no000.csv")
    if MATPLOTLIB_OK:
        print(
            " - ./output/"
            + DEVICE_NAME
            + "_flow_confusion_counts_no000.png  &  ./output/"
            + DEVICE_NAME
            + "_flow_confusion_rownorm_no000.png"
        )
        print(
            " - ./output/insertion_auc_shap_vs_random_"
            + DEVICE_NAME
            + ".png"
        )
    print(" - ./rf/")


if __name__ == "__main__":
    main()
    