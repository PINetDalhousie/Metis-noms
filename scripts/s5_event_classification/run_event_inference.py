#!/usr/bin/env python3
"""
Metis Stage 5 — multiclass event classification + insertion test.

Trains a Random Forest on the second-pass filtered activity data (with
undersampled idle as negative class) using the reduced device-type
feature set, evaluates on the held-out test set, and runs an insertion
test comparing SHAP-ranked vs. random feature orderings (the latter
uses a separate 22-feature RF).

Usage (single device):
    python3 run_event_inference.py --device echoshow5

Usage (all configured devices, all 6 types):
    python3 run_event_inference.py
"""

import argparse
import os
import pickle
import sys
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

# Make `scripts/config.py` importable regardless of CWD.
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
import config  # noqa: E402

try:
    import matplotlib.pyplot as plt
    MATPLOTLIB_OK = True
except ImportError:
    MATPLOTLIB_OK = False

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)


# ============================================================================
# Constants
# ============================================================================

RANDOM_STATE = 100
N_ESTIMATORS = 100
MIN_IDLE_NEG = 30
NON_FEATURE_COLS = ["device", "state", "event", "start_time", "protocol", "hosts"]
IGNORE_LABEL_IN_CM = "000"


# ============================================================================
# Feature loading
# ============================================================================

def load_reduced_features(feature_set_csv):
    """Load the reduced feature set from the union CSV."""
    df = pd.read_csv(feature_set_csv)
    if "Feature" not in df.columns:
        raise ValueError(f"Expected 'Feature' column in {feature_set_csv}")
    return sorted(df["Feature"].tolist())


def load_shap_order(shap_csv):
    """
    Load the per-device SHAP feature ranking (all 22 features, high to low).

    Reads the mean_abs_shap_across_runs_{device}.csv and returns features
    sorted by descending Mean_Absolute_SHAP.
    """
    df = pd.read_csv(shap_csv)
    if "Feature" not in df.columns or "Mean_Absolute_SHAP" not in df.columns:
        raise ValueError(
            f"Expected 'Feature' and 'Mean_Absolute_SHAP' columns in {shap_csv}"
        )
    df = df.sort_values("Mean_Absolute_SHAP", ascending=False)
    return df["Feature"].tolist()


# ============================================================================
# Helpers
# ============================================================================

def normalize_cols_to_str(df):
    """Ensure all column names are strings."""
    df = df.copy()
    df.columns = [str(c) for c in df.columns]
    return df


def safe_feature_matrix(df, feature_cols):
    """Return df[feature_cols] as a numpy array, filling missing cols with 0."""
    df = df.copy()
    for c in feature_cols:
        if c not in df.columns:
            df[c] = 0.0
    return df[feature_cols].to_numpy(dtype=float)


def multiclass_per_label_binary_stats(y_true, y_pred, labels):
    """
    For each class L in labels, treat L vs non-L as a binary problem
    and compute F1, accuracy, FNR rate, and FN count.
    """
    stats = {}
    for L in labels:
        y_true_bin = (y_true == L).astype(int)
        y_pred_bin = (y_pred == L).astype(int)

        f1 = precision_recall_fscore_support(
            y_true_bin, y_pred_bin,
            average="binary", zero_division=0,
        )[2]
        acc = accuracy_score(y_true_bin, y_pred_bin)

        cm = confusion_matrix(y_true_bin, y_pred_bin, labels=[1, 0])
        TP, FN = cm[0, 0], cm[0, 1]
        fnr_rate = FN / float(TP + FN) if (TP + FN) > 0 else 0.0

        stats[L] = {
            "f1": float(f1),
            "acc": float(acc),
            "fnr_rate": float(fnr_rate),
            "fn_count": int(FN),
        }
    return stats


def save_confusion_matrices(y_true, y_pred, labels, out_dir, device_name):
    """
    Build and save confusion matrices (counts + row-normalized),
    excluding the IGNORE_LABEL_IN_CM label.
    """
    labels_no000 = [L for L in labels if L != IGNORE_LABEL_IN_CM]

    mask = np.isin(y_true, labels_no000) & np.isin(y_pred, labels_no000)
    y_true_f = y_true[mask]
    y_pred_f = y_pred[mask]

    if len(y_true_f) == 0:
        print(f"[WARN] No samples left after removing label {IGNORE_LABEL_IN_CM}")
        return

    cm_counts = confusion_matrix(y_true_f, y_pred_f, labels=labels_no000)
    counts_df = pd.DataFrame(cm_counts, index=labels_no000, columns=labels_no000)
    counts_df.to_csv(os.path.join(out_dir, "flow_confusion_counts_no000.csv"))

    row_sums = cm_counts.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    cm_row_norm = cm_counts / row_sums
    rownorm_df = pd.DataFrame(cm_row_norm, index=labels_no000, columns=labels_no000)
    rownorm_df.to_csv(os.path.join(out_dir, "flow_confusion_rownorm_no000.csv"))

    if MATPLOTLIB_OK:
        # Counts heatmap
        fig1, ax1 = plt.subplots(figsize=(8, 6))
        im1 = ax1.imshow(cm_counts, aspect="auto")
        ax1.set_xticks(np.arange(len(labels_no000)))
        ax1.set_yticks(np.arange(len(labels_no000)))
        ax1.set_xticklabels(labels_no000, rotation=45, ha="right")
        ax1.set_yticklabels(labels_no000)
        ax1.set_title(f"{device_name} flow confusion (counts)")
        for i in range(cm_counts.shape[0]):
            for j in range(cm_counts.shape[1]):
                ax1.text(j, i, cm_counts[i, j],
                         ha="center", va="center", color="black")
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
        ax2.set_title(f"{device_name} flow confusion (row-normalized)")
        for i in range(cm_row_norm.shape[0]):
            for j in range(cm_row_norm.shape[1]):
                ax2.text(j, i, f"{cm_row_norm[i, j]:.2f}",
                         ha="center", va="center", color="black")
        fig2.colorbar(im2, ax=ax2)
        fig2.tight_layout()
        fig2.savefig(
            os.path.join(out_dir, f"{device_name}_flow_confusion_rownorm_no000.png"),
            dpi=300,
        )
        plt.close(fig2)


# ============================================================================
# Insertion test
# ============================================================================

def run_insertion_auc_curve(model, X_train_all, X_test_all, y_test_labels,
                            feature_cols, feature_order, ignore_label=None):
    """
    Compute insertion curve for a given feature order.

    Features are incrementally unmasked (from a mean-baseline) in the
    specified order, and macro OvR ROC-AUC is computed at each step.

    Returns:
        DataFrame with columns [num_features, macro_ovr_auc, micro_acc]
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
    class_to_idx = {c: i for i, c in enumerate(model.classes_)}
    results = []

    for k in range(0, n_total + 1):
        X_masked = np.tile(baseline_vec, (X_eval.shape[0], 1))
        if k > 0:
            for fname in clean_order[:k]:
                idx = feat_to_idx[fname]
                X_masked[:, idx] = X_eval[:, idx]

        proba = model.predict_proba(X_masked)

        # Extract probabilities for eval labels, renormalize
        P = np.zeros((X_masked.shape[0], len(labels_for_auc)))
        for j, lab in enumerate(labels_for_auc):
            if lab in class_to_idx:
                P[:, j] = proba[:, class_to_idx[lab]]
        row_sums = P.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        P = P / row_sums

        # Handle binary vs multiclass ROC-AUC
        try:
            n_cls = len(labels_for_auc)
            if n_cls <= 1:
                auc_macro = np.nan
            elif n_cls == 2:
                pos_label = labels_for_auc[1]
                pos_idx = labels_for_auc.index(pos_label)
                y_bin = (y_eval == pos_label).astype(int)
                auc_macro = roc_auc_score(y_bin, P[:, pos_idx])
            else:
                auc_macro = roc_auc_score(
                    y_eval, P, labels=labels_for_auc,
                    multi_class="ovr", average="macro",
                )
        except Exception:
            auc_macro = np.nan

        y_pred_k = model.predict(X_masked)
        micro_acc = accuracy_score(y_eval, y_pred_k)

        results.append({
            "num_features": k,
            "macro_ovr_auc": float(auc_macro),
            "micro_acc": float(micro_acc),
        })

    return pd.DataFrame(results)


def run_random_baseline_insertion(model, X_train_all, X_test_all, y_test_labels,
                                  feature_cols, shap_order, ignore_label=None,
                                  n_runs=20, seed=RANDOM_STATE):
    """
    Run insertion test for multiple random feature orders.

    Ensures no random order is identical to the SHAP order.

    Returns:
        num_features, mean_macro_auc, std_macro_auc, mean_micro_acc,
        min_macro_auc, max_macro_auc
    """
    rng = np.random.RandomState(seed)
    feature_cols = list(feature_cols)
    shap_clean = [f for f in shap_order if f in feature_cols]

    all_macro = []
    all_micro = []

    for _ in range(n_runs):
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
    min_macro = np.nanmin(all_macro, axis=0)
    max_macro = np.nanmax(all_macro, axis=0)

    num_features = df_r["num_features"].values
    return num_features, mean_macro, std_macro, mean_micro, min_macro, max_macro


def run_insertion_experiment(train_df, test_df, idle_tr, idle_te,
                             full_feature_cols, shap_order_22,
                             device_name, out_dir, n_random_runs=20):
    """
    Train a 22-feature RF and run insertion tests (SHAP vs Random).
    """
    # Build 22-feature matrices
    X_train_act = safe_feature_matrix(train_df, full_feature_cols)
    y_train_act = train_df["state"].astype(str).values
    X_idle_tr = safe_feature_matrix(idle_tr, full_feature_cols)

    # Idle undersampling (same strategy as main classifier)
    rng = np.random.RandomState(RANDOM_STATE)
    max_idle = min(len(X_idle_tr), len(X_train_act))
    idle_take = max(MIN_IDLE_NEG if max_idle < 100 else max_idle, MIN_IDLE_NEG)
    idle_take = min(idle_take, len(X_idle_tr))

    X_idle_copy = X_idle_tr.copy()
    rng.shuffle(X_idle_copy)

    X_train_full = np.concatenate(
        [X_train_act, X_idle_copy[:idle_take]], axis=0
    )
    y_train_full = np.concatenate(
        [y_train_act, np.array([IGNORE_LABEL_IN_CM] * idle_take, dtype=str)],
        axis=0,
    )

    rf_full = RandomForestClassifier(
        n_estimators=N_ESTIMATORS, random_state=RANDOM_STATE,
    )
    rf_full.fit(X_train_full, y_train_full)

    X_test_full = safe_feature_matrix(test_df, full_feature_cols)
    y_test_full = test_df["state"].astype(str).values

    # SHAP order curve
    shap_df = run_insertion_auc_curve(
        model=rf_full,
        X_train_all=X_train_full,
        X_test_all=X_test_full,
        y_test_labels=y_test_full,
        feature_cols=full_feature_cols,
        feature_order=shap_order_22,
        ignore_label=IGNORE_LABEL_IN_CM,
    )

    # Random baseline
    (
        num_features_rand, rand_macro_mean, rand_macro_std,
        rand_micro_mean, rand_macro_min, rand_macro_max,
    ) = run_random_baseline_insertion(
        model=rf_full,
        X_train_all=X_train_full,
        X_test_all=X_test_full,
        y_test_labels=y_test_full,
        feature_cols=full_feature_cols,
        shap_order=shap_order_22,
        ignore_label=IGNORE_LABEL_IN_CM,
        n_runs=n_random_runs,
        seed=RANDOM_STATE,
    )

    num_features = shap_df["num_features"].values
    if not np.array_equal(num_features, num_features_rand):
        raise RuntimeError("Mismatch in num_features between SHAP and RANDOM curves")

    # Curve AUCs
    x_frac = num_features / float(num_features[-1])
    shap_curve_auc = float(
        np.trapz(shap_df["macro_ovr_auc"].values[1:], x_frac[1:])
    )
    rand_curve_auc = float(np.trapz(rand_macro_mean, x_frac))

    # Save combined CSV
    combined = pd.DataFrame({
        "num_features": num_features,
        "macro_ovr_auc_shap": shap_df["macro_ovr_auc"].values,
        "micro_acc_shap": shap_df["micro_acc"].values,
        "macro_ovr_auc_random_mean": rand_macro_mean,
        "macro_ovr_auc_random_std": rand_macro_std,
        "micro_acc_random_mean": rand_micro_mean,
    })
    csv_path = os.path.join(out_dir, f"insertion_auc_vs_features_{device_name}.csv")
    combined.to_csv(csv_path, index=False)

    # Plot
    if MATPLOTLIB_OK:
        plt.figure(figsize=(8, 5))
        y_shap_full = shap_df["macro_ovr_auc"].values * 100.0
        y_rand = rand_macro_mean * 100.0
        y_rand_min = rand_macro_min * 100.0
        y_rand_max = rand_macro_max * 100.0

        x_shap = num_features[1:]
        y_shap = y_shap_full[1:]

        plt.plot(
            x_shap, y_shap, marker="o",
            label=f"SHAP (curve AUC={shap_curve_auc:.3f})",
        )
        plt.plot(
            num_features, y_rand, marker="o", linestyle="--",
            label=f"Random (curve AUC={rand_curve_auc:.3f})",
        )

        yerr = np.abs(np.array([y_rand - y_rand_min, y_rand_max - y_rand]))
        plt.errorbar(
            num_features, y_rand, yerr,
            color="orange", fmt="none", capsize=3,
            label=f"AUC score range over {n_random_runs} random runs",
        )

        plt.fill_between(x_shap, y_shap, alpha=0.15)
        plt.fill_between(num_features, y_rand, alpha=0.15)
        plt.title(f"Insertion Test: {device_name}")
        plt.xlabel("Number of Features Inserted")
        plt.ylabel("Macro OvR ROC-AUC (%)")
        plt.ylim(0, 100)
        plt.grid(alpha=0.3)
        plt.legend()
        plt.tight_layout()
        png_path = os.path.join(
            out_dir, f"insertion_auc_shap_vs_random_{device_name}.png"
        )
        plt.savefig(png_path, dpi=300)
        plt.close()

    print(f"[OK] Insertion test: SHAP AUC={shap_curve_auc:.3f}, "
          f"Random AUC={rand_curve_auc:.3f}")


# ============================================================================
# Per-device pipeline
# ============================================================================

def run_device(device_name, second_pass_dir, data_dir, feature_cols,
               full_feature_cols, shap_order_22, out_dir):
    """Run the full downstream pipeline for a single device."""
    print(f"\n{'='*60}")
    print(f"DEVICE: {device_name}")
    print(f"{'='*60}")

    output_dir = os.path.join(out_dir, "output")
    rf_dir = os.path.join(out_dir, "rf")
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(rf_dir, exist_ok=True)

    # Resolve input files
    train_path = os.path.join(second_pass_dir, "train-std-filtered.csv")
    test_path = os.path.join(second_pass_dir, "test-std-filtered.csv")
    idle_tr_path = os.path.join(data_dir, "idle-train-std.csv")
    idle_te_path = os.path.join(second_pass_dir, "idle-test-std-filtered.csv")

    for path, desc in [
        (train_path, "filtered train"),
        (test_path, "filtered test"),
        (idle_tr_path, "idle train"),
        (idle_te_path, "filtered idle test"),
    ]:
        if not os.path.isfile(path):
            print(f"[SKIP] {desc} not found: {path}")
            return

    # Load data
    train_df = normalize_cols_to_str(pd.read_csv(train_path))
    test_df = normalize_cols_to_str(pd.read_csv(test_path))
    idle_tr = normalize_cols_to_str(pd.read_csv(idle_tr_path))
    idle_te = normalize_cols_to_str(pd.read_csv(idle_te_path))

    # Ensure required columns
    if "event" not in train_df.columns:
        train_df["event"] = np.arange(len(train_df))
    if "event" not in test_df.columns:
        test_df["event"] = np.arange(len(test_df))

    train_df["state"] = train_df["state"].astype(str)
    test_df["state"] = test_df["state"].astype(str)

    # Build feature matrices (reduced feature set)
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
        n_estimators=N_ESTIMATORS, random_state=RANDOM_STATE,
    )
    rf.fit(X_train, y_train)

    # Save model + labels
    with open(os.path.join(rf_dir, "rf_multiclass.model"), "wb") as mf:
        pickle.dump(rf, mf)
    with open(os.path.join(rf_dir, "label_list.txt"), "w", encoding="utf-8") as lf:
        lf.write("\n".join(sorted(np.unique(y_train).tolist())) + "\n")

    # Predict on activity test
    y_pred = rf.predict(X_test)
    label_list = sorted(np.unique(np.concatenate([y_train, y_test])))
    per_label = multiclass_per_label_binary_stats(y_test, y_pred, label_list)

    save_confusion_matrices(y_test, y_pred, label_list, output_dir, device_name)

    # Idle false positive evaluation
    if X_idle_te.shape[0] > 0:
        idle_pred = rf.predict(X_idle_te)
        idle_fp_count = int(np.sum(idle_pred != IGNORE_LABEL_IN_CM))
        idle_total = int(len(idle_pred))
    else:
        print("[WARN] No idle test samples for FP evaluation")
        idle_fp_count = 0
        idle_total = 0

    micro_acc = accuracy_score(y_test, y_pred)
    macro_f1 = precision_recall_fscore_support(
        y_test, y_pred, average="macro", zero_division=0,
    )[2]

    events_in_test = int(pd.Series(test_df["event"]).nunique())

    # Write results
    result_txt = os.path.join(output_dir, "result_rf.txt")
    with open(result_txt, "a", encoding="utf-8") as f:
        f.write(f"\n--- {device_name} (multiclass RF, flow-level only) ---\n")
        for L in label_list:
            s = per_label[L]
            f.write(
                f"{L}, flow-level f1: {s['f1']:.2f}, "
                f"flow-level acc: {s['acc']:.2f}, "
                f"flow-level FNR: {s['fnr_rate']:.2f}, "
                f"flow-level FN count: {s['fn_count']}\n"
            )
        f.write(f"overall micro-acc: {micro_acc:.3f}, macro-F1: {macro_f1:.3f}\n")
        f.write(f"idle-FP (flows): {idle_fp_count}/{idle_total}\n")
        f.write(f"events in test (unique event IDs): {events_in_test}\n")

    print(f"[OK] micro-acc: {micro_acc:.3f}, macro-F1: {macro_f1:.3f}, "
          f"idle-FP: {idle_fp_count}/{idle_total}")

    # Insertion test (22-feature RF)
    if shap_order_22 is not None:
        try:
            run_insertion_experiment(
                train_df=train_df,
                test_df=test_df,
                idle_tr=idle_tr,
                idle_te=idle_te,
                full_feature_cols=full_feature_cols,
                shap_order_22=shap_order_22,
                device_name=device_name,
                out_dir=output_dir,
                n_random_runs=20,
            )
        except Exception as e:
            print(f"[WARN] Insertion test failed: {e}")
    else:
        print("[SKIP] No SHAP order available, skipping insertion test")

    print(f"[DONE] {device_name}")


# ============================================================================
# CLI
# ============================================================================

def _resolve_device(device, args, full_feature_cols, feature_cols_by_type):
    """Run downstream for a single device using the standard layout."""
    device_type = config.get_type_for_device(device)
    if device_type is None:
        print(f"[ERROR] Device '{device}' is not in config.DEVICE_TYPES")
        return

    feature_cols = feature_cols_by_type.get(device_type)
    if feature_cols is None:
        feat_csv = os.path.join(args.aggregation_root, device_type,
                                "union_relative_importance.csv")
        if not os.path.isfile(feat_csv):
            print(f"[ERROR] Feature set not found: {feat_csv}. "
                  "Run stage 3 first.")
            return
        feature_cols = load_reduced_features(feat_csv)
        feature_cols_by_type[device_type] = feature_cols

    second_pass_dir = os.path.join(args.second_pass_root, device_type, device)
    data_dir        = os.path.join(args.data_root, device)
    out_dir         = os.path.join(args.out_root, device_type, device)

    if not os.path.isdir(second_pass_dir):
        print(f"[SKIP] {second_pass_dir} not found "
              "(run stage 4 in apply mode first)")
        return

    shap_order = None
    if not args.skip_insertion:
        shap_csv = os.path.join(args.shap_root, device,
                                f"mean_abs_shap_across_runs_{device}.csv")
        if os.path.isfile(shap_csv):
            shap_order = load_shap_order(shap_csv)
        else:
            print(f"[WARN] SHAP file not found: {shap_csv}")

    run_device(
        device_name=device,
        second_pass_dir=second_pass_dir,
        data_dir=data_dir,
        feature_cols=feature_cols,
        full_feature_cols=full_feature_cols,
        shap_order_22=shap_order,
        out_dir=out_dir,
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--device", type=str, default=None,
        help="Run for a single device (e.g. echoshow5).",
    )
    parser.add_argument(
        "--device-type", type=str, default=None,
        choices=list(config.DEVICE_TYPES.keys()),
        help="Run for all devices in one type; omit (with no --device) to "
             "run all configured devices in all 6 types.",
    )
    parser.add_argument(
        "--data-root", default="data/standardized",
        help="Root holding `{device}/idle-train-std.csv` etc.",
    )
    parser.add_argument(
        "--second-pass-root", default="results/generalized-separation",
        help="Root holding `{type}/{device}/...-filtered.csv` from stage 4.",
    )
    parser.add_argument(
        "--aggregation-root", default="results/aggregation",
        help="Root holding `{type}/union_relative_importance.csv` from stage 3.",
    )
    parser.add_argument(
        "--shap-root", default="results/separation-SHAP",
        help="Root holding `{device}/mean_abs_shap_across_runs_{device}.csv` "
             "from stage 2.",
    )
    parser.add_argument(
        "--out-root", default="results/downstream",
        help="Root for per-device classification outputs.",
    )
    parser.add_argument(
        "--skip-insertion", action="store_true",
        help="Skip the insertion test (faster).",
    )
    args = parser.parse_args()

    full_feature_cols = config.FULL_FEATURE_COLS
    feature_cols_by_type = {}  # cached per type
    print(f"Full feature set ({len(full_feature_cols)}): {full_feature_cols}")

    if args.device:
        _resolve_device(args.device, args, full_feature_cols,
                        feature_cols_by_type)
    elif args.device_type:
        for dev in config.get_devices_for_type(args.device_type):
            _resolve_device(dev, args, full_feature_cols,
                            feature_cols_by_type)
    else:
        for dev in config.all_devices():
            _resolve_device(dev, args, full_feature_cols,
                            feature_cols_by_type)


if __name__ == "__main__":
    main()
