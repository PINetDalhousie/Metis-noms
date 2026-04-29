#!/usr/bin/env python3
"""
Metis Stage 3 — per-device-type feature aggregation.

For each device-type, this script reads the per-device SHAP summaries
produced by stage 2 (`mean_abs_shap_across_runs_{device}.csv`) and
forms the union of features whose Relative_Importance exceeds the
threshold (default: 0.20) on at least one device of the type. The
output `union_relative_importance.csv` is consumed by stage 4 as the
reduced feature set for that device-type.

Usage (single type):
    python3 run_feature_aggregation.py --device-type speakers

Usage (all 6 types):
    python3 run_feature_aggregation.py
"""

import argparse
import os
import sys

import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
import config  # noqa: E402


def aggregate_type(device_type, shap_root, out_root, threshold):
    devices = config.get_devices_for_type(device_type)
    if not devices:
        print(f"[ERROR] Unknown device-type '{device_type}'. "
              f"Available: {list(config.DEVICE_TYPES.keys())}")
        return

    out_dir = os.path.join(out_root, device_type)
    os.makedirs(out_dir, exist_ok=True)
    print(f"\n[{device_type}] aggregating over {len(devices)} devices "
          f"(RI > {threshold})")

    union = set()
    per_device_rows = []
    missing = []

    for dev in devices:
        shap_csv = os.path.join(shap_root, dev,
                                f"mean_abs_shap_across_runs_{dev}.csv")
        if not os.path.isfile(shap_csv):
            print(f"  [SKIP] {shap_csv} not found")
            missing.append(dev)
            continue

        df = pd.read_csv(shap_csv)
        if "Relative_Importance" not in df.columns or "Feature" not in df.columns:
            print(f"  [SKIP] {shap_csv} missing required columns")
            missing.append(dev)
            continue

        selected = df.loc[df["Relative_Importance"] > threshold, "Feature"].tolist()
        union.update(selected)
        per_device_rows.append({"device":   dev,
                                "n_selected": len(selected),
                                "features": ";".join(sorted(selected))})
        print(f"  {dev}: {len(selected)} features above threshold")

    union_csv = os.path.join(out_dir, "union_relative_importance.csv")
    pd.DataFrame({"Feature": sorted(union)}).to_csv(union_csv, index=False)

    per_dev_csv = os.path.join(out_dir, "per_device_selected_features.csv")
    pd.DataFrame(per_device_rows).to_csv(per_dev_csv, index=False)

    print(f"[OK] {device_type}: union of {len(union)} features -> {union_csv}")
    if missing:
        print(f"[WARN] {len(missing)} device(s) missing SHAP summary: {missing}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device-type", type=str, default=None,
                   choices=list(config.DEVICE_TYPES.keys()),
                   help="Run for a single device-type; omit to run for all 6.")
    p.add_argument("--shap-root", default="results/separation-SHAP",
                   help="Root holding `{device}/mean_abs_shap_across_runs_{device}.csv`.")
    p.add_argument("--out-root", default="results/aggregation",
                   help="Root for per-type aggregation outputs.")
    p.add_argument("--threshold", type=float, default=config.RI_THRESHOLD,
                   help=f"Relative-importance threshold "
                        f"(default: {config.RI_THRESHOLD}).")
    args = p.parse_args()

    types = [args.device_type] if args.device_type else list(config.DEVICE_TYPES.keys())
    for t in types:
        aggregate_type(t, args.shap_root, args.out_root, args.threshold)


if __name__ == "__main__":
    main()
