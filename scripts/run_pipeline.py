#!/usr/bin/env python3
"""
Metis — end-to-end pipeline orchestrator.

Runs the five consolidated stages in sequence using the standard
repository layout. Each stage script is also runnable on its own; this
wrapper exists for convenience and for the IMC artifact reviewer flow.

Usage (entire pipeline):
    python3 run_pipeline.py
"""

import argparse
import os
import subprocess
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))

STAGES = [
    ("s1_preprocessing",        "metis_preprocess.py"),
    ("s2_shap_clustering",      "run_shap_clustering.py"),
    ("s3_aggregation",          "run_feature_aggregation.py"),
    ("s4_reduced_clustering",   "run_reduced_clustering.py"),
    ("s5_event_classification", "run_event_inference.py"),
]


def _run(script_dir, script_name, extra):
    cmd = ["python3", os.path.join(_HERE, script_dir, script_name)] + list(extra)
    print(f"\n{'='*60}\n[RUN] {script_dir}/{script_name}\n{'='*60}")
    print(f"$ {' '.join(cmd)}")
    rc = subprocess.call(cmd, cwd=os.path.dirname(_HERE))
    if rc != 0:
        sys.exit(f"[ERROR] {script_name} exited with status {rc}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--skip-preprocess", action="store_true",
                   help="Skip stage 1 (use already-standardized data).")
    p.add_argument("--device-type", default=None,
                   help="Restrict stages 3 / 4 / 5 to a single device-type.")
    p.add_argument("--device", default=None,
                   help="Restrict stages 2 / 5 to a single device.")
    args = p.parse_args()

    dev_args  = ["--device", args.device]           if args.device      else []
    type_args = ["--device-type", args.device_type] if args.device_type else []

    if not args.skip_preprocess:
        _run(*STAGES[0], extra=[])

    _run(*STAGES[1], extra=dev_args)
    _run(*STAGES[2], extra=type_args)
    _run(*STAGES[3], extra=type_args)
    _run(*STAGES[4], extra=dev_args + type_args)

    print("\n[DONE] full pipeline complete.")


if __name__ == "__main__":
    main()
