# Metis

A framework for systematic analysis of IoT traffic that separates periodic heartbeat traffic from user-triggered events using unsupervised clustering, SHAP-based explainability, and bottom-up device-type aggregation.
---

## Pipeline
The pipeline is split into five consolidated stages, each implemented as a single CLI script. Every stage script accepts `--device` *or* `--device-type` (whichever applies to that stage) and runs on all configured devices/types when neither is supplied.

| Stage | Script | Granularity | Purpose |
|---|---|---|---|
| 1 | `s1_preprocessing/metis_preprocess.py` | dataset | DNS/TLS hostname extraction → PCAP decoding (idle + activity) → per-flowburst feature extraction → z-score standardization into the per-device layout |
| 2 | `s2_shap_clustering/run_shap_clustering.py` | per-device | First-pass DBSCAN on idle traffic + SHAP profiling over CV folds |
| 3 | `s3_aggregation/run_feature_aggregation.py` | per-device-type | Union of features with `Relative_Importance > 0.20` across devices in a type |
| 4 | `s4_reduced_clustering/run_reduced_clustering.py` | per-device-type | Dunn-index grid search → tuned DBSCAN with reduced features → second-pass filtering |
| 5 | `s5_event_classification/run_event_inference.py` | per-device | Multiclass Random Forest event inference + SHAP-vs-Random insertion test |

`scripts/run_pipeline.py` chains all five stages; `scripts/config.py` holds the device taxonomy, the 22-feature list, the per-type DBSCAN grids, and the chosen Eps / MinPts per type.

---

## Repository Structure

```
metis/
├── README.md
├── requirements.txt
├── LICENSE
│
├── inputs/                              # Raw data (user-provided, not tracked in git)
│   ├── pcaps/                           # Raw PCAP files (see "PCAP Layout" below)
│   ├── idle.txt                         # Lists all idle PCAP paths (one per line)
│   ├── train.txt                        # Lists all activity-train PCAP paths
│   ├── test.txt                         # Lists all activity-test PCAP paths
│   ├── dns.txt                          # Lists PCAPs for DNS/TLS hostname extraction
│   └── devices.txt                      # MAC address → device name mapping
│
├── data/                                # Generated intermediate data (gitignored)
│   ├── ip_host/, idle-decoded/, train-decoded/, test-decoded/
│   ├── idle-features/, train-features/, test-features/
│   └── standardized/                    # Final preprocessing output (entry point for stages 1.1+)
│       └── {device}/
│           ├── idle-train-std.csv
│           ├── idle-test-std.csv
│           ├── train-std.csv
│           └── test-std.csv
│
├── scripts/
│   ├── config.py                        # Device taxonomy, full feature list, per-type DBSCAN params
│   ├── run_pipeline.py                  # End-to-end orchestrator
│   ├── s1_preprocessing/metis_preprocess.py
│   ├── s2_shap_clustering/run_shap_clustering.py
│   ├── s3_aggregation/run_feature_aggregation.py
│   ├── s4_reduced_clustering/run_reduced_clustering.py
│   └── s5_event_classification/run_event_inference.py
│
└── results/                             # Pipeline outputs (gitignored)
    ├── separation-SHAP/{device}/        # Stage 2 outputs (per-fold filtered CSVs, SHAP plots, mean_abs_shap_across_runs_{device}.csv)
    ├── aggregation/{device_type}/       # Stage 3 outputs (union_relative_importance.csv, per_device_selected_features.csv)
    ├── generalized-separation/{device_type}/   # Stage 4 outputs (best_params.txt, dunn_index_*.csv, per-device filtered CSVs and models)
    └── downstream/{device_type}/{device}/      # Stage 5 outputs (result_rf.txt, confusion matrices, insertion-test plots, RF model)
```

---

## PCAP Directory Layout

The preprocessing wrapper parses device and activity names directly from the PCAP file paths. Each PCAP path listed in the `.txt` manifest files **must** follow this two-level structure:

```
{any_prefix}/{device_name}/{activity_name}/{filename}.pcap
```

The parser extracts:
- **device_name**: the grandparent directory of the `.pcap` file (must match a key in `config.DEVICE_TYPES`)
- **activity_name**: the immediate parent directory (`idle` for idle traces, otherwise the event label)

### Examples

```
inputs/pcaps/echoshow5/idle/capture_2021-08-15.pcap
inputs/pcaps/echoshow5/voice/capture_001.pcap
inputs/pcaps/tplink-bulb/on/capture_001.pcap
inputs/pcaps/ring-doorbell/motion/capture_001.pcap
```

### Manifest Files

Each `.txt` manifest under `inputs/` lists absolute or relative paths to PCAPs, one per line. The `dns.txt` manifest may combine idle and activity PCAPs since it is only used for DNS response and TLS SNI hostname extraction.

### Device MAC File

`inputs/devices.txt` maps MAC addresses to device names (space-separated, one per line):

```
aa:bb:cc:dd:ee:f1 echoshow5
aa:bb:cc:dd:ee:f2 tplink-bulb
```

---

## Prerequisites

### System Dependencies

- **tshark** (Wireshark CLI) — required by stage 0 for PCAP decoding
- **Python 3.8+**

```bash
sudo apt-get install tshark    # Ubuntu/Debian
brew install wireshark         # macOS
```

### Python Dependencies

```bash
pip install -r requirements.txt
```

## Usage

Run the full pipeline end-to-end:

```bash
python3 scripts/run_pipeline.py
```

Each stage can also be run independently. For example, to (re-)run stage 2 for a single device:

```bash
python3 scripts/s2_shap_clustering/run_shap_clustering.py --device echoshow5
```

Pass `--help` to any stage script to see its options.

---

## Reproducibility Without Raw PCAPs

If raw PCAP files cannot be distributed, the `data/standardized/` directory serves as the reproducibility entry point. Provide the standardized CSVs and skip stage 0 (`python3 scripts/run_pipeline.py --skip-preprocess`). All subsequent stages are fully reproducible from these CSVs.

---

## Citation

```bibtex
@inproceedings{metis,
    title     = {An Explainability-Based Study of Coarse- and Fine-Grained Classification of IoT Traffic},
    author    = {Anonymous},
    booktitle = {Proceedings of the ACM Internet Measurement Conference},
    year      = {2026},
}
```
