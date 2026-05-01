# Metis

## Results Structure

```
results/                             # Pipeline outputs 
    ├── separation-SHAP/{device}/        # Stage 2 outputs (per-fold filtered CSVs, SHAP plots, mean_abs_shap_across_runs_{device}.csv)
    ├── aggregation/{device_type}/       # Stage 3 outputs (union_relative_importance.csv, per_device_selected_features.csv)
    ├── generalized-separation/{device_type}/   # Stage 4 outputs (best_params.txt, dunn_index_*.csv, per-device filtered CSVs and models)
    └── downstream/{device_type}/{device}/      # Stage 5 outputs (result_rf.txt, confusion matrices, insertion-test plots, RF model)
```

For downstream results, we ran our models per-device (which is later consolidated into the .py file in s5 of the pipeline). The per-device Random Forest models (insertion-test-____.py) are given alongside the results for cross-referencing the SHAP ordering for Insertion Test in an easier manner.

