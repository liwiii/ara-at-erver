# Observatory (Model Analysis)

Observatory is a built-in analysis module that profiles weights, activations, quantization error, and cross-model differences. It can run standalone or as snapshots at key pipeline stages.

### CLI Flag

```bash
# Standalone analysis (skips quantization)
python -m GenAIQuant --model <MODEL_NAME> --config <CONFIG_PATH> --observatory
```

### Config Example

```yaml
observatory:
  analyses: [weights, activations, quantization]
  stages:
    - before_outlier_reduction
    - after_outlier_reduction
    - after_ptq
  export_json: true
  export_csv: true
  export_pdf: true
```

### Available Analyses

| Analysis         | Description                                                                                     |
| ---------------- | ----------------------------------------------------------------------------------------------- |
| `weights`      | Distribution stats for all weight tensors (mean, std, norms, sparsity, percentiles, histograms) |
| `activations`  | Input and output activation stats captured via forward hooks during calibration                 |
| `quantization` | QDQ error per layer — MSE, SNR, cosine similarity, KL divergence, error concentration          |
| `comparison`   | Layer-by-layer weight diff between two models (set `comparison_model` in config)              |

### Pipeline Stages

Insert snapshots before/after any pipeline step: `before_outlier_reduction`, `after_outlier_reduction`, `before_bit_allocation`, `after_bit_allocation`, `before_ptq`, `after_ptq`, `before_qat`, `after_qat`.

### Output

Results are written to `{output_dir}/observatory/` (or per-stage subdirectories when stages are configured):

```
observatory/
├── report.json              # Full report (all metrics + histograms)
├── weight_stats.csv         # Weight distribution metrics
├── activation_stats.csv     # Output activation metrics
├── input_activation_stats.csv
├── quantization_errors.csv  # QDQ error metrics per layer
├── comparisons.csv          # Model comparison metrics
└── report.pdf               # Multi-page visualizations
```

See [`GenAIQuant/observatory/README.md`](GenAIQuant/observatory/README.md) for the full configuration reference and implementation details.