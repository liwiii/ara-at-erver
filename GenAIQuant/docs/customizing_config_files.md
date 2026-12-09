## Configuration Reference

This document describes all configuration parameters available in GenAIQuant YAML config files. Use this reference to customize quantization settings, evaluation tasks, and algorithm-specific options for your models.

### Table of Contents

- [Configuration Reference](#configuration-reference)
  - [Table of Contents](#table-of-contents)
  - [General Settings](#general-settings)
  - [Evaluation Configuration](#evaluation-configuration)
  - [Weight Quantization (`w_qconfig`)](#weight-quantization-w_qconfig)
  - [Activation Quantization (`a_qconfig`)](#activation-quantization-a_qconfig)
  - [Algorithm-Specific Parameters](#algorithm-specific-parameters)
    - [Outlier Reduction (QuaRot)](#outlier-reduction-quarot)
    - [Bit Allocation (ShortGPT)](#bit-allocation-shortgpt)
    - [Post-Training Quantization (GPTQ)](#post-training-quantization-gptq)
    - [Quantization Aware Training (EfficientQAT)](#quantization-aware-training-efficientqat)
    - [Quantization Aware Training with MBQ (EfficientQAT + MBQ)](#quantization-aware-training-with-mbq-efficientqat--mbq)

### General Settings

| Parameter      | Type | Default      | Description                                         |
| -------------- | ---- | ------------ | --------------------------------------------------- |
| `device`     | str  | `"cuda:0"` | Device for quantization (`cpu`, `cuda:0`, etc.) |
| `output_dir` | Path | `"output"` | Directory for saving outputs and logs               |

### Evaluation Configuration

| Parameter                      | Type           | Default    | Description                                                                                 |
| ------------------------------ | -------------- | ---------- | ------------------------------------------------------------------------------------------- |
| `evaluation`                 | dict/null      | `null`   | Evaluation config (set to `null` to disable)                                              |
| `evaluation.tasks`           | dict[str, Any] | (required) | Mapping of `task_name -> task_config` (either `null` or a dict of task-specific kwargs) |
| `evaluation.device_map`      | str            | `"auto"` | Device placement strategy used when loading the model for evaluation                        |
| `evaluation.no_quantization` | bool           | `false`  | Disable both weight and activation quantization (evaluation-only)                           |

GenAIQuant routes tasks to the appropriate backend based on `task_name`:

- **LLM tasks (lm-eval)**: any task name known to `lm_eval` (e.g., `mmlu`, `arc_challenge`, `hellaswag`, `gsm8k`). You can pass kwargs like `num_fewshot`, `batch_size`, and other `lm_eval.simple_evaluate(...)` task args.
- **Perplexity (custom)**: `wikitext` supports `seq_len`, `batch_size`, and `num_samples`.
- **VLM tasks (VLMEvalKit)**: dataset names such as `MMBench_dev_en` or `TextVQA_VAL`. Each entry is a dict that typically includes `class` (e.g., `ImageMCQDataset`, `ImageVQADataset`) and `dataset` (usually the same string), plus optional dataset-specific args like `num_samples` (and video datasets may accept `fps`/`nframe`).

**Example: LLM evaluation (`configs/llama_3_2_1b/eqat.yaml`)**

```yaml
evaluation:
  no_quantization: false
  tasks:
    mmlu:
      num_fewshot: 5
    gsm8k:
      num_fewshot: 5
    arc_challenge: null
```

**Example: VLM evaluation (`configs/qwen2_5_vl_3b/quarot_mbq.yaml`)**

```yaml
evaluation:
  no_quantization: false
  tasks:
    MMBench_dev_en:
      class: ImageMCQDataset
      dataset: MMBench_dev_en
    TextVQA_VAL:
      class: ImageVQADataset
      dataset: TextVQA_VAL
```

### Weight Quantization (`w_qconfig`)

Configure weight quantization separately for language and vision components:

| Parameter                   | Type     | Default | Description                             |
| --------------------------- | -------- | ------- | --------------------------------------- |
| `language.n_bits`         | int      | 4       | Weight bitwidth for language components |
| `language.group_size`     | int/null | 64      | Group size (`null` = per-channel)     |
| `language.is_two_power`   | bool     | false   | Restrict scales to powers of two        |
| `language.offset_enabled` | bool     | true    | Enable asymmetric quantization          |
| `vision.*`                | -        | varies  | Same parameters for vision tower        |

### Activation Quantization (`a_qconfig`)

Configure activation quantization with similar structure:

| Parameter                   | Type     | Default | Description                                |
| --------------------------- | -------- | ------- | ------------------------------------------ |
| `language.n_bits`         | int      | 8       | Activation bitwidth (4-8 typical)          |
| `language.group_size`     | int/null | 64      | Group size (`null` = per-tensor)         |
| `language.is_two_power`   | bool     | true    | Power-of-two scales for faster computation |
| `language.offset_enabled` | bool     | false   | Enable asymmetric quantization             |

### Algorithm-Specific Parameters

#### Outlier Reduction (QuaRot)

| Parameter              | Type     | Default         | Description                                                                                                                                           |
| ---------------------- | -------- | --------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------- |
| `algorithm`          | str      | `"QuaRot"` | Algorithm choice                                                                                                                                      |
| `online`             | bool     | false           | Use runtime activation hooks                                                                                                                          |
| `rotate_mode`        | str      | `"hadamard"`  | Rotation type (`hadamard`, `random`)                                                                                                              |


#### Bit Allocation (ShortGPT)

| Parameter                  | Type      | Default        | Description                                                                                                                                                                                                                               |
| -------------------------- | --------- | -------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `algorithm`              | str       | `"ShortGpt"` | Algorithm used for bit allocation                                                                                                                                                                                                         |
| `dataset_name`           | str       | `"wikitext"` | Calibration dataset name or local path. LLM supports local text paths (`.json`, `.jsonl`, `.csv`, `.parquet`, or directory). VLM supports local multimodal paths (`metadata.jsonl`/`validation.jsonl` or `save_to_disk()`). |
| `num_samples`            | int       | 128            | Number of calibration samples                                                                                                                                                                                                             |
| `seq_len`                | int       | 1024           | Sequence length per calibration sample                                                                                                                                                                                                    |
| `seed`                   | int       | 0              | Random seed for calibration sampling                                                                                                                                                                                                      |
| `cache_calibration_data` | bool      | `false`      | Cache calibration data for reuse across runs                                                                                                                                                                                              |
| `prune_percentage`       | float     | 0.25           | Fraction of layers reduced to the lowest bitwidth option                                                                                                                                                                                  |
| `extra_modalities`       | list[str] | `[]`         | Additional modalities (e.g. vision) to apply bit allocation beyond text                                                                                                                                                                   |

ShortGPT VLM dataset behavior:

- VLM: if `dataset_name` is a local path, ShortGPT loads it as a local multimodal dataset.
- VLM compatibility fallback: if `dataset_name` is not a local path, ShortGPT uses the default Hugging Face VLM calibration dataset.

#### Post-Training Quantization (GPTQ)

| Parameter        | Type | Default        | Description                            |
| ---------------- | ---- | -------------- | -------------------------------------- |
| `algorithm`    | str  | `"Gptq"`     | Algorithm choice                       |
| `dataset_name` | str  | `"wikitext"` | Calibration dataset name or local path |
| `num_samples`  | int  | 128            | Number of calibration samples          |

GPTQ dataset behavior:

- GPTQ quantization mode/bit-width/grouping are inherited from `w_qconfig.language` (`n_bits`, `offset_enabled`, `group_size`).
- LLM: `dataset_name` accepts built-in aliases (`wikitext`, `c4`) or local text paths (`.json`, `.jsonl`, `.csv`, `.parquet`, or directory).
- VLM: if `dataset_name` is a local path, GPTQ loads it as a local multimodal dataset (`metadata.jsonl`/`validation.jsonl` or `save_to_disk()` format).
- VLM compatibility fallback: if `dataset_name` is not a local path, GPTQ keeps existing behavior and uses the default Hugging Face VLM calibration dataset.

#### Quantization Aware Training (EfficientQAT)

| Parameter                | Type     | Default                     | Description                                                                                                                                                                                                                                                                                                                                 |
| ------------------------ | -------- | --------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `algorithm`            | str      | `"EfficientQat"`          | Algorithm choice                                                                                                                                                                                                                                                                                                                            |
| `cache_dir`            | str      | `"./cache/EfficientQAT/"` | Cache directory                                                                                                                                                                                                                                                                                                                             |
| `save_quant_dir`       | bool     | true                        | Save quantized model                                                                                                                                                                                                                                                                                                                        |
| `dataset_name`         | str      | `"wikitext"`              | Calibration dataset name/path. For text-only QAT, this is resolved via `DatasetProvider`. For multimodal BlockAP (`multimodal: true`), this is passed to `get_vl_dataset`. You can also pass a local path (folder with `metadata.jsonl`/`validation.jsonl` or HF `save_to_disk()` output). Options: `wikitext`, `redpajama` |
| `training_seqlen`      | int      | 2048                        | Training sequence length                                                                                                                                                                                                                                                                                                                    |
| `train_size`           | int      | 4096                        | Number of training samples                                                                                                                                                                                                                                                                                                                  |
| `train_size_in_memory` | int/null | `null`                    | Optional RAM cap for calibration samples; enabling it activates a streaming ring-buffer loader that adds overhead, so keep it `null` unless the full dataset cannot fit in memory                                                                                                                                                         |
| `val_size`             | int      | 64                          | Number of validation samples                                                                                                                                                                                                                                                                                                                |
| `multimodal`           | bool     | false                       | Enable for VLMs; switches calibration over to `get_vl_dataset` and requires a processor                                                                                                                                                                                                                                                   |
| `batch_size`           | int      | 2                           | Training batch size                                                                                                                                                                                                                                                                                                                         |
| `seed`                 | int      | 0                           | Random seed for calibration sampling/training setup                                                                                                                                                                                                                                                                                         |
| `epochs`               | int      | 2                           | Number of training epochs                                                                                                                                                                                                                                                                                                                   |
| `w_bits`               | int      | 4                           | Weight bitwidth                                                                                                                                                                                                                                                                                                                             |
| `group_size`           | int      | 128                         | Quantization group size                                                                                                                                                                                                                                                                                                                     |
| `quant_lr`             | float    | 1e-4                        | Learning rate for quantization params                                                                                                                                                                                                                                                                                                       |
| `weight_lr`            | float    | 1e-5                        | Learning rate for model weights                                                                                                                                                                                                                                                                                                             |
| `min_lr_factor`        | int      | 20                          | Min LR scaling factor                                                                                                                                                                                                                                                                                                                       |
| `clip_grad`            | float    | 0.5                         | Gradient clipping threshold                                                                                                                                                                                                                                                                                                                 |
| `wd`                   | int      | 0                           | Weight decay                                                                                                                                                                                                                                                                                                                                |
| `early_stop`           | int      | 0                           | Early stopping patience (`0` = disabled)                                                                                                                                                                                                                                                                                                  |
| `off_load_to_disk`     | bool     | false                       | Offload data to disk                                                                                                                                                                                                                                                                                                                        |
| `e2e`                  | dict     | `{}`                      | E2E configuration (`qat.e2e`)                                                                                                                                                                                                                                                                                                             |
| `mbq`                  | dict     | `{}`                      | MBQ configuration(`qat.mbq`)                                                                                                                                                                                                                                                                                                              |

**When to use `train_size_in_memory`:** The default `null` value keeps the entire calibration set in RAM so blocks can reuse cached activations with minimal compute. Setting a positive value that is smaller than `train_size` switches EfficientQAT to the ring-buffer path, which streams smaller chunks through the model, recomputes activations each time, and therefore costs noticeably more wall-clock time. Only enable it when memory pressure forces you to; otherwise leave it unset for the best runtime/accuracy trade-off.

**E2E Configuration (`qat.e2e`)**

| Parameter                       | Type  | Default    | Description                                                      |
| ------------------------------- | ----- | ---------- | ---------------------------------------------------------------- |
| `dataset_name`                | str   | `null`   | Dataset key for the E2E loader Option:`alpaca`                 |
| `pt_context_len`              | int   | `null`   | Context length used for pretraining-style datasets               |
| `gradient_checkpointing`      | bool  | `false`  | Enable PyTorch gradient checkpointing for memory-bound runs      |
| `learning_rate`               | float | `null`   | Learning rate for the E2E optimizer                              |
| `predict_with_generate`       | bool  | `false`  | Whether to call `generate` for validation                      |
| `eval_dataset_size`           | int   | `null`   | Number of evaluation samples                                     |
| `max_train_samples`           | int   | `null`   | Cap on training samples                                          |
| `max_eval_samples`            | int   | `null`   | Cap on eval samples                                              |
| `train_on_source`             | bool  | `false`  | If true, includes the source portion of SFT pairs in the loss    |
| `conv_temp`                   | str   | `null`   | Conversation template (e.g.,`llama-2`) for chat-style datasets |
| `w_bits`                      | int   | `null`   | Optional override of the quantization bitwidth used in E2E       |
| `allow_multimodal`            | bool  | `false`  | Must be true to launch E2E for multimodal models                 |
| `per_device_train_batch_size` | int   | 1          | Per-device batch size for E2E training                           |
| `gradient_accumulation_steps` | int   | 16         | Gradient accumulation steps for E2E training                     |
| `max_grad_norm`               | float | 0.3        | Gradient clipping threshold for E2E training                     |
| `lr_scheduler_type`           | str   | `cosine` | Scheduler type passed into HF trainer                            |
| `warmup_ratio`                | float | 0.03       | Warmup ratio for the scheduler                                   |
| `logging_steps`               | int   | 10         | Logging interval for the trainer                                 |
| `seed`                        | int   | 0          | Seed used by the E2E trainer/data pipeline                       |

#### Quantization Aware Training with MBQ (EfficientQAT + MBQ)

**MBQ Configuration (`qat.mbq`)**

| Parameter                     | Type                                        | Default                       | Description                                                                                                                                                                                                                                                                                                                                                                                                              |
| ----------------------------- | ------------------------------------------- | ----------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `enabled`                   | bool                                        | `false`                     | Turns MBQ on (runs only for multimodal models and requires a working processor)                                                                                                                                                                                                                                                                                                                                          |
| `dataset_name`              | str                                         | `lmms-lab/COCO-Caption2017` | Vision-language calibration dataset understood by `get_vl_dataset`. Supports HF dataset names (e.g., `lmms-lab/COCO-Caption2017`, `AIMClab-RUC/COCO-CN`) or a local path. Local paths can be either a folder with `metadata.jsonl`/`validation.jsonl` (rows contain `image_path` + `caption`) or a HF dataset saved via `save_to_disk()` with `image`/`image_path` and `caption`/`text` columns. |
| `batch_size`                | int                                         | 2                             | Batch size for the KD loop                                                                                                                                                                                                                                                                                                                                                                                               |
| `epochs`                    | int                                         | 2                             | Number of passes over the MBQ calibration set                                                                                                                                                                                                                                                                                                                                                                            |
| `w_bits`                    | int                                         | 4                             | Bitwidth for vision QuantLinear wrappers                                                                                                                                                                                                                                                                                                                                                                                 |
| `group_size`                | int                                         | 128                           | Group size for vision QuantLinear wrappers                                                                                                                                                                                                                                                                                                                                                                               |
| `real_quant`                | bool                                        | `false`                     | Reserved for future use (not currently consumed by the MBQ loop)                                                                                                                                                                                                                                                                                                                                                         |
| `teacher_device`            | str/null                                    | `null`                      | Device that holds the teacher copy (defaults to `quantization.device`)                                                                                                                                                                                                                                                                                                                                                 |
| `early_stop`                | int                                         | 0                             | Number of evaluation windows without improvement before stopping (0 disables)                                                                                                                                                                                                                                                                                                                                            |
| `off_load_to_disk`          | bool                                        | `false`                     | Reserved for future use (not currently consumed by the MBQ loop)                                                                                                                                                                                                                                                                                                                                                         |
| `mode`                      | `Literal["block","kd_block","global_kd"]` | `"block"`                   | Training mode selector                                                                                                                                                                                                                                                                                                                                                                                                   |
| `kd_enabled`                | bool                                        | `true`                      | MBQ requires KD so this must remain true                                                                                                                                                                                                                                                                                                                                                                                 |
| `tau`                       | float                                       | 0.7                           | Temperature for the KD softmax                                                                                                                                                                                                                                                                                                                                                                                           |
| `kd_weight`                 | float                                       | 1.0                           | Overall KD scaling factor                                                                                                                                                                                                                                                                                                                                                                                                |
| `vision_weight`             | float                                       | 0.1                           | Relative weight assigned to image tokens during KD                                                                                                                                                                                                                                                                                                                                                                       |
| `language_weight`           | float                                       | 1.0                           | Relative weight assigned to language tokens                                                                                                                                                                                                                                                                                                                                                                              |
| `reweight`                  | bool                                        | `true`                      | Balance per-modality losses by token count                                                                                                                                                                                                                                                                                                                                                                               |
| `train_size`                | int/null                                    | `null`                      | Override for MBQ train samples (falls back to `qat.train_size`)                                                                                                                                                                                                                                                                                                                                                        |
| `val_size`                  | int/null                                    | `null`                      | Override for MBQ val samples (falls back to `qat.val_size`)                                                                                                                                                                                                                                                                                                                                                            |
| `vision_token_ids`          | list[int]                                   | `[]`                        | Explicit image-token IDs; inferred from the processor when empty                                                                                                                                                                                                                                                                                                                                                         |
| `vision_bitwidth_overrides` | dict[str, int]                              | `{}`                        | Optional per-module bitwidth overrides inside the vision tower                                                                                                                                                                                                                                                                                                                                                           |

Local VLM datasets: the loader auto-detects the image column (prefers HF Image features or common names like `image`, `image_path`, `file_name`) and the caption column (aliases like `caption`, `text`, `prompt`, `question`, etc.). If no caption alias matches in a local dataset, the first non-metadata string column is used. For HF datasets without captions, MBQ proceeds with empty captions.

MBQ writes `mbq_best_scales.pt` and `mbq_final_scales.pt` into `output_dir` so you can reuse the learned quantizer parameters.

**Note:** MBQ runs only for multimodal models (`model.is_multimodal`) when `qat.mbq.enabled: true` and a processor can be loaded.
