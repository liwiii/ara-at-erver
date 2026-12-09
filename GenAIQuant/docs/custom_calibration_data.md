
# Custom Calibration Data

GenAIQuant supports loading custom calibration datasets for quantization. Your dataset must conform to a simple, single-column schema regardless of file format.

> **Note:** Local custom calibration data is supported for:
>
> - `quantization.bit_allocation.dataset_name` (ShortGPT LLM and VLM)
> - `quantization.ptq.dataset_name` (GPTQ LLM and VLM)
> - `quantization.qat.dataset_name` (EfficientQAT LLM)
> - `quantization.qat.mbq.dataset_name` (MBQ VLM)

### Schema Requirements

| Property          | Requirement              |
| ----------------- | ------------------------ |
| Column name       | Must be exactly `text` |
| Column type       | String                   |
| Number of columns | Exactly 1                |
| Rows              | At least 1 (non-empty)   |

### Supported File Formats

| Format     | Extensions            |
| ---------- | --------------------- |
| JSON Lines | `.jsonl`, `.json` |
| CSV        | `.csv`              |
| Parquet    | `.parquet`          |

You can point the loader at a **single file** or a **directory** containing multiple files of the same format. When a directory is provided, all matching files are merged into one dataset.

### How To Configure (LLM)

```yaml
quantization:
  bit_allocation:
    dataset_name: ./dummy_dataset_llm.jsonl
  ptq:
    dataset_name: ./dummy_dataset_llm.jsonl
```

For ShortGPT VLM runs, set `quantization.bit_allocation.dataset_name` to a local VLM dataset path. If it is not a local path, ShortGPT uses the default Hugging Face VLM calibration dataset for compatibility.

---

### JSONL Format (Recommended)

Each line must be a self-contained JSON object with a single `"text"` key.

**`calibration_data.jsonl`**

```
{"text": "The transformer architecture was introduced in the paper Attention Is All You Need."}
{"text": "Quantization reduces model size by representing weights with fewer bits."}
{"text": "Large language models are pre-trained on vast corpora of text data."}
{"text": "Post-training quantization applies weight compression after model training is complete."}
{"text": "Calibration data helps quantization algorithms minimize accuracy loss."}
```

---

### CSV Format

The CSV file must have a single column with the header `text`. Values containing commas or newlines must be quoted.

**`calibration_data.csv`**

```
text
The transformer architecture was introduced in the paper Attention Is All You Need.
Quantization reduces model size by representing weights with fewer bits.
Large language models are pre-trained on vast corpora of text data.
Post-training quantization applies weight compression after model training is complete.
Calibration data helps quantization algorithms minimize accuracy loss.
```

---

### VLM Custom Datasets (Local)

For multimodal local calibration:

- GPTQ: set `ptq.dataset_name` to a local path
- MBQ: set `qat.mbq.dataset_name` to a local path

Two formats are supported:

1. **Folder with `metadata.jsonl`**

   - Each line must include `image_path` and `caption`.
   - `image_path` can be relative to the folder.
   - If `validation.jsonl` exists beside `metadata.jsonl`, it will be used as the validation split; otherwise MBQ will create a split automatically.
   - Caption column names are auto-detected (e.g., `caption`, `text`, `prompt`, `question`, etc.). If no caption alias matches, the first non-metadata string column is used.
2. **HuggingFace dataset saved to disk**

   - Use `dataset.save_to_disk(<path>)`.
   - Must include `image` (or `image_path`) and `caption` (or `text`) columns.

Example `metadata.jsonl`:

```
{"image_path": "images/img1.png", "caption": "red square"}
{"image_path": "images/img2.png", "caption": "green square"}
```

Example GPTQ VLM config:

```yaml
quantization:
  ptq:
    dataset_name: ../dummy_dataset_vlm
    num_samples: 64
```

If `ptq.dataset_name` is not a local path for a VLM run, GPTQ falls back to the default Hugging Face VLM calibration dataset.
