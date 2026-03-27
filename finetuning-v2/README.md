# Local LLM Fine-Tuning for Personalized Style: A Case Study

This repository contains a complete, reproducible pipeline for fine-tuning local Large Language Models (LLMs) on a personal dataset to capture a unique writing style. It is designed for execution on Apple Silicon hardware using the MLX framework.

## 1. Project Overview & Hypothesis

This project documents a reproducible pipeline for fine-tuning local Large Language Models (LLMs) on personal text data to capture a unique writing style.

**Hypothesis:** By using Low-Rank Adaptation (LoRA), we can efficiently adapt a general-purpose instruction-tuned model (like Llama 3.2 8B or Gemma 3 12B) to mimic a specific author's style. The goal is to create a model that can generate prose in the author's voice when given a simple set of bullet points as a prompt.

## 2. Methodology

### 2.1. Data Preparation & Synthesis

A key challenge was that the source data (journal entries) only represented the desired *output*. The corresponding *input* (bullet points) needed to be synthesized.

1.  **PII Cleaning (`analyze_data.py`):** Raw journal entries are scrubbed of personally identifiable information (names, dates) to create a clean dataset. This script also generates a report on word counts and vocabulary statistics.
2.  **Input Synthesis (`prepare_instruction_data.py`):** A summarization model is used to "reverse-engineer" each cleaned journal entry into 3-5 key bullet points. The script contains a placeholder for this logic, which should be replaced with a call to a local LLM or API.
3.  **Instruction Formatting:** The data is then formatted into a JSONL file suitable for instruction fine-tuning, with each entry containing the generated bullets (`user` role) and the original journal entry (`assistant` role).

### 2.2. Models & Hardware

-   **Target Models:**
    -   `meta-llama/Llama-3.2-8B-Instruct`
    -   `google/gemma-3-12b-it`
-   **Hardware:** Apple MacBook with M4 CPU and 24GB of Unified Memory.
-   **Framework:** Apple MLX (`mlx-lm`)

### 2.3. Fine-Tuning with LoRA (`config_lora.yaml`)

A conservative LoRA configuration was chosen to ensure stable training within the 24GB memory constraint. Key parameters are documented in `config_lora.yaml`.

-   **LoRA Rank:** 16
-   **LoRA Alpha:** 32
-   **Learning Rate:** 1e-5 (with Cosine Decay recommended)
-   **Effective Batch Size:** 4 (Batch size of 1 with 4 gradient accumulation steps)
-   **Gradient Clipping:** 1.0 (to be implemented in the training script)

## 3. How to Run This Project

### Step 1: Setup
Clone the repository and install necessary Python packages.
```bash
pip install mlx-lm sentence-transformers
```

### Step 2: Download Models
This can take a while and requires significant disk space.
```bash
sh finetuning-v2/setup_models.sh
```

### Step 3: Prepare Data
## 5. Validation & Decoding Configuration

Once adapters are trained, the validation utilities under `models/<model>/validation` provide side-by-side quality checks with configurable sampling controls.

- Both [models/gemma/validation/validation.py](models/gemma/validation/validation.py) and [models/Llama/validation/validation.py](models/Llama/validation/validation.py) accept `--temperature`, `--top-p`, `--repetition-penalty`, and `--max-tokens` in addition to dataset/model paths. Internally these flags are routed through MLX samplers so every run is reproducible.
- Recommended journal settings (January 2026): `temperature=0.85`, `top_p=0.92`, `repetition_penalty=1.07`, `max_tokens=1400`, with `--num-samples -1` to score the full validation split.
- Example commands:

```bash
# Gemma 3 12B adapter validation
python models/gemma/validation/validation.py \
    --model-path models/gemma \
    --adapter-path models/gemma/adapter_checkpoints/journal_v2 \
    --data-path data/training_data/valid.jsonl \
    --output-dir models/gemma/validation/validation_results \
    --num-samples -1 \
    --temperature 0.85 --top-p 0.92 \
    --repetition-penalty 1.07 --max-tokens 1400

# Llama 3.2 8B adapter validation
python models/Llama/validation/validation.py \
    --model-path models/Llama \
    --adapter-path models/Llama/adapter_checkpoints/journal_v2 \
    --data-path data/training_data/valid.jsonl \
    --output-dir models/Llama/validation/validation_results \
    --num-samples -1 \
    --temperature 0.85 --top-p 0.92 \
    --repetition-penalty 1.07 --max-tokens 1400
```

- The resulting CSVs feed [generate_validation_report.py](generate_validation_report.py), which now writes [VALIDATION_COMPARISON_V3.md](VALIDATION_COMPARISON_V3.md) containing prompt/ground-truth pairs alongside both model outputs and per-sample ROUGE-L, semantic similarity, and latency metrics.

Place your raw journal entries (`.txt` or `.md`) into the `finetuning-v2/data/raw_data/` directory.
```bash
# Clean data, split multi-entry exports, and generate stats
python finetuning-v2/analyze_data.py

# Synthesize instruction data (writes train.jsonl/valid.jsonl; uses any validation/ subfolder)
python finetuning-v2/prepare_instruction_data.py

# Or use OpenAI for summarization (requires OPENAI_API_KEY in .env)
python finetuning-v2/prepare_instruction_data_openai.py
```

### Step 4: Fine-Tuning
This example uses the `mlx-lm` library's LoRA training script.
```bash
python -m mlx_lm.lora \
    --model finetuning-v2/models/Llama \
    --train \
    --data finetuning-v2/data/training_data \
    --adapter-path finetuning-v2/models/Llama/adapter_checkpoints/my_adapter \
    --lora-rank 16 \
    --lora-alpha 32 \
    --batch-size 1 \
    --grad-accumulation-steps 4 \
    --learning-rate 1e-5 \
    --iters 1000 \
    --save-every 100
```
*Note: The command above uses arguments. You may need a custom training script to load hyperparameters directly from `config_lora.yaml`.*

### Step 5: Evaluation
Compare the fine-tuned model against the base model.
```bash
python finetuning-v2/evaluate_style.py \
    --base-model finetuning-v2/models/Llama \
    --adapter finetuning-v2/models/Llama/adapter_checkpoints/my_adapter/adapters.npz
```
*Note: The path to the adapter file might differ slightly based on the `mlx-lm` version.*

## 4. Results (Placeholder)

The following table will be populated by the `evaluate_style.py` script. The goal is to see a decrease in perplexity and an increase in style similarity after fine-tuning.

| Model                       | Metric                  | Base Model Score | Fine-Tuned Score | Improvement | 
| --------------------------- | ----------------------- | ---------------- | ---------------- | ----------- | 
| **Llama 3.2 8B**            | Perplexity (Lower is better) | TBD              | TBD              | TBD         | 
|                             | Style Similarity (Higher is better) | TBD              | TBD              | TBD         | 
| **Gemma 3 12B**             | Perplexity (Lower is better) | TBD              | TBD              | TBD         | 
|                             | Style Similarity (Higher is better) | TBD              | TBD              | TBD         | 

---
*This project structure was generated by an AI assistant.*
