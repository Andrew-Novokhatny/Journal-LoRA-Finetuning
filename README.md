# Stylistic LLM Fine-Tuning: Journaling Case Study

This repository contains the complete pipeline and infrastructure used for my **RVA Tech 2026** presentation: *"Fine-Tuning Local LLMs for Personal Style: A Technical Deep Dive."*

It provides a reproducible workflow for adapting general-purpose instruction-tuned models (like Llama 3.2 8B and Gemma 3 12B) to mimic a specific author's writing style using **PEFT (LoRA)** on Apple Silicon.

## 🚀 Key Features

- **End-to-End Pipeline:** From raw text cleaning to instruction-tuning dataset synthesis.
- **MLX Optimization:** Tailored for Apple M-series chips with 24GB+ Unified Memory.
- **Reverse-Engineered Dataset Construction:** Automated summarization to create realistic "prompt -> response" pairs from flat text corpora.
- **Streamlit UI:** A functional journal interface that drives the fine-tuned adapters in real-time.
- **Performance-Optimized Server:** Custom Flask server built for high-throughput inference on local hardware.

## 📂 Repository Structure

- `finetuning-v2/`: Core training logic, data prep scripts, and LoRA configurations.
- `src/`: Inference infrastructure, including the MLX model server and Streamlit UI.
- `scripts/`: Utility scripts for managing the local server and training runs.
- `Fine_Tuning_LLMs_RVA_Tech_2026.pdf`: The original presentation slides.

## 🛠️ Getting Started

### 1. Installation
Ensure you have an Apple Silicon Mac and install the required dependencies:
```bash
pip install -r src/requirements.txt
pip install mlx-lm sentence-transformers
```

### 2. Data Preparation
Place your raw text samples in `finetuning-v2/data/raw_data/` and run the cleaning pipeline:
```bash
python finetuning-v2/analyze_data.py
python finetuning-v2/prepare_instruction_data.py
```

### 3. Fine-Tuning
Execute the training script (configured for 24GB Unified Memory):
```bash
sh finetuning-v2/fine-tuning-runner/run_llama_lora.sh full
```

### 4. Running the UI
Start the optimized model server and launch the Streamlit app:
```bash
sh scripts/start_optimized_server.sh
streamlit run src/pages/01_Journal.py
```

## 📊 Methodology

For a deep dive into the technical details (PEFT, IA^3 vs LoRA, Layer Pruning, etc.), please refer to the included [Presentation PDF](./Fine_Tuning_LLMs_RVA_Tech_2026.pdf) or the detailed [README in finetuning-v2/](./finetuning-v2/README.md).

## 📄 License
This project is for educational and research purposes. Please ensure you respect the terms of use for the base models (Llama, Gemma) provided by Meta and Google.

---
*Presented by dickleboof at RVA Tech 2026.*
