# Stylistic Fine-Tuning Pipeline: Data Preparation

This document outlines the data preparation workflow for fine-tuning a large language model to adopt a specific author's writing style based on a corpus of journal entries. The process is divided into two main stages: **Data Cleaning** and **Instructional Dataset Generation**.

## 1. Data Cleaning (`clean_journal_data.py`)

The initial phase focuses on sanitizing the raw text data to create a clean, consistent corpus for processing.

### Process:
- **Input:** Raw journal entries in `.txt` format, containing metadata and system artifacts.
- **Cleaning Operations:**
    1.  **Metadata Removal:** Strips headers and metadata blocks (e.g., `Date:`, `Weather:`, `Location:`).
    2.  **Header Removal:** Removes all Markdown-style headers (`#`) to isolate the narrative prose.
    3.  **Whitespace Normalization:** Collapses multiple newlines and trims excess whitespace to ensure consistent paragraph structure.
    4.  **PII Redaction:** Replaces a predefined list of names with a `[PERSON]` token to protect privacy.
- **Entry Splitting:** Multi-entry exports (files with repeated `Date:` lines) are split into per-entry files named with an `_entry_####` suffix.
- **Output:** Cleaned `.txt` files containing only the author's prose, saved to the `/data/processed_data` directory.

---

## 2. Instructional Dataset Generation (`prepare_instruction_data.py`)

This stage transforms the cleaned prose into a structured dataset optimized for instruction fine-tuning. The goal is to teach the model a practical task: expanding a summary into a full-length entry in the target style.

### Process:
- **Input:** The cleaned journal entries from the previous stage.
- **Core Task Generation:**
    1.  **Summarization:** Each full journal entry is passed to a local LLM endpoint, which generates a concise, 3-5 point bulleted summary. This summary serves as the "input" for the fine-tuning task.
    2.  **Instruction Formatting:** The summary and the original entry are formatted into a JSONL object with a `user` (instruction) and `assistant` (output) pair.
        -   **User Instruction:** "Draft a journal entry in a thoughtful, introspective style based on these key points: [Generated Summary]"
        -   **Assistant Output:** The full, original journal entry.
    3.  **Split by Directory:** Any files under a `validation/` subfolder are routed into the validation set. All other files go to training.
- **Output:** `train.jsonl` + `valid.jsonl` (with a `validation.jsonl` alias) in `/data/training_data`.

#### OpenAI Summarization (Optional)
- Use `prepare_instruction_data_openai.py` to generate bullet summaries via OpenAI.
- Requires `OPENAI_API_KEY` in `.env`.
- Configure the model with `OPENAI_SUMMARY_MODEL` (default: `gpt-4o-mini`).

This two-step process ensures that the model is not only exposed to the author's style but is actively trained on a practical, generative task, leading to a more capable and controllable fine-tuned model.
