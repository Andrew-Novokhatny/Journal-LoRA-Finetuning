#!/usr/bin/env python3
import json
import os
import shutil

import requests
try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - optional dependency
    tqdm = None

# --- Configuration ---
PROCESSED_DATA_DIR = "finetuning-v2/data/processed_data"
TRAINING_DATA_DIR = "finetuning-v2/data/training_data"
TRAIN_FILE = "train.jsonl"
VALID_FILE = "valid.jsonl"
VALIDATION_FILE = "validation.jsonl"
COMBINED_FILE = "training_data.jsonl"
WRITE_COMBINED_JSONL = os.environ.get("WRITE_COMBINED_JSONL", "0") == "1"
LLM_API_ENDPOINT = "http://127.0.0.1:8080/v1/chat/completions"
REQUEST_TIMEOUT_SECONDS = 180
MAX_BULLETS = 5
SPECIAL_TOKENS = {"<end_of_turn>", "<eos>", "<|eot_id|>"}
VALIDATION_DIR_NAME = "validation"


def is_validation_path(file_path, processed_dir):
    rel_path = os.path.relpath(file_path, processed_dir)
    path_parts = os.path.normpath(rel_path).split(os.sep)
    return VALIDATION_DIR_NAME in path_parts


def summarize_entry_with_llm(entry_text, session):
    """
    Summarizes a journal entry into 3-5 bullet points using a local LLM API.
    """
    prompt = (
        "Summarize the following journal entry into a concise list of 3 to 5 bullet points. "
        "The summary should capture the main activities, observations, and feelings expressed. "
        "Each bullet point should be a complete sentence.\n\n"
        "Journal Entry:\n"
        f"{entry_text}\n"
    )

    payload = {
        "model": "local-model",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.5,
        "max_tokens": 150,
    }

    try:
        response = session.post(
            LLM_API_ENDPOINT, json=payload, timeout=REQUEST_TIMEOUT_SECONDS
        )
        response.raise_for_status()

        summary_text = response.json()["choices"][0]["message"]["content"]
        bullets = []
        for line in summary_text.splitlines():
            line = line.strip()
            if not line:
                continue
            if line.startswith(("-", "*")):
                line = line[1:].strip()
            line = line.strip(" *")
            if line.lower().startswith("summary"):
                _, _, remainder = line.partition(":")
                line = remainder.strip()
            for token in SPECIAL_TOKENS:
                line = line.replace(token, "").strip()
            if not line or line in SPECIAL_TOKENS:
                continue
            bullets.append(line)

        if len(bullets) > MAX_BULLETS:
            bullets = bullets[:MAX_BULLETS]
        if not bullets:
            return ["Placeholder bullet: Empty summary from model."]
        return bullets

    except requests.exceptions.RequestException as exc:
        print("\n---! API Error !---")
        print(f"Could not connect to the LLM API at {LLM_API_ENDPOINT}.")
        print("Please ensure your local model server is running.")
        print(f"Error details: {exc}")
        print("-------------------\n")
        return ["Placeholder bullet: Could not generate summary due to API error."]


def create_instructional_dataset(processed_dir, training_dir):
    """
    Generates train/validation JSONL datasets for instruction fine-tuning.
    """
    if not os.path.exists(training_dir):
        os.makedirs(training_dir)

    if not os.path.exists(processed_dir):
        print(f"Error: Processed data directory not found at '{processed_dir}'")
        return

    combined_path = os.path.join(training_dir, COMBINED_FILE)
    if not WRITE_COMBINED_JSONL and os.path.exists(combined_path):
        try:
            os.remove(combined_path)
        except OSError:
            pass

    files_to_process = []
    for root, _, files in os.walk(processed_dir):
        for filename in files:
            if filename.endswith((".txt", ".md")):
                files_to_process.append(os.path.join(root, filename))
    files_to_process.sort()

    if not files_to_process:
        print(f"No .txt files found in '{processed_dir}'.")
        return

    train_files = []
    valid_files = []
    for file_path in files_to_process:
        if is_validation_path(file_path, processed_dir):
            valid_files.append(file_path)
        else:
            train_files.append(file_path)

    print(
        "Found files to process: "
        f"{len(train_files)} train, {len(valid_files)} validation."
    )

    session = requests.Session()

    def log(message):
        if tqdm:
            tqdm.write(message)
        else:
            print(message)

    def build_records(file_paths, label):
        total_files = len(file_paths)
        if total_files == 0:
            return []

        progress = (
            tqdm(file_paths, desc=f"Summarizing ({label})", unit="file", ascii=True)
            if tqdm
            else file_paths
        )
        records = []
        for i, file_path in enumerate(progress, start=1):
            display_name = os.path.relpath(file_path, processed_dir)
            if tqdm:
                progress.set_postfix(file=display_name)
            else:
                print(f"Processing {label} file {i}/{total_files}: {display_name}")
            with open(file_path, "r", encoding="utf-8") as f:
                journal_entry = f.read()

            if not journal_entry.strip():
                log("  - Skipping empty file.")
                continue

            bullets = summarize_entry_with_llm(journal_entry, session)
            bullet_string = "\n".join(f"- {b}" for b in bullets)

            formatted_entry = {
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "Draft a journal entry in a thoughtful, introspective style "
                            f"based on these key points:\n{bullet_string}"
                        ),
                    },
                    {"role": "assistant", "content": journal_entry},
                ]
            }
            records.append(formatted_entry)
        return records

    train_records = build_records(train_files, "train")
    valid_records = build_records(valid_files, "validation")

    train_path = os.path.join(training_dir, TRAIN_FILE)
    with open(train_path, "w", encoding="utf-8") as f:
        for entry in train_records:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    valid_path = os.path.join(training_dir, VALID_FILE)
    with open(valid_path, "w", encoding="utf-8") as f:
        for entry in valid_records:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    validation_path = os.path.join(training_dir, VALIDATION_FILE)
    if os.path.exists(validation_path) or os.path.islink(validation_path):
        try:
            os.remove(validation_path)
        except OSError:
            pass
    try:
        os.symlink(VALID_FILE, validation_path)
    except OSError:
        shutil.copyfile(valid_path, validation_path)

    if WRITE_COMBINED_JSONL:
        combined_path = os.path.join(training_dir, COMBINED_FILE)
        with open(combined_path, "w", encoding="utf-8") as f:
            for entry in train_records + valid_records:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    print("\nDataset creation complete.")
    print(f"Saved {len(train_records)} training entries to '{train_path}'.")
    print(f"Saved {len(valid_records)} validation entries to '{valid_path}'.")
    if os.path.islink(validation_path):
        print(f"Validation alias created at '{validation_path}'.")
    else:
        print(f"Validation alias copied to '{validation_path}'.")
    if WRITE_COMBINED_JSONL:
        print(f"Saved combined entries to '{combined_path}'.")


if __name__ == "__main__":
    create_instructional_dataset(PROCESSED_DATA_DIR, TRAINING_DATA_DIR)
