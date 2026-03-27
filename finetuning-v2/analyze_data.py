import glob
import os
import re
from collections import Counter
import json

import clean_journal_data

# --- Configuration ---
# These paths are relative to the project root directory
RAW_DATA_DIR = "finetuning-v2/data/raw_data"
PROCESSED_DATA_DIR = "finetuning-v2/data/processed_data"
REPORTS_DIR = "finetuning-v2/reports"

# PII Cleaning
# Basic regex for dates (YYYY-MM-DD, MM/DD/YYYY, etc.). Can be expanded.
DATE_PATTERNS = [
    r"\b\d{4}-\d{2}-\d{2}\b",
    r"\b\d{2}/\d{2}/\d{4}\b",
]

# Placeholder for names. A more robust solution would use NER.
# For now, we'll imagine a list of names to be replaced.
# In a real scenario, this could be populated from a contacts list or detected by an NER model.
NAMES_TO_REPLACE = {
    "John Doe": "[NAME]",
    "Jane Smith": "[NAME]",
    # Add more names as needed
}

def clean_pii(text):
    """
    Cleans Personally Identifiable Information (PII) from the text.
    - Replaces dates with [DATE].
    - Replaces specified names with [NAME].
    """
    for pattern in DATE_PATTERNS:
        text = re.sub(pattern, "[DATE]", text)

    for name, placeholder in NAMES_TO_REPLACE.items():
        text = re.sub(r"\b" + re.escape(name) + r"\b", placeholder, text, flags=re.IGNORECASE)

    return text

def analyze_and_clean_data(raw_data_dir, processed_data_dir):
    """
    Reads raw journal entries, analyzes them, cleans PII, and saves the processed files.
    """
    if not os.path.exists(processed_data_dir):
        os.makedirs(processed_data_dir)
    if not os.path.exists(REPORTS_DIR):
        os.makedirs(REPORTS_DIR)

    all_words = []
    total_word_count = 0
    source_file_count = 0
    output_file_count = 0
    stats = {}

    # Ensure the raw data directory exists
    if not os.path.exists(raw_data_dir):
        print(f"Error: Raw data directory not found at '{raw_data_dir}'")
        print("Please create it and add your journal files.")
        return

    for root, _, files in os.walk(raw_data_dir):
        for filename in files:
            if not filename.endswith((".txt", ".md")):
                continue

            file_path = os.path.join(root, filename)
            with open(file_path, "r", encoding="utf-8") as f:
                raw_text = f.read()

            source_file_count += 1
            raw_entries = clean_journal_data.split_entries(raw_text)
            cleaned_entries = []
            for entry in raw_entries:
                cleaned = clean_journal_data.clean_entry(entry)
                if not cleaned:
                    continue
                cleaned = clean_pii(cleaned)
                cleaned = cleaned.strip()
                if cleaned:
                    cleaned_entries.append(cleaned)

            if not cleaned_entries:
                continue

            rel_path = os.path.relpath(file_path, raw_data_dir)
            rel_base, _ = os.path.splitext(rel_path)
            rel_dir = os.path.dirname(rel_base)
            base_name = os.path.basename(rel_base)
            output_dir = os.path.join(processed_data_dir, rel_dir)
            os.makedirs(output_dir, exist_ok=True)

            pattern = os.path.join(output_dir, f"{base_name}_entry_*.txt")
            for stale_path in glob.glob(pattern):
                try:
                    os.remove(stale_path)
                except OSError:
                    pass

            single_output_path = os.path.join(processed_data_dir, f"{rel_base}.txt")
            if len(cleaned_entries) > 1 and os.path.exists(single_output_path):
                try:
                    os.remove(single_output_path)
                except OSError:
                    pass

            if len(cleaned_entries) == 1:
                output_rel_path = f"{rel_base}.txt"
                processed_file_path = os.path.join(processed_data_dir, output_rel_path)
                os.makedirs(os.path.dirname(processed_file_path), exist_ok=True)
                with open(processed_file_path, "w", encoding="utf-8") as f:
                    f.write(cleaned_entries[0])

                words = cleaned_entries[0].split()
                word_count = len(words)
                total_word_count += word_count
                all_words.extend(words)
                output_file_count += 1
                stats[output_rel_path] = {"word_count": word_count}
                continue

            for idx, entry_text in enumerate(cleaned_entries, start=1):
                output_filename = f"{base_name}_entry_{idx:04d}.txt"
                output_rel_path = os.path.join(rel_dir, output_filename)
                processed_file_path = os.path.join(processed_data_dir, output_rel_path)
                with open(processed_file_path, "w", encoding="utf-8") as f:
                    f.write(entry_text)

                words = entry_text.split()
                word_count = len(words)
                total_word_count += word_count
                all_words.extend(words)
                output_file_count += 1
                stats[output_rel_path] = {"word_count": word_count}

    # Generate overall statistics
    vocab_size = len(Counter(all_words))
    overall_stats = {
        "total_source_files": source_file_count,
        "total_files": output_file_count,
        "total_word_count": total_word_count,
        "vocabulary_size": vocab_size,
        "average_word_count_per_file": total_word_count / output_file_count if output_file_count > 0 else 0,
        "file_stats": stats
    }

    # Save report
    report_path = os.path.join(REPORTS_DIR, "data_analysis_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(overall_stats, f, indent=4)

    print(f"Data analysis complete. Report saved to {report_path}")
    print(f"Cleaned files saved to {processed_data_dir}")

if __name__ == "__main__":
    # To run this script:
    # 1. Place your raw journal entries (e.g., 'journal_1.txt') in the 
    #    'finetuning-v2/data/raw_data' directory.
    # 2. Run this script from the project's root directory:
    #    python finetuning-v2/analyze_data.py
    # 3. Cleaned files will appear in 'finetuning-v2/data/processed_data'.
    # 4. A summary report will be generated at 'finetuning-v2/reports/data_analysis_report.json'.
    analyze_and_clean_data(RAW_DATA_DIR, PROCESSED_DATA_DIR)
