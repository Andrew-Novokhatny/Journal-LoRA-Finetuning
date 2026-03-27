import glob
import os
import re

RAW_DATA_DIR = "finetuning-v2/data/raw_data"
PROCESSED_DATA_DIR = "finetuning-v2/data/processed_data"

ENTRY_START_RE = re.compile(r"(?im)^(?!\s*#)\s*Date\s*:\s+")
METADATA_LINE_RE = re.compile(r"(?im)^\s*(Date|Weather|Location|Topic)\s*:.*$")
HEADER_RE = re.compile(r"(?im)^\s*#.*$")


def split_entries(text):
    matches = list(ENTRY_START_RE.finditer(text))
    if not matches:
        return [text]

    entries = []
    for idx, match in enumerate(matches):
        start = match.start()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        entries.append(text[start:end])
    return entries


def clean_entry(text, names_to_redact=None):
    content = re.sub(r"<source>.*?</source>", "", text, flags=re.DOTALL)
    content = METADATA_LINE_RE.sub("", content)
    content = HEADER_RE.sub("", content)
    content = content.strip()
    content = re.sub(r"\n\s*\n", "\n\n", content)

    if names_to_redact:
        for name in names_to_redact:
            content = re.sub(r"\b" + re.escape(name) + r"\b", "[PERSON]", content)

    return content.strip()


def _remove_stale_outputs(output_dir, base_name):
    pattern = os.path.join(output_dir, f"{base_name}_entry_*.txt")
    for stale_path in glob.glob(pattern):
        try:
            os.remove(stale_path)
        except OSError:
            pass


def clean_journal_data():
    """
    Cleans journal entry text files by removing metadata, headers, and redacting PII.
    Splits multi-entry exports into per-entry files.
    """
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)

    # Placeholder for PII redaction
    names_to_redact = ["Anna", "Molly", "Alex", "Kate", "Tyler"]
    # To disable redaction, comment out the line above and uncomment the line below
    # names_to_redact = []

    files_to_process = []
    if not os.path.exists(RAW_DATA_DIR):
        print(f"Error: The directory '{RAW_DATA_DIR}' was not found.")
        return

    for root, _, files in os.walk(RAW_DATA_DIR):
        for filename in files:
            if filename.endswith((".txt", ".md")):
                files_to_process.append(os.path.join(root, filename))

    if not files_to_process:
        print(f"No .txt files found in '{RAW_DATA_DIR}'.")
        return

    files_to_process.sort()
    first_entry_sampled = False
    total_entries = 0

    for input_filepath in files_to_process:
        with open(input_filepath, "r", encoding="utf-8") as f:
            content = f.read()

        raw_entries = split_entries(content)
        cleaned_entries = []
        for entry in raw_entries:
            cleaned = clean_entry(entry, names_to_redact)
            if cleaned:
                cleaned_entries.append(cleaned)

        if not cleaned_entries:
            continue

        rel_path = os.path.relpath(input_filepath, RAW_DATA_DIR)
        rel_base, _ = os.path.splitext(rel_path)
        rel_dir = os.path.dirname(rel_base)
        base_name = os.path.basename(rel_base)
        output_dir = os.path.join(PROCESSED_DATA_DIR, rel_dir)
        os.makedirs(output_dir, exist_ok=True)

        _remove_stale_outputs(output_dir, base_name)
        single_output_path = os.path.join(PROCESSED_DATA_DIR, f"{rel_base}.txt")
        if len(cleaned_entries) > 1 and os.path.exists(single_output_path):
            try:
                os.remove(single_output_path)
            except OSError:
                pass

        if len(cleaned_entries) == 1:
            output_path = os.path.join(PROCESSED_DATA_DIR, f"{rel_base}.txt")
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(cleaned_entries[0])
            total_entries += 1
            if not first_entry_sampled:
                print(f"--- Sample of cleaned content from {rel_path} ---")
                print(cleaned_entries[0][:500])
                print("-------------------------------------------------")
                first_entry_sampled = True
            continue

        for idx, entry_text in enumerate(cleaned_entries, start=1):
            output_filename = f"{base_name}_entry_{idx:04d}.txt"
            output_path = os.path.join(output_dir, output_filename)
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(entry_text)
            total_entries += 1
            if not first_entry_sampled:
                print(f"--- Sample of cleaned content from {rel_path} ---")
                print(entry_text[:500])
                print("-------------------------------------------------")
                first_entry_sampled = True

    print(
        f"Processed {len(files_to_process)} source files into {total_entries} entries. "
        f"Cleaned files are in '{PROCESSED_DATA_DIR}'."
    )


if __name__ == "__main__":
    clean_journal_data()
