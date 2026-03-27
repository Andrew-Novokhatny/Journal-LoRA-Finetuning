import os
import json
import argparse
import numpy as np
# Note: This script requires mlx_lm to be installed (`pip install mlx-lm`)
from mlx_lm import load, generate

# --- Placeholder for Sentence Embedding Model ---
# In a real scenario, you would use a library like sentence-transformers.
# Make sure to install it: `pip install sentence-transformers`
# from sentence_transformers import SentenceTransformer
#
# try:
#     embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
# except Exception as e:
#     print(f"Could not load SentenceTransformer model, will use placeholder. Error: {e}")
#     embedding_model = None
embedding_model = None # Force placeholder for now

def get_embeddings(text):
    """
    Generates sentence embeddings for a given text.
    If a real model is available, it uses it. Otherwise, a placeholder is used.
    """
    if embedding_model:
        return embedding_model.encode(text)
    else:
        # Simple average of ASCII values as a stand-in.
        # WARNING: This is NOT a meaningful representation and will not produce useful similarity scores.
        if not hasattr(get_embeddings, "has_warned"):
            print("\nWarning: Using placeholder for sentence embeddings. Cosine similarity results are for demonstration only.\n")
            get_embeddings.has_warned = True # Show warning only once
        if not text:
            return np.zeros(384) # Match the dimension of all-MiniLM-L6-v2
        return np.mean([ord(c) for c in text]) * np.ones(384)

def cosine_similarity(emb1, emb2):
    """Calculates cosine similarity between two embeddings."""
    if np.linalg.norm(emb1) == 0 or np.linalg.norm(emb2) == 0:
        return 0.0
    return np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))

def calculate_perplexity(model, tokenizer, text):
    """
    (Placeholder) Calculates a simplified perplexity score.
    A rigorous perplexity calculation is complex and involves calculating the
    model's loss on the text. The `mlx-lm` `eval` script is a good reference.
    This placeholder is for demonstration purposes.
    """
    if not hasattr(calculate_perplexity, "has_warned"):
        print("Warning: Perplexity calculation is a simplified placeholder and not a rigorous metric.\n")
        calculate_perplexity.has_warned = True # Show warning only once
    
    # Naive placeholder calculation
    word_count = len(text.split())
    if word_count == 0:
        return float('inf')
    return float(len(text) / word_count)


def evaluate_style(base_model_path, adapter_path, test_file):
    """
    Evaluates and compares a base model and a fine-tuned model on style imitation.
    """
    print(f"Loading base model from: {base_model_path}")
    base_model, tokenizer = load(base_model_path)

    print(f"Loading fine-tuned model with adapter from: {adapter_path}")
    ft_model, _ = load(base_model_path, adapter_path=adapter_path)

    if not os.path.exists(test_file):
        print(f"Error: Test file not found at '{test_file}'. A dummy file will not be created for evaluation.")
        return

    results = []
    print(f"\nProcessing test file: {test_file}")
    with open(test_file, "r") as f:
        for i, line in enumerate(f):
            item = json.loads(line)
            # Accommodate both JSONL formats
            prompt = item.get("prompt") or item.get("messages", [{}])[0].get("content", "")
            reference_text = item.get("response") or item.get("messages", [{}, {}])[1].get("content", "")

            if not prompt or not reference_text:
                continue

            print(f"\n--- [Entry {i+1}] ---")
            print(f"Prompt: {prompt[:100]}...")

            print("Generating from Base Model...")
            base_generated_text = generate(base_model, tokenizer, prompt=prompt, max_tokens=256, verbose=False)

            print("Generating from Fine-Tuned Model...")
            ft_generated_text = generate(ft_model, tokenizer, prompt=prompt, max_tokens=256, verbose=False)

            # --- Calculate Metrics ---
            base_ppl = calculate_perplexity(base_model, tokenizer, reference_text)
            ft_ppl = calculate_perplexity(ft_model, tokenizer, reference_text)

            ref_embedding = get_embeddings(reference_text)
            base_embedding = get_embeddings(base_generated_text)
            ft_embedding = get_embeddings(ft_generated_text)

            base_cosine_sim = cosine_similarity(ref_embedding, base_embedding)
            ft_cosine_sim = cosine_similarity(ref_embedding, ft_embedding)
            
            results.append({
                "prompt": prompt,
                "reference_text": reference_text,
                "base_model_output": base_generated_text,
                "ft_model_output": ft_generated_text,
                "metrics": {
                    "base_perplexity": base_ppl,
                    "ft_perplexity": ft_ppl,
                    "base_style_similarity": base_cosine_sim,
                    "ft_style_similarity": ft_cosine_sim,
                }
            })

    # --- Print Summary ---
    if not results:
        print("No results to summarize. Check test file format.")
        return
        
    avg_base_ppl = np.mean([r['metrics']['base_perplexity'] for r in results])
    avg_ft_ppl = np.mean([r['metrics']['ft_perplexity'] for r in results])
    avg_base_sim = np.mean([r['metrics']['base_style_similarity'] for r in results])
    avg_ft_sim = np.mean([r['metrics']['ft_style_similarity'] for r in results])

    print("\n\n--- Overall Evaluation Summary ---")
    print(f"Average Perplexity (Base): {avg_base_ppl:.2f} | (Finetuned): {avg_ft_ppl:.2f}")
    print(f"Average Style Similarity (Base): {avg_base_sim:.4f} | (Finetuned): {avg_ft_sim:.4f}")
    print("----------------------------------")

    # Save detailed results
    results_dir = "finetuning-v2/reports"
    if not os.path.exists(results_dir):
        os.makedirs(results_dir)
    results_path = os.path.join(results_dir, "evaluation_results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Detailed results saved to {results_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a fine-tuned model against its base model.")
    parser.add_argument("--base-model", type=str, default="finetuning-v2/models/Llama", help="Path to the base model directory.")
    parser.add_argument("--adapter", required=True, help="Path to the fine-tuned adapter file (e.g., adapter.npz) or directory.")
    parser.add_argument("--test-file", default="finetuning-v2/data/training_data/valid.jsonl", help="Path to the test file in JSONL format.")
    args = parser.parse_args()

    evaluate_style(args.base_model, args.adapter, args.test_file)
