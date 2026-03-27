#!/bin/bash

# This script downloads the Llama model for the LLM fine-tuning project.

# Ensure you are logged in to huggingface-cli before running this script.
# You can log in by running: huggingface-cli login

echo "Downloading Llama-3.2-3B-Instruct..."
huggingface-cli download meta-llama/Llama-3.2-3B-Instruct --local-dir finetuning-v2/models/Llama
