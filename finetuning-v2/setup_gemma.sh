#!/bin/bash

# This script downloads the Gemma model for the LLM fine-tuning project.

# Ensure you are logged in to huggingface-cli before running this script.
# You can log in by running: huggingface-cli login

echo "Downloading gemma-2-2b-it..."
huggingface-cli download google/gemma-2-2b-it --local-dir finetuning-v2/models/gemma
