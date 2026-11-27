#!/bin/bash
# Generate the activations that main.py evaluates:
#
#   activations/DeepSeek-R1-Distill-Llama-8B_livecodebench_v5/question9/
#   activations/DeepSeek-R1-Distill-Qwen-7B_aime25/question0/
#
# Each run saves kvcache.pt, post_rope_queries.pt and outseq_sample0.json.
#
# Usage:
#   bash make_activations.sh
#   MODEL_DIR=/path/to/models/deepseek-ai bash make_activations.sh   # use local weights
#   CUDA_VISIBLE_DEVICES=0 MAX_NEW_TOKENS=6000 bash make_activations.sh
#
# Notes:
#   - MODEL_DIR is either the HF org name (weights are downloaded from the Hub) or a
#     local directory that holds both model folders. The model folder names must stay
#     "DeepSeek-R1-Distill-Llama-8B" / "DeepSeek-R1-Distill-Qwen-7B": the output folder
#     is named after the last component of --model_path, and main.py looks it up
#     the same way.
#   - Decoding is sampled (temperature 0.6, top_p 0.95) without a fixed seed, so every run
#     produces a different reasoning trace.
#   - main.py builds the full (num_heads x L x L) attention map per layer in fp32 on
#     a single GPU. MAX_NEW_TOKENS caps the sequence length L so that the evaluation fits
#     on a 48GB GPU.

set -e
cd "$(dirname "$0")"

MODEL_DIR="${MODEL_DIR:-deepseek-ai}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-6000}"

# DeepSeek-R1-Distill-Llama-8B / LiveCodeBench v5 / question 9
python3 make_output_simple.py \
        --input_file "eval/data/livecodebench_v5.jsonl" \
        --question_no 9 \
        --n_samples 1 \
        --batch_size 1 \
        --model_path "${MODEL_DIR}/DeepSeek-R1-Distill-Llama-8B" \
        --max_new_tokens "${MAX_NEW_TOKENS}"

# DeepSeek-R1-Distill-Qwen-7B / AIME25 / question 0
python3 make_output_simple.py \
        --input_file "eval/data/aime25.jsonl" \
        --question_no 0 \
        --n_samples 1 \
        --batch_size 1 \
        --model_path "${MODEL_DIR}/DeepSeek-R1-Distill-Qwen-7B" \
        --max_new_tokens "${MAX_NEW_TOKENS}"
