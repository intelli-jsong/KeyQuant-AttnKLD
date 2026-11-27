# KeyQuant-AttnKLD

For each key-cache quantization method, measures (1) the error of the quantized post-RoPE keys and (2) how much the quantization changes the attention distribution.

This code was used to produce **Table 9** and **Figure 2** of the PN-Mix paper ([PDF](https://aclanthology.org/2026.emnlp-main.1265.pdf)).

For every method, `main.py` reports two numbers:

- **∆_K**: the mean squared error between the original and the quantized-then-dequantized post-RoPE keys, averaged over heads and layers.
- **D_KL**: the KL divergence between the attention computed with the original keys and the attention computed with the quantized keys. It is computed per query token, then averaged over tokens, heads and layers.

Methods evaluated (`get_quant_args_list()` in `main.py`, quantization group size 128):

| Group | Methods |
|---|---|
| Baselines | KIVI 3-bit / 2-bit, PolarQuant 3-bit / 2-bit |
| Mixed precision, Oracle | channel selection from the whole sequence: `k_range`, `k_magnitude`, `k_pairnorm`, `qk_pn_*` variants |
| Mixed precision, Prefill | the same selection rules using only the prefill tokens |

The mixed-precision methods keep 50% of the RoPE channel pairs at 3 bits and the rest at 1 bit. Each one is reported as `spec (non-spec)`, which differ only in how the 1-bit low-precision channels are quantized:

- **spec**: the 1-bit quantizer of SpeCache ([arXiv:2503.16163](https://arxiv.org/abs/2503.16163)), with zero point `(3·min + max) / 4` and scale `(max − min) / 2` per quantization group. Each value is reconstructed at 1/4 or 3/4 of the group's [min, max] range (`do_specache_ver=True` in `quant_utils.py`).
- **non-spec**: plain min-max quantization, with zero point `min` and scale `(max − min) / (2^b − 1)`. At 1 bit, each value is reconstructed at the group's min or max.

The 3-bit high-precision channels and the KIVI / PolarQuant baselines always use min-max quantization.

## Pipeline

The activations are not included in this repository (several GB). Generate them first, then run the evaluation.

1. `make_activations.sh` runs `make_output_simple.py` twice. Each run generates one answer with the model and saves the post-RoPE queries, the KV cache and the token sequence to `activations/{model}_{dataset}/question{N}/`.
2. `main.py` loads one of those folders, trims the sequence to a multiple of 128 tokens, applies every quantization method to the keys and prints ∆_K and D_KL.

| Setting | Model | Dataset | Question |
|---|---|---|---|
| default | `deepseek-ai/DeepSeek-R1-Distill-Llama-8B` | `eval/data/livecodebench_v5.jsonl` | 9 |
| second | `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B` | `eval/data/aime25.jsonl` | 0 |

## Files

| File | Role |
|---|---|
| `make_activations.sh` | Step 1: generates the two samples |
| `make_output_simple.py` | Generation + capture of post-RoPE queries and the KV cache (patches the FlashAttention-2 forward of Llama / Qwen2) |
| `main.py` | Step 2: evaluation (entry point) |
| `util_methods.py` | Activation loading, attention / KL / key-error computation |
| `quant_methods.py` | Pseudo-quantization for each method |
| `mem_cost_calc.py` | Average bits per key element for each configuration |
| `quant_utils.py` | Per-channel / per-token quantize and dequantize kernels |
| `setup.py` | Paths and loaders for the saved activations (a helper module, not a packaging script) |
| `eval/data/*.jsonl` | Prompts (AIME24, AIME25, LiveCodeBench v5) |

## Requirements

- An NVIDIA GPU supported by FlashAttention-2: Ampere or newer (e.g. A100, A6000, RTX 3090/4090, H100). V100 and T4 are not supported.
  - Generation: about 16GB for the model weights (bf16) plus the KV cache.
  - Evaluation: about 22GB measured for a 4.6K-token sequence. Memory grows with the square of the length, so the longest sequence allowed by the default `MAX_NEW_TOKENS=6000` (about 6.4K tokens) needs roughly 40GB. A 48GB RTX A6000 was used.
- An NVIDIA driver that supports CUDA 12 (the pinned `torch==2.4.1` wheel is built for CUDA 12.1).
- Python 3.10 or 3.11 (tested with 3.11).
- About 35GB of disk space: about 31GB for the two models in the Hugging Face cache, plus a few GB of activations.

All versions are pinned in `requirements.txt`. Keep `transformers` at 4.46.x: `make_output_simple.py` patches `LlamaFlashAttention2` / `Qwen2FlashAttention2`, which were removed in transformers 4.48. Install `flash-attn` after the other packages, because its installer needs torch:

```bash
pip install -r requirements.txt
pip install flash-attn==2.7.4.post1 --no-build-isolation
```

## Usage

```bash
# 1) generate activations (downloads both models from the Hugging Face Hub)
bash make_activations.sh

#    or use local weights; the folder names must stay DeepSeek-R1-Distill-Llama-8B / -Qwen-7B
MODEL_DIR=/path/to/models/deepseek-ai bash make_activations.sh

# 2) evaluate
python main.py    # DeepSeek-R1-Distill-Llama-8B / LiveCodeBench v5 / question 9
python main.py --model_path deepseek-ai/DeepSeek-R1-Distill-Qwen-7B \
               --dataset_path eval/data/aime25.jsonl --question_no 0
```

Pass the same `--model_path` to `main.py` as in step 1. The data folder is found by the last path component of the model path, and the model's `config.json` is read from it.

## Notes

- **Results vary between runs.** Generation samples with temperature 0.6 and top-p 0.95 without a fixed seed. A regenerated reasoning trace differs from the one used in the paper, so the numbers will differ slightly from the reported ones.
- **Memory.** For each layer, `main.py` builds the full attention map (`num_heads × L × L`, fp32) on the GPU, where L is the prompt length plus the generated length. Memory therefore grows roughly with L². To keep L manageable on a 48GB GPU, `make_activations.sh` limits generation to `MAX_NEW_TOKENS=6000` tokens. This cap is a setting of this repository for memory reasons, not a setting from the paper. Raise it only if your GPU has more memory.
