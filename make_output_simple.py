
import json
import argparse
import os
import textwrap
from pathlib import Path
from typing import Optional, Tuple

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
from transformers.cache_utils import Cache, StaticCache
from transformers.modeling_flash_attention_utils import _flash_attention_forward
from transformers.models.llama import modeling_llama
from transformers.models.qwen2 import modeling_qwen2
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb
from transformers.models.qwen2.modeling_qwen2 import repeat_kv

import setup

"""
global_post_rope_query_chunks:
- [layer_no] -> list of (1, num_heads, q_len, head_dim) bf16 CPU chunks, one per forward call
- concatenated along dim=2 once at save time -> same tensor as make_output.py's version
"""
global_post_rope_query_chunks = []


def init_global_post_rope_query_chunks(num_layers):
    global global_post_rope_query_chunks
    global_post_rope_query_chunks = [[] for _ in range(num_layers)]


def save_global_post_rope_query_chunks(output_folder):
    global global_post_rope_query_chunks

    merged = [torch.cat(chunks, dim=2)
              for chunks in tqdm(global_post_rope_query_chunks, desc="merging post-rope q", unit="layer")]
    output_path = os.path.join(output_folder, setup.POST_ROPE_QUERY_FILENAME)
    torch.save(merged, output_path)

    global_post_rope_query_chunks = []


class TokenProgressStreamer:
    def __init__(self, max_new_tokens):
        self.pbar = tqdm(total=max_new_tokens, desc="generating", unit="tok", mininterval=1.0)
        self.prompt_consumed = False

    def put(self, value):
        if not self.prompt_consumed:
            self.prompt_consumed = True
            return
        self.pbar.update(1)

    def end(self):
        self.pbar.close()


def LlamaFlashAttention2_forward(
    self,
    hidden_states: torch.Tensor,
    attention_mask: Optional[torch.LongTensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_value: Optional[Cache] = None,
    output_attentions: bool = False,
    use_cache: bool = False,
    cache_position: Optional[torch.LongTensor] = None,
    position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    **kwargs,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
    # copy of transformers 4.46 LlamaFlashAttention2.forward + post-RoPE query capture
    if isinstance(past_key_value, StaticCache):
        raise ValueError(
            "`static` cache implementation is not compatible with `attn_implementation==flash_attention_2`"
        )

    output_attentions = False

    bsz, q_len, _ = hidden_states.size()

    query_states = self.q_proj(hidden_states)
    key_states = self.k_proj(hidden_states)
    value_states = self.v_proj(hidden_states)

    query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
    key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
    value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

    if position_embeddings is None:
        cos, sin = self.rotary_emb(value_states, position_ids)
    else:
        cos, sin = position_embeddings
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

    global global_post_rope_query_chunks
    global_post_rope_query_chunks[self.layer_idx].append(query_states.to("cpu"))

    if past_key_value is not None:
        cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
        key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)

    # flash attention requires [batch, seq, heads, head_dim] layout
    query_states = query_states.transpose(1, 2)
    key_states = key_states.transpose(1, 2)
    value_states = value_states.transpose(1, 2)

    dropout_rate = self.attention_dropout if self.training else 0.0

    input_dtype = query_states.dtype
    if input_dtype == torch.float32:
        if torch.is_autocast_enabled():
            target_dtype = torch.get_autocast_gpu_dtype()
        elif hasattr(self.config, "_pre_quantization_dtype"):
            target_dtype = self.config._pre_quantization_dtype
        else:
            target_dtype = self.q_proj.weight.dtype

        query_states = query_states.to(target_dtype)
        key_states = key_states.to(target_dtype)
        value_states = value_states.to(target_dtype)

    attn_output = _flash_attention_forward(
        query_states,
        key_states,
        value_states,
        attention_mask,
        q_len,
        position_ids=position_ids,
        dropout=dropout_rate,
        sliding_window=getattr(self, "sliding_window", None),
        use_top_left_mask=self._flash_attn_uses_top_left_mask,
        is_causal=self.is_causal,
    )

    attn_output = attn_output.reshape(bsz, q_len, -1).contiguous()
    attn_output = self.o_proj(attn_output)

    attn_weights = None

    return attn_output, attn_weights, past_key_value


def Qwen2FlashAttention2_forward(
    self,
    hidden_states: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_value: Optional[Cache] = None,
    output_attentions: bool = False,
    use_cache: bool = False,
    cache_position: Optional[torch.LongTensor] = None,
    position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    **kwargs,
):
    # copy of transformers 4.46 Qwen2FlashAttention2.forward + post-RoPE query capture
    bsz, q_len, _ = hidden_states.size()

    query_states = self.q_proj(hidden_states)
    key_states = self.k_proj(hidden_states)
    value_states = self.v_proj(hidden_states)

    query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
    key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
    value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

    if position_embeddings is None:
        cos, sin = self.rotary_emb(value_states, position_ids)
    else:
        cos, sin = position_embeddings
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

    global global_post_rope_query_chunks
    global_post_rope_query_chunks[self.layer_idx].append(query_states.to("cpu"))

    if past_key_value is not None:
        cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
        key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)

    key_states = repeat_kv(key_states, self.num_key_value_groups)
    value_states = repeat_kv(value_states, self.num_key_value_groups)
    dropout_rate = 0.0 if not self.training else self.attention_dropout

    input_dtype = query_states.dtype
    if input_dtype == torch.float32:
        if torch.is_autocast_enabled():
            target_dtype = torch.get_autocast_gpu_dtype()
        elif hasattr(self.config, "_pre_quantization_dtype"):
            target_dtype = self.config._pre_quantization_dtype
        else:
            target_dtype = self.q_proj.weight.dtype

        query_states = query_states.to(target_dtype)
        key_states = key_states.to(target_dtype)
        value_states = value_states.to(target_dtype)

    query_states = query_states.transpose(1, 2)
    key_states = key_states.transpose(1, 2)
    value_states = value_states.transpose(1, 2)

    if (
        self.config.use_sliding_window
        and getattr(self.config, "sliding_window", None) is not None
        and self.layer_idx >= self.config.max_window_layers
    ):
        sliding_window = self.config.sliding_window
    else:
        sliding_window = None

    attn_output = _flash_attention_forward(
        query_states,
        key_states,
        value_states,
        attention_mask,
        q_len,
        position_ids=position_ids,
        dropout=dropout_rate,
        sliding_window=sliding_window,
        is_causal=self.is_causal,
        use_top_left_mask=self._flash_attn_uses_top_left_mask,
    )

    attn_output = attn_output.reshape(bsz, q_len, self.hidden_size).contiguous()
    attn_output = self.o_proj(attn_output)

    attn_weights = None

    return attn_output, attn_weights, past_key_value


def replace_llama_flash():
    modeling_llama.LlamaFlashAttention2.forward = LlamaFlashAttention2_forward


def replace_qwen2_flash():
    modeling_qwen2.Qwen2FlashAttention2.forward = Qwen2FlashAttention2_forward


def apply_thinking_template(tokenizer, prompt):
    messages = [
        {"role": "user", "content": prompt}
    ]
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
    )
    return prompt


def batched_generate(
    model,
    tokenizer,
    output_file: str,
    prompt: str,
    n_sample: int = 1,
    max_new_tokens: int = 32768,
    temperature: float = 0.6,
    top_p: float = 0.95,
    top_k: int = 0,
    answer=None,
):
    template_prompts = apply_thinking_template(tokenizer, prompt)

    print("Input prompt: ", template_prompts)
    print("top_k: ", top_k)
    print("top_p: ", top_p)
    print("temperature: ", temperature)
    inputs = tokenizer(template_prompts, truncation=False, return_tensors="pt").to(model.device)

    input_length = inputs.input_ids.shape[-1]

    outs = model.generate(
        **inputs,
        num_return_sequences=n_sample,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        pad_token_id=tokenizer.eos_token_id,
        output_attentions=False,
        output_scores=False,
        return_dict_in_generate=True,
        streamer=TokenProgressStreamer(max_new_tokens),
    )

    print(">> Generation completed!")

    print("saving key & value cache ...")
    kv_filepath = os.path.join(output_file, setup.KVCACHE_FILENAME)
    torch.save(outs.past_key_values, kv_filepath)

    print("saving post-rope queries ...")
    save_global_post_rope_query_chunks(output_file)

    out_seq = outs.sequences
    for i in range(n_sample):
        output_text = tokenizer.decode(out_seq[i][input_length:])
        output_dict = {
            "sample_id": i,
            "inputs": inputs.input_ids[0].tolist(),
            "input_length": input_length,
            "input_text": textwrap.wrap(tokenizer.decode(inputs.input_ids[0]), width=80),
            "outputs": out_seq[i][input_length:].tolist(),
            "output_length": out_seq[i][input_length:].shape[-1],
            "output_text": textwrap.wrap(output_text, width=80),
            "answer": answer,
        }
        print("saving outputs ...")
        output_filepath = os.path.join(output_file, f"outseq_sample{i}.json")
        with open(output_filepath, "w") as f:
            json.dump(output_dict, f, indent=4)

    del outs
    del output_dict


def main():
    parser = argparse.ArgumentParser(description="Run inference and save only kvcache + post-rope queries")
    parser.add_argument("--input_file", type=str, required=True, help="data jsonl file path")
    parser.add_argument("--question_no", type=int, default=0, help="question number to process")
    parser.add_argument("--n_samples", type=int, default=1, help="Number of samples per prompt")
    parser.add_argument("--batch_size", type=int, default=1, help="(unused, kept for CLI compatibility)")
    parser.add_argument("--model_path", type=str, default='Qwen/QwQ-32B', help="Model name")
    parser.add_argument("--max_new_tokens", type=int, default=32768, help="max new tokens to generate")
    args = parser.parse_args()
    print(args)
    print("===========================================")

    output_path = Path(setup.BASE_PATH, "{}_{}".format(args.model_path.split('/')[-1], args.input_file.split('/')[-1].split('.')[0]))

    with open(args.input_file, 'r', encoding='utf-8') as f:
        data = [json.loads(l) for l in f]

    config = AutoConfig.from_pretrained(args.model_path)
    num_layers = config.num_hidden_layers

    init_global_post_rope_query_chunks(num_layers)

    if "llama" in args.model_path.lower():
        replace_llama_flash()
    elif "qwen" in args.model_path.lower():
        replace_qwen2_flash()
    else:
        raise ValueError(f"Unsupported model: {args.model_path}")

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        low_cpu_mem_usage=True,
        attn_implementation='flash_attention_2'
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)

    if tokenizer.pad_token is None:
        print("tokenizer.pad_token is None. Set it to eos_token.")
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    for i, item in enumerate(tqdm(data)):
        if i != args.question_no:
            continue

        new_path = os.path.join(output_path, 'question' + str(i))
        os.makedirs(new_path, exist_ok=True)

        batched_generate(
            model=model,
            tokenizer=tokenizer,
            output_file=new_path,
            prompt=item['prompt'],
            n_sample=args.n_samples,
            max_new_tokens=args.max_new_tokens,
            temperature=0.6,
            top_p=0.95,
            top_k=0,
            answer=item['answer'] if 'answer' in item else None,
        )

        print("Saved outputs to {}".format(new_path))


if __name__ == "__main__":
    main()
