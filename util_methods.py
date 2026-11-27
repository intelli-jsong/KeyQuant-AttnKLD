
import torch
import matplotlib.pyplot as plt
import numpy as np
import sys

import yaml
from pathlib import Path

current_file_path = Path(__file__).resolve()
project_root = current_file_path.parent.parent

if str(project_root) not in sys.path:
    sys.path.append(str(project_root))

import math
from transformers import AutoTokenizer, AutoConfig, AutoModelForCausalLM
import torch.nn.functional as F

from setup import *
from quant_methods import *

try:
    from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding, repeat_kv, apply_rotary_pos_emb as apply_rope_llama
    from transformers.models.qwen2.modeling_qwen2 import Qwen2RotaryEmbedding, apply_rotary_pos_emb as apply_rope_qwen
except ImportError:
    print("Error: transformers library version is too old. Please upgrade to >= 4.43.0")

print_detail = False
torch.set_printoptions(linewidth=230, sci_mode=False, edgeitems=5)


def get_post_rope_q(reasoning_model_path, dataset_path, question_no, do_trim=True):
    reasoning_json_data = get_json_data(reasoning_model_path, dataset_path, question_no)

    # query_states = get_post_rope_query_states(reasoning_model_path, dataset_path, question_no)
    query_states = make_tensorlist_to_float32(get_post_rope_query_states(reasoning_model_path, dataset_path, question_no)) # list of (bsz=1, num_query_heads, seq_len, head_dim)
    prefill_len = len(reasoning_json_data["inputs"])

    if do_trim :
        # trim data by quant_group = 128
        if query_states[0].shape[2] % 128 != 0:
            for layer in range(len(query_states)):
                query_states[layer] = query_states[layer][:, :, :-(query_states[layer].shape[2] % 128)]

    print("query_states shape ->" ,len(query_states), "layers x ", query_states[0].shape, "dtype -> ", query_states[0].dtype)
    
    return query_states, prefill_len

def get_post_rope_k(reasoning_model_path, dataset_path, question_no, do_trim=True):
    reasoning_json_data = get_json_data(reasoning_model_path, dataset_path, question_no)

    kv_cache = get_kvcache(reasoning_model_path, dataset_path, question_no)
    key_states = get_post_rope_keys(kv_cache, reasoning_model_path) # list of (bsz=1, num_key_value_heads, seq_len, head_dim)

    prefill_len = len(reasoning_json_data["inputs"])

    if do_trim :
        # trim data by quant_group = 128
        if key_states[0].shape[2] % 128 != 0:
            for layer in range(len(key_states)):
                key_states[layer] = key_states[layer][:, :, :-(key_states[layer].shape[2] % 128)]

    print("key_states shape ->" ,len(key_states), "layers x ", key_states[0].shape, "dtype -> ", key_states[0].dtype)
    
    return key_states, prefill_len


def create_causal_mask(token_num, device, dtype=torch.float32):
    mask = torch.tril(torch.ones(token_num, token_num, device=device))
    causal_mask = torch.zeros(token_num, token_num, device=device, dtype=dtype)
    causal_mask = causal_mask.masked_fill(mask == 0, float('-inf'))
    causal_mask = causal_mask[None, None, :, :]
    
    return causal_mask

"""
Args:
    post_rope_query: post-rope query for single layer
        (bsz=1, head_num, token_num, head_dim)
    post_rope_key: post-rope key for single layer
        (bsz=1, head_num, token_num, head_dim)

return:
    attn_weights: attention weights for single layer
        (bsz=1, head_num, token_num, token_num)
"""
def calc_single_layer_attn(post_rope_query, post_rope_key, causal_mask):
    head_dim = post_rope_query.shape[-1]
    kv_group = post_rope_query.shape[1] // post_rope_key.shape[1]

    post_rope_key = repeat_kv(post_rope_key, kv_group) # (1, query_head_num, token_num, head_dim)

    attn_weights = torch.matmul(post_rope_query, post_rope_key.transpose(2, 3)) / math.sqrt(head_dim)
    attn_weights = attn_weights + causal_mask  # apply causal mask
    attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32)
        
    return attn_weights


"""
Compute the quantization error for post-rope keys
Args:
    gt_post_rope_key: single layer ground truth post-rope key
        (bsz=1, head_num, token_num, head_dim)
    approx_post_rope_key: single layer approximate post-rope key
        (bsz=1, head_num, token_num, head_dim)

return:
    quant_error: avg. quantization error per head
        (head_num)
"""
def calc_key_quant_error(gt_post_rope_key, approx_post_rope_key):
    diff = gt_post_rope_key - approx_post_rope_key
    squared_diff = diff ** 2
    mse_error = squared_diff.mean(dim=(0, 2, 3))
    return mse_error

"""
Compute the KL divergence between ground truth attention and approximate attention
Args:
    gt_attn: single layer ground truth attention
        (bsz=1, head_num, token_num, token_num)
    approx_attn: single layer approximate attention 
        (bsz=1, head_num, token_num, token_num)

return: 
    kl_delta: kl divergence per head and per token
        (head_num, token_num)
"""
def calc_attn_kl(gt_attn: torch.Tensor, approx_attn: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    bsz, head_num, token_num, _ = gt_attn.shape
    device = gt_attn.device

    causal_mask = torch.tril(torch.ones(token_num, token_num, device=device))
    causal_mask = causal_mask.view(1, 1, token_num, token_num)

    log_gt = torch.log(gt_attn + eps)
    log_approx = torch.log(approx_attn + eps)

    kl_elementwise = gt_attn * (log_gt - log_approx)
    kl_masked = kl_elementwise * causal_mask
    kl_sum = kl_masked.sum(dim=-1)
    
    kl_delta = kl_sum.squeeze(0)

    return kl_delta


def eval(post_rope_query_states, post_rope_key_states, prefill_len, quant_args, eval_method):
    
    # get approx post-rope keys
    if "kivi" in quant_args['method']:
        approx_key_states = kivi_pseudo_quantize(post_rope_key_states, quant_args)

    elif "polarquant" in quant_args['method']:
        approx_key_states = polarquant_pseudo_quantize(post_rope_key_states, quant_args)
    
    elif "k_range_mixq" in quant_args['method']:
        approx_key_states = k_range_mixq_pseudo_quantize(post_rope_key_states, quant_args)
    
    elif "k_magnitude_mixq" in quant_args['method']:
        approx_key_states = k_magnitude_mixq_pseudo_quantize(post_rope_key_states, quant_args) 
    
    elif "k_pairnorm_mixq" in quant_args['method']:
        approx_key_states = k_pairnorm_mixq_pseudo_quantize(post_rope_key_states, quant_args)

    elif "qk_pn_diag_joint" in quant_args['method']:
        approx_key_states = qk_pn_diag_joint_pseudo_quantize(post_rope_query_states, post_rope_key_states, quant_args)

    elif "qk_pn_separable" in quant_args['method']:
        approx_key_states = qk_pn_separable_pseudo_quantize(post_rope_query_states, post_rope_key_states, quant_args)

    elif "qk_pn_prefill_separable" in quant_args['method']:
        approx_key_states = qk_pn_prefill_separable_pseudo_quantize(post_rope_query_states, post_rope_key_states, prefill_len, quant_args)

    elif "qk_pn_joint" in quant_args['method']:
        approx_key_states = qk_pn_joint_pseudo_quantize(post_rope_query_states, post_rope_key_states, quant_args)

    elif "qk_pn_prefill_joint" in quant_args['method']:
        approx_key_states = qk_pn_prefill_joint_pseudo_quantize(post_rope_query_states, post_rope_key_states, prefill_len, quant_args)

    elif "qk_pn_cosine" in quant_args['method']:
        approx_key_states = qk_pn_cosine_pseudo_quantize(post_rope_query_states, post_rope_key_states, quant_args)

    elif "qk_pn_prefill_cosine" in quant_args['method']:
        approx_key_states = qk_pn_prefill_cosine_pseudo_quantize(post_rope_query_states, post_rope_key_states, prefill_len, quant_args)

    elif "qk_pn_diag_cosine" in quant_args['method']:
        approx_key_states = qk_pn_diag_cosine_pseudo_quantize(post_rope_query_states, post_rope_key_states, quant_args)

    elif "qk_pn_prefill_diag_cosine" in quant_args['method']:
        approx_key_states = qk_pn_prefill_diag_cosine_pseudo_quantize(post_rope_query_states, post_rope_key_states, prefill_len, quant_args)

    elif "k_range_prefill" in quant_args['method']:
        approx_key_states = k_range_mixq_prefill_pseudo_quantize(post_rope_key_states, prefill_len, quant_args)
    
    elif "k_magnitude_prefill" in quant_args['method']:
        approx_key_states = k_magnitude_mixq_prefill_pseudo_quantize(post_rope_key_states, prefill_len, quant_args)
    
    elif "k_pairnorm_prefill" in quant_args['method']:
        approx_key_states = k_pairnorm_mixq_prefill_pseudo_quantize(post_rope_key_states, prefill_len, quant_args)
    
    elif "qk_pn_prefill_diag_joint" in quant_args['method']:
        approx_key_states = qk_pn_prefill_diag_joint_pseudo_quantize(post_rope_query_states, post_rope_key_states, prefill_len, quant_args)
    
    elif "qk_norm_prefill_v2" in quant_args['method']:
        approx_key_states = qk_pairnorm_avg_mixq_prefill_v2_pseudo_quantize(post_rope_query_states, post_rope_key_states, prefill_len, quant_args)

    else:
        raise ValueError("Unsupported quant_method: {}".format(quant_args['method']))
    
    if eval_method == "attn_kl":
        # make causal mask   
        causal_mask = create_causal_mask(post_rope_query_states[0].shape[-2], post_rope_query_states[0].device, dtype=torch.float32)
        
        kl_delta_list = []
        # calculate attn KL divergence per layer
        for layer_idx in range(len(post_rope_query_states)):

            gt_attn = calc_single_layer_attn(post_rope_query_states[layer_idx], post_rope_key_states[layer_idx], causal_mask)
            approx_attn = calc_single_layer_attn(post_rope_query_states[layer_idx], approx_key_states[layer_idx], causal_mask)

            kl_delta = calc_attn_kl(gt_attn, approx_attn)
            kl_delta_head = kl_delta.mean(dim=-1)  # (head_num, token_num) -> (head_num)
            kl_delta_layer = kl_delta_head.mean()  # (head_num) -> scalar
            
            if print_detail:
                print("Layer {} avg. KL div. per head (Layer avg. {:.3f})".format(layer_idx, kl_delta_layer.item()))
                for head_idx in range(kl_delta_head.shape[0]):
                    print("  H{}: {:.4f}".format(head_idx, kl_delta_head[head_idx].item()))
                    
            kl_delta_list.append(kl_delta_layer.item())

        # print("===========================================")
        # print("Overall avg. KL div.: {:.3f}".format(np.mean(kl_delta_list)))
        return np.mean(kl_delta_list)

    elif eval_method == "key_quant_error":
        quant_error_list = []

        # calculate key quantization error per layer
        for layer_idx in range(len(post_rope_key_states)):
            quant_error = calc_key_quant_error(post_rope_key_states[layer_idx], approx_key_states[layer_idx])
            quant_error_head = quant_error  # (head_num)
            quant_error_layer = quant_error_head.mean()  # scalar

            if print_detail:
                print("Layer {} avg. Key Quant. Error per head (Layer avg. {:.3f})".format(layer_idx, quant_error_layer.item()))
                for head_idx in range(quant_error_head.shape[0]):
                    print("  H{}: {:.4f}".format(head_idx, quant_error_head[head_idx].item()))
                    
            quant_error_list.append(quant_error_layer.item())
        
        # print("===========================================")
        # print("Overall avg. Key Quant. Error: {:.4f}".format(np.mean(quant_error_list)))
        return np.mean(quant_error_list)

    else:
        raise ValueError("Unsupported eval_method: {}".format(eval_method))