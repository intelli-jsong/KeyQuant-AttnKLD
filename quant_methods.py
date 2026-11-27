import sys
from pathlib import Path

current_file_path = Path(__file__).resolve()
project_root = current_file_path.parent.parent

if str(project_root) not in sys.path:
    sys.path.append(str(project_root))

from quant_utils import *
from mem_cost_calc import calc_kivi_k_avg_bit, calc_polarquant_k_avg_bit, calc_mixq_k_avg_bit
from tqdm import tqdm

print_details = False

def kivi_pseudo_quantize(post_rope_key_states, quant_args):

    kivi_quant_bit = quant_args['kivi_quant_bit']
    quant_group_size = quant_args['quant_group_size']
    do_specache_quant = quant_args['do_specache_quant']

    head_dim = post_rope_key_states[0].shape[-1]
    
    if print_details:
        print("====== KIVI Configuration ======")
        print("kivi_quant_bit        : ", kivi_quant_bit)
        print("quant_group_size      : ", quant_group_size)
        print("do_specache_quant     : ", do_specache_quant)
        print(">> K Avg. Bit         : {:.2f}".format(calc_kivi_k_avg_bit(kivi_quant_bit, head_dim, quant_group_size)))
        print("=================================")

    kivi_dequant_keys = []

    for layer_idx, layer_post_rope_key_states in enumerate(post_rope_key_states):
        q, s, z = quantize_and_pack_cache(layer_post_rope_key_states,
                                        "channel",
                                        quant_group_size,
                                        kivi_quant_bit,
                                        simulate=True,
                                        padding=False,
                                        do_specache_ver=do_specache_quant)
        
        layer_dequantized = dequantize_and_unpack_cache(q, 
                                                        s, 
                                                        z, 
                                                        "channel", 
                                                        bsz=post_rope_key_states[layer_idx].shape[0],
                                                        num_head=post_rope_key_states[layer_idx].shape[1], 
                                                        head_dim=post_rope_key_states[layer_idx].shape[-1], 
                                                        simulate=True)
        kivi_dequant_keys.append(layer_dequantized)
    
    return kivi_dequant_keys

def polarquant_pseudo_quantize(key_states, quant_args):
    rho_bit = quant_args['rho_bit']
    rho_do_specache = quant_args['rho_do_specache']
    phi_bit = quant_args['phi_bit']
    phi_do_specache = quant_args['phi_do_specache']
    quant_group_size = quant_args['quant_group_size']

    bsz, num_heads, seq_len, head_dim = key_states[0].shape


    if print_details:
        print("====== PolarQuant Configuration ======")
        print("rho_bit               : ", rho_bit)
        print("rho_do_specache       : ", rho_do_specache)
        print("phi_bit               : ", phi_bit)
        print("phi_do_specache       : ", phi_do_specache)   
        print("quant_group_size      : ", quant_group_size)
        print(">> K Avg. Bit         : {:.2f}".format(calc_polarquant_k_avg_bit(rho_bit, phi_bit, head_dim, quant_group_size)))
        print("=================================")

    polarquant_dequant_keys = []

    for layer_idx, layer_key_states in enumerate(key_states):
        B, N, L, D = layer_key_states.shape
        half_D = D // 2
        
        # HuggingFace RoPE: (i, i+d/2) 쌍
        layer_key_x = layer_key_states[:, :, :, :half_D]
        layer_key_y = layer_key_states[:, :, :, half_D:]
        
        layer_key_rho = torch.sqrt(layer_key_x**2 + layer_key_y**2)
        layer_key_phi = torch.atan2(layer_key_y, layer_key_x)
        layer_key_phi = torch.where(layer_key_phi < 0, layer_key_phi + 2 * torch.math.pi, layer_key_phi)

        # 2. Quantization and Dequantization
        rho_q, rho_s, rho_z = quantize_and_pack_cache(layer_key_rho,
                                                        "channel",
                                                        quant_group_size,
                                                        rho_bit,
                                                        simulate=True,
                                                        padding=False,
                                                        do_specache_ver=rho_do_specache)
        
        layer_rho_dequantized = dequantize_and_unpack_cache(rho_q, 
                                                            rho_s, 
                                                            rho_z, 
                                                            "channel", 
                                                            bsz=bsz,
                                                            num_head=num_heads, 
                                                            head_dim=head_dim//2, 
                                                            simulate=True)
        
        phi_q, phi_s, phi_z = quantize_and_pack_cache(layer_key_phi,
                                                        "channel",
                                                        quant_group_size,
                                                        phi_bit,
                                                        simulate=True,
                                                        padding=False,
                                                        do_specache_ver=phi_do_specache)
        
        layer_phi_dequantized = dequantize_and_unpack_cache(phi_q, 
                                                            phi_s, 
                                                            phi_z, 
                                                            "channel", 
                                                            bsz=bsz,
                                                            num_head=num_heads, 
                                                            head_dim=head_dim//2, 
                                                            simulate=True)

        # layer_phi_dequantized = layer_key_phi
        # layer_rho_dequantized = layer_key_rho

        cos_phi = torch.cos(layer_phi_dequantized)
        sin_phi = torch.sin(layer_phi_dequantized)
        layer_key_x = layer_rho_dequantized * cos_phi
        layer_key_y = layer_rho_dequantized * sin_phi
    
        layer_key_dequantized = torch.cat([layer_key_x, layer_key_y], dim=-1)

        # # calculate mse
        # mse = torch.mean((layer_key_dequantized - layer_key_states)**2)
        # print(mse)

        polarquant_dequant_keys.append(layer_key_dequantized)
    
    return polarquant_dequant_keys

def k_range_mixq_pseudo_quantize(key_states, quant_args):
    hp_bit = quant_args['hp_bit']
    hp_ratio = quant_args['hp_ratio']
    lp_bit = quant_args['lp_bit']
    lp_specache_quant = quant_args['lp_specache_quant']
    quant_group_size = quant_args['quant_group_size']

    head_dim = key_states[0].shape[-1]
    head_dim_pair = head_dim // 2
    
    hp_chnl_num = int(head_dim_pair * hp_ratio) * 2 # total number of high-precision channels in single head
    lp_chnl_num = head_dim - hp_chnl_num            # total number of low-precision channels in single head

    if print_details:
        print("====== K-Range MixQ Configuration ======")
        print("hp_bit                : ", hp_bit)
        print("hp_ratio              : ", hp_ratio)
        print("lp_bit                : ", lp_bit)
        print("> hp_chnl_num       : {}/{}".format(hp_chnl_num, head_dim))
        print("> lp_chnl_num       : {}/{}".format(lp_chnl_num, head_dim))
        print("lp_specache_quant     : ", lp_specache_quant)   
        print("quant_group_size      : ", quant_group_size)
        print(">> K Avg. Bit         : {:.2f}".format(calc_mixq_k_avg_bit(hp_bit, lp_bit, hp_ratio, head_dim, quant_group_size)))
        print("=========================================")
    
    hp_chnl_idx_list = [] 
    for i, layer_key_states in enumerate(key_states):
        layer_chnl_max_x = layer_key_states.max(dim=-2).values # (bsz=1, num_key_value_heads, head_dim)
        layer_chnl_min_x = layer_key_states.min(dim=-2).values # (bsz=1, num_key_value_heads, head_dim)
        layer_chnl_range = layer_chnl_max_x - layer_chnl_min_x # (bsz=1, num_key_value_heads, head_dim)
        layer_hp_chnl_idx = torch.topk(layer_chnl_range, k=hp_chnl_num, dim=-1).indices # (bsz=1, num_key_value_heads, hp_chnl_num)
        hp_chnl_idx_list.append(layer_hp_chnl_idx)
    

    nmix_dequant_keys = []
    for layer_idx , layer_key_states in enumerate(key_states):
        layer_dequantized = per_channel_mixed_precision_quant(hp_bit,
                                                              lp_bit,
                                                              hp_chnl_idx_list[layer_idx],
                                                              quant_group_size,
                                                              lp_specache_quant,
                                                              layer_key_states)

        nmix_dequant_keys.append(layer_dequantized)
    
    return nmix_dequant_keys

def k_magnitude_mixq_pseudo_quantize(key_states, quant_args):
    hp_bit = quant_args['hp_bit']
    hp_ratio = quant_args['hp_ratio']
    lp_bit = quant_args['lp_bit']
    lp_specache_quant = quant_args['lp_specache_quant']
    quant_group_size = quant_args['quant_group_size']

    head_dim = key_states[0].shape[-1]
    head_dim_pair = head_dim // 2
    
    hp_chnl_num = int(head_dim_pair * hp_ratio) * 2 # total number of high-precision channels in single head
    lp_chnl_num = head_dim - hp_chnl_num            # total number of low-precision channels in single head

    if print_details:
        print("====== K-Magnitude MixQ Configuration ======")
        print("hp_bit                : ", hp_bit)
        print("hp_ratio              : ", hp_ratio)
        print("lp_bit                : ", lp_bit)
        print("> hp_chnl_num       : {}/{}".format(hp_chnl_num, head_dim))
        print("> lp_chnl_num       : {}/{}".format(lp_chnl_num, head_dim))
        print("lp_specache_quant     : ", lp_specache_quant)   
        print("quant_group_size      : ", quant_group_size)
        print(">> K Avg. Bit         : {:.2f}".format(calc_mixq_k_avg_bit(hp_bit, lp_bit, hp_ratio, head_dim, quant_group_size)))
        print("=============================================")
    
    hp_chnl_idx_list = [] 
    for i, layer_key_states in enumerate(key_states):
        layer_chnl_avg_mag = layer_key_states.abs().mean(dim=-2) # (bsz=1, num_key_value_heads, head_dim)
        layer_hp_chnl_idx = torch.topk(layer_chnl_avg_mag, k=hp_chnl_num, dim=-1).indices # (bsz=1, num_key_value_heads, hp_chnl_num)
        hp_chnl_idx_list.append(layer_hp_chnl_idx)
    
    nmix_dequant_keys = []
    for layer_idx , layer_key_states in enumerate(key_states):
        layer_dequantized = per_channel_mixed_precision_quant(hp_bit,
                                                              lp_bit,
                                                              hp_chnl_idx_list[layer_idx],
                                                              quant_group_size,
                                                              lp_specache_quant,
                                                              layer_key_states)

        nmix_dequant_keys.append(layer_dequantized)
    
    return nmix_dequant_keys

def k_pairnorm_mixq_pseudo_quantize(key_states, quant_args):
    hp_bit = quant_args['hp_bit']
    hp_ratio = quant_args['hp_ratio']
    lp_bit = quant_args['lp_bit']
    lp_specache_quant = quant_args['lp_specache_quant']
    quant_group_size = quant_args['quant_group_size']

    head_dim = key_states[0].shape[-1]
    head_dim_pair = head_dim // 2
    
    hp_chnl_num = int(head_dim_pair * hp_ratio) * 2 # total number of high-precision channels in single head
    lp_chnl_num = head_dim - hp_chnl_num            # total number of low-precision channels in single head

    if print_details:
        print("====== K-PairNorm MixQ Configuration ======")
        print("hp_bit                : ", hp_bit)
        print("hp_ratio              : ", hp_ratio)
        print("lp_bit                : ", lp_bit)
        print("> hp_chnl_num       : {}/{}".format(hp_chnl_num, head_dim))
        print("> lp_chnl_num       : {}/{}".format(lp_chnl_num, head_dim))
        print("lp_specache_quant     : ", lp_specache_quant)   
        print("quant_group_size      : ", quant_group_size)
        print(">> K Avg. Bit         : {:.2f}".format(calc_mixq_k_avg_bit(hp_bit, lp_bit, hp_ratio, head_dim, quant_group_size)))
        print("============================================")
    
    hp_chnl_idx_list = [] 
    for i, layer_key_states in enumerate(key_states):
        layer_key_front = layer_key_states[:, :, :, :head_dim_pair]
        layer_key_back = layer_key_states[:, :, :, head_dim_pair:]
        layer_key_rho = torch.sqrt(layer_key_front**2 + layer_key_back**2).squeeze(0)  # (num_key_value_heads, token_num, head_dim//2)
        layer_key_rho_avg = layer_key_rho.mean(dim=-2) # (num_key_value_heads, head_dim//2)
        layer_hp_chnlpair_idx = torch.topk(layer_key_rho_avg, k=hp_chnl_num//2, dim=-1).indices # (num_key_value_heads, hp_chnl_num//2)

        # pair index k -> channel index (k, head_dim//2+k)
        start_indices = layer_hp_chnlpair_idx.unsqueeze(-1)
        offsets = torch.tensor([0, head_dim_pair], device=layer_hp_chnlpair_idx.device)
        expanded_indices = start_indices + offsets
        layer_hp_chnl_idx = expanded_indices.view(*expanded_indices.shape[:-2], -1)  # (num_key_value_heads, hp_chnl_num)
        layer_hp_chnl_idx = layer_hp_chnl_idx.unsqueeze(0) # (bsz=1, num_key_value_heads, hp_chnl_num)
        hp_chnl_idx_list.append(layer_hp_chnl_idx)
    
    nmix_dequant_keys = []
    for layer_idx , layer_key_states in enumerate(key_states):
        layer_dequantized = per_channel_mixed_precision_quant(hp_bit,
                                                              lp_bit,
                                                              hp_chnl_idx_list[layer_idx],
                                                              quant_group_size,
                                                              lp_specache_quant,
                                                              layer_key_states)

        nmix_dequant_keys.append(layer_dequantized)
    
    return nmix_dequant_keys

def k_range_mixq_prefill_pseudo_quantize(key_states, prefill_len, quant_args):
    hp_bit = quant_args['hp_bit']
    hp_ratio = quant_args['hp_ratio']
    lp_bit = quant_args['lp_bit']
    lp_specache_quant = quant_args['lp_specache_quant']
    quant_group_size = quant_args['quant_group_size']

    head_dim = key_states[0].shape[-1]
    head_dim_pair = head_dim // 2

    hp_chnl_num = int(head_dim_pair * hp_ratio) * 2 # total number of high-precision channels in single head
    lp_chnl_num = head_dim - hp_chnl_num            # total number of low-precision channels in single head

    if print_details:
        print("====== K-Range MixQ Prefill Configuration ======")
        print("hp_bit                : ", hp_bit)
        print("hp_ratio              : ", hp_ratio)
        print("lp_bit                : ", lp_bit)
        print("> hp_chnl_num       : {}/{}".format(hp_chnl_num, head_dim))
        print("> lp_chnl_num       : {}/{}".format(lp_chnl_num, head_dim))
        print("lp_specache_quant     : ", lp_specache_quant)
        print("quant_group_size      : ", quant_group_size)
        print(">> K Avg. Bit         : {:.2f}".format(calc_mixq_k_avg_bit(hp_bit, lp_bit, hp_ratio, head_dim, quant_group_size)))
        print("=================================================")

    hp_chnl_idx_list = []
    for i, layer_key_states in enumerate(key_states):
        layer_k_prefill = layer_key_states[:, :, :prefill_len, :]
        layer_chnl_max_x = layer_k_prefill.max(dim=-2).values # (bsz=1, num_key_value_heads, head_dim)
        layer_chnl_min_x = layer_k_prefill.min(dim=-2).values # (bsz=1, num_key_value_heads, head_dim)
        layer_chnl_range = layer_chnl_max_x - layer_chnl_min_x # (bsz=1, num_key_value_heads, head_dim)
        layer_hp_chnl_idx = torch.topk(layer_chnl_range, k=hp_chnl_num, dim=-1).indices # (bsz=1, num_key_value_heads, hp_chnl_num)
        hp_chnl_idx_list.append(layer_hp_chnl_idx)

    nmix_dequant_keys = []
    for layer_idx , layer_key_states in enumerate(key_states):
        layer_dequantized = per_channel_mixed_precision_quant(hp_bit,
                                                              lp_bit,
                                                              hp_chnl_idx_list[layer_idx],
                                                              quant_group_size,
                                                              lp_specache_quant,
                                                              layer_key_states)

        nmix_dequant_keys.append(layer_dequantized)

    return nmix_dequant_keys

def k_magnitude_mixq_prefill_pseudo_quantize(key_states, prefill_len, quant_args):
    hp_bit = quant_args['hp_bit']
    hp_ratio = quant_args['hp_ratio']
    lp_bit = quant_args['lp_bit']
    lp_specache_quant = quant_args['lp_specache_quant']
    quant_group_size = quant_args['quant_group_size']

    head_dim = key_states[0].shape[-1]
    head_dim_pair = head_dim // 2

    hp_chnl_num = int(head_dim_pair * hp_ratio) * 2 # total number of high-precision channels in single head
    lp_chnl_num = head_dim - hp_chnl_num            # total number of low-precision channels in single head

    if print_details:
        print("====== K-Magnitude MixQ Prefill Configuration ======")
        print("hp_bit                : ", hp_bit)
        print("hp_ratio              : ", hp_ratio)
        print("lp_bit                : ", lp_bit)
        print("> hp_chnl_num       : {}/{}".format(hp_chnl_num, head_dim))
        print("> lp_chnl_num       : {}/{}".format(lp_chnl_num, head_dim))
        print("lp_specache_quant     : ", lp_specache_quant)
        print("quant_group_size      : ", quant_group_size)
        print(">> K Avg. Bit         : {:.2f}".format(calc_mixq_k_avg_bit(hp_bit, lp_bit, hp_ratio, head_dim, quant_group_size)))
        print("====================================================")

    hp_chnl_idx_list = []
    for i, layer_key_states in enumerate(key_states):
        layer_k_prefill = layer_key_states[:, :, :prefill_len, :]
        layer_chnl_avg_mag = layer_k_prefill.abs().mean(dim=-2) # (bsz=1, num_key_value_heads, head_dim)
        layer_hp_chnl_idx = torch.topk(layer_chnl_avg_mag, k=hp_chnl_num, dim=-1).indices # (bsz=1, num_key_value_heads, hp_chnl_num)
        hp_chnl_idx_list.append(layer_hp_chnl_idx)

    nmix_dequant_keys = []
    for layer_idx , layer_key_states in enumerate(key_states):
        layer_dequantized = per_channel_mixed_precision_quant(hp_bit,
                                                              lp_bit,
                                                              hp_chnl_idx_list[layer_idx],
                                                              quant_group_size,
                                                              lp_specache_quant,
                                                              layer_key_states)

        nmix_dequant_keys.append(layer_dequantized)

    return nmix_dequant_keys

def k_pairnorm_mixq_prefill_pseudo_quantize(key_states, prefill_len, quant_args):
    hp_bit = quant_args['hp_bit']
    hp_ratio = quant_args['hp_ratio']
    lp_bit = quant_args['lp_bit']
    lp_specache_quant = quant_args['lp_specache_quant']
    quant_group_size = quant_args['quant_group_size']

    head_dim = key_states[0].shape[-1]
    head_dim_pair = head_dim // 2

    hp_chnl_num = int(head_dim_pair * hp_ratio) * 2 # total number of high-precision channels in single head
    lp_chnl_num = head_dim - hp_chnl_num            # total number of low-precision channels in single head

    if print_details:
        print("====== K-PairNorm MixQ Prefill Configuration ======")
        print("hp_bit                : ", hp_bit)
        print("hp_ratio              : ", hp_ratio)
        print("lp_bit                : ", lp_bit)
        print("> hp_chnl_num       : {}/{}".format(hp_chnl_num, head_dim))
        print("> lp_chnl_num       : {}/{}".format(lp_chnl_num, head_dim))
        print("lp_specache_quant     : ", lp_specache_quant)
        print("quant_group_size      : ", quant_group_size)
        print(">> K Avg. Bit         : {:.2f}".format(calc_mixq_k_avg_bit(hp_bit, lp_bit, hp_ratio, head_dim, quant_group_size)))
        print("===================================================")

    hp_chnl_idx_list = []
    for i, layer_key_states in enumerate(key_states):
        layer_k_prefill = layer_key_states[:, :, :prefill_len, :]
        layer_key_front = layer_k_prefill[:, :, :, :head_dim_pair]
        layer_key_back = layer_k_prefill[:, :, :, head_dim_pair:]
        layer_key_rho = torch.sqrt(layer_key_front**2 + layer_key_back**2).squeeze(0)  # (num_key_value_heads, prefill_len, head_dim//2)
        layer_key_rho_avg = layer_key_rho.mean(dim=-2) # (num_key_value_heads, head_dim//2)
        layer_hp_chnlpair_idx = torch.topk(layer_key_rho_avg, k=hp_chnl_num//2, dim=-1).indices # (num_key_value_heads, hp_chnl_num//2)

        # pair index k -> channel index (k, head_dim//2+k)
        start_indices = layer_hp_chnlpair_idx.unsqueeze(-1)
        offsets = torch.tensor([0, head_dim_pair], device=layer_hp_chnlpair_idx.device)
        expanded_indices = start_indices + offsets
        layer_hp_chnl_idx = expanded_indices.view(*expanded_indices.shape[:-2], -1)  # (num_key_value_heads, hp_chnl_num)
        layer_hp_chnl_idx = layer_hp_chnl_idx.unsqueeze(0) # (bsz=1, num_key_value_heads, hp_chnl_num)
        hp_chnl_idx_list.append(layer_hp_chnl_idx)

    nmix_dequant_keys = []
    for layer_idx , layer_key_states in enumerate(key_states):
        layer_dequantized = per_channel_mixed_precision_quant(hp_bit,
                                                              lp_bit,
                                                              hp_chnl_idx_list[layer_idx],
                                                              quant_group_size,
                                                              lp_specache_quant,
                                                              layer_key_states)

        nmix_dequant_keys.append(layer_dequantized)

    return nmix_dequant_keys

def qk_pn_diag_joint_pseudo_quantize(query_states, key_states, quant_args):
    hp_bit = quant_args['hp_bit']
    hp_ratio = quant_args['hp_ratio']
    lp_bit = quant_args['lp_bit']
    lp_specache_quant = quant_args['lp_specache_quant']
    quant_group_size = quant_args['quant_group_size']

    head_dim = key_states[0].shape[-1]
    head_dim_pair = head_dim // 2
    
    hp_chnl_num = int(head_dim_pair * hp_ratio) * 2 # total number of high-precision channels in single head
    lp_chnl_num = head_dim - hp_chnl_num            # total number of low-precision channels in single head

    num_key_value_groups = query_states[0].shape[1] // key_states[0].shape[1]

    if print_details:
        print("====== QK-PN Diag-Joint Configuration ======")
        print("hp_bit                : ", hp_bit)
        print("hp_ratio              : ", hp_ratio)
        print("lp_bit                : ", lp_bit)
        print("> hp_chnl_num       : {}/{}".format(hp_chnl_num, head_dim))
        print("> lp_chnl_num       : {}/{}".format(lp_chnl_num, head_dim))
        print("lp_specache_quant     : ", lp_specache_quant)   
        print("quant_group_size      : ", quant_group_size)
        print(">> K Avg. Bit         : {:.2f}".format(calc_mixq_k_avg_bit(hp_bit, lp_bit, hp_ratio, head_dim, quant_group_size)))
        print("============================================")
    
    hp_chnl_idx_list = [] 
    for i, layer_key_states in enumerate(key_states):
        layer_key_front = layer_key_states[:, :, :, :head_dim_pair]
        layer_key_back = layer_key_states[:, :, :, head_dim_pair:]
        layer_key_rho = torch.sqrt(layer_key_front**2 + layer_key_back**2).squeeze(0)  # (num_key_value_heads, token_num, head_dim//2)

        layer_query_front = query_states[i][:, :, :, :head_dim_pair]
        layer_query_back = query_states[i][:, :, :, head_dim_pair:]
        layer_query_rho = torch.sqrt(layer_query_front**2 + layer_query_back**2).squeeze(0)  # (num_query_heads, token_num, head_dim//2)

        layer_key_rho_expanded = layer_key_rho.repeat_interleave(num_key_value_groups, dim=0) # (num_query_heads, token_num, head_dim//2)

        qk_norm = layer_query_rho * layer_key_rho_expanded # (num_query_heads, token_num, head_dim//2)
        qk_norm = qk_norm.mean(dim=-2) # (num_query_heads, head_dim//2)

        norm_info = qk_norm.view(qk_norm.shape[0]//num_key_value_groups, num_key_value_groups, -1).mean(dim=1) # (num_key_value_heads, head_dim//2)

        layer_hp_chnlpair_idx = torch.topk(norm_info, k=hp_chnl_num//2, dim=-1).indices # (num_key_value_heads, hp_chnl_num//2)

        # pair index k -> channel index (k, head_dim//2+k)
        start_indices = layer_hp_chnlpair_idx.unsqueeze(-1)
        offsets = torch.tensor([0, head_dim_pair], device=layer_hp_chnlpair_idx.device)
        expanded_indices = start_indices + offsets
        layer_hp_chnl_idx = expanded_indices.view(*expanded_indices.shape[:-2], -1)  # (num_key_value_heads, hp_chnl_num)
        layer_hp_chnl_idx = layer_hp_chnl_idx.unsqueeze(0) # (bsz=1, num_key_value_heads, hp_chnl_num)
        hp_chnl_idx_list.append(layer_hp_chnl_idx)
    
    nmix_dequant_keys = []
    for layer_idx , layer_key_states in enumerate(key_states):
        layer_dequantized = per_channel_mixed_precision_quant(hp_bit,
                                                              lp_bit,
                                                              hp_chnl_idx_list[layer_idx],
                                                              quant_group_size,
                                                              lp_specache_quant,
                                                              layer_key_states)

        nmix_dequant_keys.append(layer_dequantized)
    
    return nmix_dequant_keys

def qk_pn_prefill_diag_joint_pseudo_quantize(query_states, key_states, prefill_len, quant_args):
    hp_bit = quant_args['hp_bit']
    hp_ratio = quant_args['hp_ratio']
    lp_bit = quant_args['lp_bit']
    lp_specache_quant = quant_args['lp_specache_quant']
    quant_group_size = quant_args['quant_group_size']

    head_dim = key_states[0].shape[-1]
    head_dim_pair = head_dim // 2
    
    hp_chnl_num = int(head_dim_pair * hp_ratio) * 2 # total number of high-precision channels in single head
    lp_chnl_num = head_dim - hp_chnl_num            # total number of low-precision channels in single head

    num_key_value_groups = query_states[0].shape[1] // key_states[0].shape[1]

    if print_details:
        print("====== QK-PN Prefill Diag-Joint Configuration ======")
        print("hp_bit                : ", hp_bit)
        print("hp_ratio              : ", hp_ratio)
        print("lp_bit                : ", lp_bit)
        print("> hp_chnl_num       : {}/{}".format(hp_chnl_num, head_dim))
        print("> lp_chnl_num       : {}/{}".format(lp_chnl_num, head_dim))
        print("lp_specache_quant     : ", lp_specache_quant)   
        print("quant_group_size      : ", quant_group_size)
        print(">> K Avg. Bit         : {:.2f}".format(calc_mixq_k_avg_bit(hp_bit, lp_bit, hp_ratio, head_dim, quant_group_size)))
        print("============================================")
    
    hp_chnl_idx_list = [] 
    for i, layer_key_states in enumerate(key_states):
        layer_k_prefill = layer_key_states[:, :, :prefill_len, :]
        layer_q_prefill = query_states[i][:, :, :prefill_len, :]

        layer_key_front = layer_k_prefill[:, :, :, :head_dim_pair]
        layer_key_back = layer_k_prefill[:, :, :, head_dim_pair:]
        layer_key_rho = torch.sqrt(layer_key_front**2 + layer_key_back**2).squeeze(0)  # (num_key_value_heads, prefill_len, head_dim//2)

        layer_query_front = layer_q_prefill[:, :, :, :head_dim_pair]
        layer_query_back = layer_q_prefill[:, :, :, head_dim_pair:]
        layer_query_rho = torch.sqrt(layer_query_front**2 + layer_query_back**2).squeeze(0)  # (num_query_heads, prefill_len, head_dim//2)
        layer_key_rho_expanded = layer_key_rho.repeat_interleave(num_key_value_groups, dim=0) # (num_query_heads, prefill_len, head_dim//2)

        qk_norm = layer_query_rho * layer_key_rho_expanded # (num_query_heads, prefill_len, head_dim//2)
        qk_norm = qk_norm.mean(dim=-2) # (num_query_heads, head_dim//2)

        norm_info = qk_norm.view(qk_norm.shape[0]//num_key_value_groups, num_key_value_groups, -1).mean(dim=1) # (num_key_value_heads, head_dim//2)

        layer_hp_chnlpair_idx = torch.topk(norm_info, k=hp_chnl_num//2, dim=-1).indices # (num_key_value_heads, hp_chnl_num//2)

        # pair index k -> channel index (k, head_dim//2+k)
        start_indices = layer_hp_chnlpair_idx.unsqueeze(-1)
        offsets = torch.tensor([0, head_dim_pair], device=layer_hp_chnlpair_idx.device)
        expanded_indices = start_indices + offsets
        layer_hp_chnl_idx = expanded_indices.view(*expanded_indices.shape[:-2], -1)  # (num_key_value_heads, hp_chnl_num)
        layer_hp_chnl_idx = layer_hp_chnl_idx.unsqueeze(0) # (bsz=1, num_key_value_heads, hp_chnl_num)
        hp_chnl_idx_list.append(layer_hp_chnl_idx)
    
    nmix_dequant_keys = []
    for layer_idx , layer_key_states in enumerate(key_states):
        layer_dequantized = per_channel_mixed_precision_quant(hp_bit,
                                                              lp_bit,
                                                              hp_chnl_idx_list[layer_idx],
                                                              quant_group_size,
                                                              lp_specache_quant,
                                                              layer_key_states)

        nmix_dequant_keys.append(layer_dequantized)
    
    return nmix_dequant_keys

def qk_pairnorm_avg_mixq_prefill_v2_pseudo_quantize(query_states, key_states, prefill_len, quant_args):
    hp_bit = quant_args['hp_bit']
    hp_ratio = quant_args['hp_ratio']
    lp_bit = quant_args['lp_bit']
    lp_specache_quant = quant_args['lp_specache_quant']
    quant_group_size = quant_args['quant_group_size']

    head_dim = key_states[0].shape[-1]
    head_dim_pair = head_dim // 2
    
    hp_chnl_num = int(head_dim_pair * hp_ratio) * 2 # total number of high-precision channels in single head
    lp_chnl_num = head_dim - hp_chnl_num            # total number of low-precision channels in single head

    num_key_value_groups = query_states[0].shape[1] // key_states[0].shape[1]

    if print_details:
        print("====== QK-PairNorm MixQ Prefill V2 Configuration ======")
        print("hp_bit                : ", hp_bit)
        print("hp_ratio              : ", hp_ratio)
        print("lp_bit                : ", lp_bit)
        print("> hp_chnl_num       : {}/{}".format(hp_chnl_num, head_dim))
        print("> lp_chnl_num       : {}/{}".format(lp_chnl_num, head_dim))
        print("lp_specache_quant     : ", lp_specache_quant)   
        print("quant_group_size      : ", quant_group_size)
        print(">> K Avg. Bit         : {:.2f}".format(calc_mixq_k_avg_bit(hp_bit, lp_bit, hp_ratio, head_dim, quant_group_size)))
        print("============================================")
    
    hp_chnl_idx_list = [] 
    for i, layer_key_states in enumerate(key_states):
        layer_k_prefill = layer_key_states[:, :, :prefill_len, :]
        layer_q_prefill = query_states[i][:, :, :prefill_len, :]

        layer_key_front = layer_k_prefill[:, :, :, :head_dim_pair]
        layer_key_back = layer_k_prefill[:, :, :, head_dim_pair:]
        layer_key_rho = torch.sqrt(layer_key_front**2 + layer_key_back**2).squeeze(0)  # (num_key_value_heads, prefill_len, head_dim//2)

        layer_query_front = layer_q_prefill[:, :, :, :head_dim_pair]
        layer_query_back = layer_q_prefill[:, :, :, head_dim_pair:]
        layer_query_rho = torch.sqrt(layer_query_front**2 + layer_query_back**2).squeeze(0)  # (num_query_heads, prefill_len, head_dim//2)
        layer_key_rho_expanded = layer_key_rho.repeat_interleave(num_key_value_groups, dim=0) # (num_query_heads, prefill_len, head_dim//2)

        layer_key_rho_max = layer_key_rho_expanded.repeat(1, prefill_len, 1) # (num_query_heads, prefill_len * prefill_len, head_dim//2)
        layer_query_rho_max = layer_query_rho.repeat_interleave(prefill_len, dim=1) # (num_query_heads, prefill_len * prefill_len, head_dim//2)

        qk_norm = layer_query_rho_max * layer_key_rho_max # (num_query_heads, prefill_len * prefill_len, head_dim//2)
        qk_norm = qk_norm.mean(dim=-2) # (num_query_heads, head_dim//2)

        norm_info = qk_norm.view(qk_norm.shape[0]//num_key_value_groups, num_key_value_groups, -1).mean(dim=1) # (num_key_value_heads, head_dim//2)

        layer_hp_chnlpair_idx = torch.topk(norm_info, k=hp_chnl_num//2, dim=-1).indices # (num_key_value_heads, hp_chnl_num//2)

        # pair index k -> channel index (k, head_dim//2+k)
        start_indices = layer_hp_chnlpair_idx.unsqueeze(-1)
        offsets = torch.tensor([0, head_dim_pair], device=layer_hp_chnlpair_idx.device)
        expanded_indices = start_indices + offsets
        layer_hp_chnl_idx = expanded_indices.view(*expanded_indices.shape[:-2], -1)  # (num_key_value_heads, hp_chnl_num)
        layer_hp_chnl_idx = layer_hp_chnl_idx.unsqueeze(0) # (bsz=1, num_key_value_heads, hp_chnl_num)
        hp_chnl_idx_list.append(layer_hp_chnl_idx)
    
    nmix_dequant_keys = []
    for layer_idx , layer_key_states in enumerate(key_states):
        layer_dequantized = per_channel_mixed_precision_quant(hp_bit,
                                                              lp_bit,
                                                              hp_chnl_idx_list[layer_idx],
                                                              quant_group_size,
                                                              lp_specache_quant,
                                                              layer_key_states)

        nmix_dequant_keys.append(layer_dequantized)
    
    return nmix_dequant_keys


"""
states : torch.Size([bsz=1, head_num, token_num, head_dim])
return : torch.Size([head_num, token_num, head_dim//2]) — RoPE pair (i, i+d/2) norm
"""
def pair_rho(states, head_dim_pair):
    front = states[:, :, :, :head_dim_pair]
    back = states[:, :, :, head_dim_pair:]
    return torch.sqrt(front**2 + back**2).squeeze(0)

"""
pair_scores : torch.Size([num_query_heads, head_dim//2]) — importance score per channel pair
return : torch.Size([bsz=1, num_key_value_heads, hp_chnl_num]) — high-precision channel indices
"""
def pair_scores_to_hp_chnl_idx(pair_scores, num_key_value_groups, hp_chnl_num, head_dim_pair):
    norm_info = pair_scores.view(pair_scores.shape[0]//num_key_value_groups, num_key_value_groups, -1).mean(dim=1) # (num_key_value_heads, head_dim//2)

    layer_hp_chnlpair_idx = torch.topk(norm_info, k=hp_chnl_num//2, dim=-1).indices # (num_key_value_heads, hp_chnl_num//2)

    # pair index k -> channel index (k, head_dim//2+k)
    start_indices = layer_hp_chnlpair_idx.unsqueeze(-1)
    offsets = torch.tensor([0, head_dim_pair], device=layer_hp_chnlpair_idx.device)
    expanded_indices = start_indices + offsets
    layer_hp_chnl_idx = expanded_indices.view(*expanded_indices.shape[:-2], -1)  # (num_key_value_heads, hp_chnl_num)
    layer_hp_chnl_idx = layer_hp_chnl_idx.unsqueeze(0) # (bsz=1, num_key_value_heads, hp_chnl_num)
    return layer_hp_chnl_idx

def qk_pn_separable_pseudo_quantize(query_states, key_states, quant_args):
    hp_bit = quant_args['hp_bit']
    hp_ratio = quant_args['hp_ratio']
    lp_bit = quant_args['lp_bit']
    lp_specache_quant = quant_args['lp_specache_quant']
    quant_group_size = quant_args['quant_group_size']

    head_dim = key_states[0].shape[-1]
    head_dim_pair = head_dim // 2

    hp_chnl_num = int(head_dim_pair * hp_ratio) * 2 # total number of high-precision channels in single head
    lp_chnl_num = head_dim - hp_chnl_num            # total number of low-precision channels in single head

    num_key_value_groups = query_states[0].shape[1] // key_states[0].shape[1]

    if print_details:
        print("====== QK-PN Separable Configuration ======")
        print("hp_bit                : ", hp_bit)
        print("hp_ratio              : ", hp_ratio)
        print("lp_bit                : ", lp_bit)
        print("> hp_chnl_num       : {}/{}".format(hp_chnl_num, head_dim))
        print("> lp_chnl_num       : {}/{}".format(lp_chnl_num, head_dim))
        print("lp_specache_quant     : ", lp_specache_quant)
        print("quant_group_size      : ", quant_group_size)
        print(">> K Avg. Bit         : {:.2f}".format(calc_mixq_k_avg_bit(hp_bit, lp_bit, hp_ratio, head_dim, quant_group_size)))
        print("============================================")

    hp_chnl_idx_list = []
    for i, layer_key_states in enumerate(key_states):
        layer_key_rho = pair_rho(layer_key_states, head_dim_pair)   # (num_key_value_heads, token_num, head_dim//2)
        layer_query_rho = pair_rho(query_states[i], head_dim_pair)  # (num_query_heads, token_num, head_dim//2)
        layer_key_rho_expanded = layer_key_rho.repeat_interleave(num_key_value_groups, dim=0) # (num_query_heads, token_num, head_dim//2)

        # separable: sigma_i = (1/T sum_t ||q_i^t||) * (1/T sum_s ||k_i^s||)
        qk_norm = layer_query_rho.mean(dim=-2) * layer_key_rho_expanded.mean(dim=-2) # (num_query_heads, head_dim//2)

        hp_chnl_idx_list.append(pair_scores_to_hp_chnl_idx(qk_norm, num_key_value_groups, hp_chnl_num, head_dim_pair))

    nmix_dequant_keys = []
    for layer_idx , layer_key_states in enumerate(key_states):
        layer_dequantized = per_channel_mixed_precision_quant(hp_bit,
                                                              lp_bit,
                                                              hp_chnl_idx_list[layer_idx],
                                                              quant_group_size,
                                                              lp_specache_quant,
                                                              layer_key_states)

        nmix_dequant_keys.append(layer_dequantized)

    return nmix_dequant_keys

def qk_pn_prefill_separable_pseudo_quantize(query_states, key_states, prefill_len, quant_args):
    hp_bit = quant_args['hp_bit']
    hp_ratio = quant_args['hp_ratio']
    lp_bit = quant_args['lp_bit']
    lp_specache_quant = quant_args['lp_specache_quant']
    quant_group_size = quant_args['quant_group_size']

    head_dim = key_states[0].shape[-1]
    head_dim_pair = head_dim // 2

    hp_chnl_num = int(head_dim_pair * hp_ratio) * 2 # total number of high-precision channels in single head
    lp_chnl_num = head_dim - hp_chnl_num            # total number of low-precision channels in single head

    num_key_value_groups = query_states[0].shape[1] // key_states[0].shape[1]

    if print_details:
        print("====== QK-PN Prefill Separable Configuration ======")
        print("hp_bit                : ", hp_bit)
        print("hp_ratio              : ", hp_ratio)
        print("lp_bit                : ", lp_bit)
        print("> hp_chnl_num       : {}/{}".format(hp_chnl_num, head_dim))
        print("> lp_chnl_num       : {}/{}".format(lp_chnl_num, head_dim))
        print("lp_specache_quant     : ", lp_specache_quant)
        print("quant_group_size      : ", quant_group_size)
        print(">> K Avg. Bit         : {:.2f}".format(calc_mixq_k_avg_bit(hp_bit, lp_bit, hp_ratio, head_dim, quant_group_size)))
        print("===================================================")

    hp_chnl_idx_list = []
    for i, layer_key_states in enumerate(key_states):
        layer_k_prefill = layer_key_states[:, :, :prefill_len, :]
        layer_q_prefill = query_states[i][:, :, :prefill_len, :]

        layer_key_rho = pair_rho(layer_k_prefill, head_dim_pair)   # (num_key_value_heads, prefill_len, head_dim//2)
        layer_query_rho = pair_rho(layer_q_prefill, head_dim_pair) # (num_query_heads, prefill_len, head_dim//2)
        layer_key_rho_expanded = layer_key_rho.repeat_interleave(num_key_value_groups, dim=0) # (num_query_heads, prefill_len, head_dim//2)

        # separable: sigma_i = (1/P sum_t ||q_i^t||) * (1/P sum_s ||k_i^s||)
        qk_norm = layer_query_rho.mean(dim=-2) * layer_key_rho_expanded.mean(dim=-2) # (num_query_heads, head_dim//2)

        hp_chnl_idx_list.append(pair_scores_to_hp_chnl_idx(qk_norm, num_key_value_groups, hp_chnl_num, head_dim_pair))

    nmix_dequant_keys = []
    for layer_idx , layer_key_states in enumerate(key_states):
        layer_dequantized = per_channel_mixed_precision_quant(hp_bit,
                                                              lp_bit,
                                                              hp_chnl_idx_list[layer_idx],
                                                              quant_group_size,
                                                              lp_specache_quant,
                                                              layer_key_states)

        nmix_dequant_keys.append(layer_dequantized)

    return nmix_dequant_keys

def qk_pn_joint_pseudo_quantize(query_states, key_states, quant_args):
    hp_bit = quant_args['hp_bit']
    hp_ratio = quant_args['hp_ratio']
    lp_bit = quant_args['lp_bit']
    lp_specache_quant = quant_args['lp_specache_quant']
    quant_group_size = quant_args['quant_group_size']

    head_dim = key_states[0].shape[-1]
    head_dim_pair = head_dim // 2

    hp_chnl_num = int(head_dim_pair * hp_ratio) * 2 # total number of high-precision channels in single head
    lp_chnl_num = head_dim - hp_chnl_num            # total number of low-precision channels in single head

    num_key_value_groups = query_states[0].shape[1] // key_states[0].shape[1]

    if print_details:
        print("====== QK-PN Joint Configuration ======")
        print("hp_bit                : ", hp_bit)
        print("hp_ratio              : ", hp_ratio)
        print("lp_bit                : ", lp_bit)
        print("> hp_chnl_num       : {}/{}".format(hp_chnl_num, head_dim))
        print("> lp_chnl_num       : {}/{}".format(lp_chnl_num, head_dim))
        print("lp_specache_quant     : ", lp_specache_quant)
        print("quant_group_size      : ", quant_group_size)
        print(">> K Avg. Bit         : {:.2f}".format(calc_mixq_k_avg_bit(hp_bit, lp_bit, hp_ratio, head_dim, quant_group_size)))
        print("========================================")

    hp_chnl_idx_list = []
    for i, layer_key_states in enumerate(key_states):
        layer_key_rho = pair_rho(layer_key_states, head_dim_pair)   # (num_key_value_heads, token_num, head_dim//2)
        layer_query_rho = pair_rho(query_states[i], head_dim_pair)  # (num_query_heads, token_num, head_dim//2)
        layer_key_rho_expanded = layer_key_rho.repeat_interleave(num_key_value_groups, dim=0) # (num_query_heads, token_num, head_dim//2)

        # causal joint: sigma_i = 2/(T(T+1)) * sum_{s<=t} ||q_i^t|| * ||k_i^s||
        #             = 2/(T(T+1)) * sum_t ||q_i^t|| * (prefix sum of ||k_i^s|| up to t)
        token_num = layer_key_rho_expanded.shape[-2]
        key_rho_prefix = torch.cumsum(layer_key_rho_expanded, dim=-2) # (num_query_heads, token_num, head_dim//2)
        qk_norm = (layer_query_rho * key_rho_prefix).sum(dim=-2) * (2.0 / (token_num * (token_num + 1))) # (num_query_heads, head_dim//2)

        hp_chnl_idx_list.append(pair_scores_to_hp_chnl_idx(qk_norm, num_key_value_groups, hp_chnl_num, head_dim_pair))

    nmix_dequant_keys = []
    for layer_idx , layer_key_states in enumerate(key_states):
        layer_dequantized = per_channel_mixed_precision_quant(hp_bit,
                                                              lp_bit,
                                                              hp_chnl_idx_list[layer_idx],
                                                              quant_group_size,
                                                              lp_specache_quant,
                                                              layer_key_states)

        nmix_dequant_keys.append(layer_dequantized)

    return nmix_dequant_keys

def qk_pn_prefill_joint_pseudo_quantize(query_states, key_states, prefill_len, quant_args):
    hp_bit = quant_args['hp_bit']
    hp_ratio = quant_args['hp_ratio']
    lp_bit = quant_args['lp_bit']
    lp_specache_quant = quant_args['lp_specache_quant']
    quant_group_size = quant_args['quant_group_size']

    head_dim = key_states[0].shape[-1]
    head_dim_pair = head_dim // 2

    hp_chnl_num = int(head_dim_pair * hp_ratio) * 2 # total number of high-precision channels in single head
    lp_chnl_num = head_dim - hp_chnl_num            # total number of low-precision channels in single head

    num_key_value_groups = query_states[0].shape[1] // key_states[0].shape[1]

    if print_details:
        print("====== QK-PN Prefill Joint Configuration ======")
        print("hp_bit                : ", hp_bit)
        print("hp_ratio              : ", hp_ratio)
        print("lp_bit                : ", lp_bit)
        print("> hp_chnl_num       : {}/{}".format(hp_chnl_num, head_dim))
        print("> lp_chnl_num       : {}/{}".format(lp_chnl_num, head_dim))
        print("lp_specache_quant     : ", lp_specache_quant)
        print("quant_group_size      : ", quant_group_size)
        print(">> K Avg. Bit         : {:.2f}".format(calc_mixq_k_avg_bit(hp_bit, lp_bit, hp_ratio, head_dim, quant_group_size)))
        print("===============================================")

    hp_chnl_idx_list = []
    for i, layer_key_states in enumerate(key_states):
        layer_k_prefill = layer_key_states[:, :, :prefill_len, :]
        layer_q_prefill = query_states[i][:, :, :prefill_len, :]

        layer_key_rho = pair_rho(layer_k_prefill, head_dim_pair)   # (num_key_value_heads, prefill_len, head_dim//2)
        layer_query_rho = pair_rho(layer_q_prefill, head_dim_pair) # (num_query_heads, prefill_len, head_dim//2)
        layer_key_rho_expanded = layer_key_rho.repeat_interleave(num_key_value_groups, dim=0) # (num_query_heads, prefill_len, head_dim//2)

        # causal joint on prefill: sigma_i = 2/(P(P+1)) * sum_{s<=t<=P} ||q_i^t|| * ||k_i^s||
        token_num = layer_key_rho_expanded.shape[-2]
        key_rho_prefix = torch.cumsum(layer_key_rho_expanded, dim=-2) # (num_query_heads, prefill_len, head_dim//2)
        qk_norm = (layer_query_rho * key_rho_prefix).sum(dim=-2) * (2.0 / (token_num * (token_num + 1))) # (num_query_heads, head_dim//2)

        hp_chnl_idx_list.append(pair_scores_to_hp_chnl_idx(qk_norm, num_key_value_groups, hp_chnl_num, head_dim_pair))

    nmix_dequant_keys = []
    for layer_idx , layer_key_states in enumerate(key_states):
        layer_dequantized = per_channel_mixed_precision_quant(hp_bit,
                                                              lp_bit,
                                                              hp_chnl_idx_list[layer_idx],
                                                              quant_group_size,
                                                              lp_specache_quant,
                                                              layer_key_states)

        nmix_dequant_keys.append(layer_dequantized)

    return nmix_dequant_keys


# cache for the O(L^2 d) cosine scores: eval() runs each method twice (attn_kl / key_quant_error)
# and spec/non-spec variants share identical scores, so without caching the same sweep runs 4x.
# entries keep references to the input lists and are validated by identity before reuse.
_qk_pn_cosine_score_cache = {}

"""
sigma_i = 2/(n(n+1)) * sum_{s<=t<=n} | <q_i^t, k_i^s> |   (2D RoPE-pair inner products)
return : list over layers of torch.Size([num_query_heads, head_dim//2])
"""
def _qk_pn_cosine_pair_scores(query_states, key_states, n_tok, num_key_value_groups, head_dim_pair):
    cached = _qk_pn_cosine_score_cache.get(n_tok)
    if cached is not None and cached[0] is query_states and cached[1] is key_states:
        return cached[2]

    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    norm_factor = 2.0 / (n_tok * (n_tok + 1))

    score_list = []
    for i in tqdm(range(len(key_states)), desc="qk_pn_cosine scores ({})".format(device)):
        layer_q = query_states[i][:, :, :n_tok, :]
        layer_k = key_states[i][:, :, :n_tok, :]
        num_query_heads = layer_q.shape[1]

        # pair vectors (Hq, n, d/2, 2) -> (Hq*d/2, n, 2) for batched matmul
        q_pair = torch.stack((layer_q[0, :, :, :head_dim_pair], layer_q[0, :, :, head_dim_pair:]), dim=-1)
        k_rep = layer_k[0].repeat_interleave(num_key_value_groups, dim=0) # (Hq, n, head_dim)
        k_pair = torch.stack((k_rep[:, :, :head_dim_pair], k_rep[:, :, head_dim_pair:]), dim=-1)

        q_pair = q_pair.permute(0, 2, 1, 3).reshape(-1, n_tok, 2).to(device) # (Hq*d/2, n, 2)
        k_pair = k_pair.permute(0, 2, 1, 3).reshape(-1, n_tok, 2).to(device)

        total_pairs = q_pair.shape[0]
        acc = torch.zeros(total_pairs, device=device)

        # |<q,k>| breaks factorization, so materialize inner products in chunks:
        # each (pair_chunk, row_chunk, n) block stays under ~2^27 fp32 elements (~0.5 GB)
        pair_chunk = 32
        row_chunk = max(1, min(n_tok, (1 << 27) // (pair_chunk * n_tok)))
        s_idx = torch.arange(n_tok, device=device).unsqueeze(0)

        for p0 in range(0, total_pairs, pair_chunk):
            q_blk_all = q_pair[p0:p0+pair_chunk]
            k_blk = k_pair[p0:p0+pair_chunk].transpose(1, 2) # (nb, 2, n)
            for t0 in range(0, n_tok, row_chunk):
                q_blk = q_blk_all[:, t0:t0+row_chunk] # (nb, Bq, 2)
                inner = torch.bmm(q_blk, k_blk) # (nb, Bq, n) = <q_i^t, k_i^s>
                t_idx = torch.arange(t0, t0 + q_blk.shape[1], device=device).unsqueeze(1)
                causal = (s_idx <= t_idx).to(inner.dtype) # (Bq, n), keep s <= t only
                acc[p0:p0+q_blk_all.shape[0]] += (inner.abs() * causal).sum(dim=(1, 2))

        sigma = acc.view(num_query_heads, head_dim_pair) * norm_factor
        score_list.append(sigma.cpu())

    _qk_pn_cosine_score_cache[n_tok] = (query_states, key_states, score_list)
    return score_list

def qk_pn_cosine_pseudo_quantize(query_states, key_states, quant_args):
    hp_bit = quant_args['hp_bit']
    hp_ratio = quant_args['hp_ratio']
    lp_bit = quant_args['lp_bit']
    lp_specache_quant = quant_args['lp_specache_quant']
    quant_group_size = quant_args['quant_group_size']

    head_dim = key_states[0].shape[-1]
    head_dim_pair = head_dim // 2

    hp_chnl_num = int(head_dim_pair * hp_ratio) * 2 # total number of high-precision channels in single head
    lp_chnl_num = head_dim - hp_chnl_num            # total number of low-precision channels in single head

    num_key_value_groups = query_states[0].shape[1] // key_states[0].shape[1]

    if print_details:
        print("====== QK-PN Cosine Configuration ======")
        print("hp_bit                : ", hp_bit)
        print("hp_ratio              : ", hp_ratio)
        print("lp_bit                : ", lp_bit)
        print("> hp_chnl_num       : {}/{}".format(hp_chnl_num, head_dim))
        print("> lp_chnl_num       : {}/{}".format(lp_chnl_num, head_dim))
        print("lp_specache_quant     : ", lp_specache_quant)
        print("quant_group_size      : ", quant_group_size)
        print(">> K Avg. Bit         : {:.2f}".format(calc_mixq_k_avg_bit(hp_bit, lp_bit, hp_ratio, head_dim, quant_group_size)))
        print("=========================================")

    n_tok = key_states[0].shape[2]
    score_list = _qk_pn_cosine_pair_scores(query_states, key_states, n_tok, num_key_value_groups, head_dim_pair)

    hp_chnl_idx_list = []
    for layer_idx in range(len(key_states)):
        # scores are cached on CPU; move to the key states' device so the channel
        # indices end up on the same device as the data they gather from
        layer_scores = score_list[layer_idx].to(key_states[layer_idx].device)
        hp_chnl_idx_list.append(pair_scores_to_hp_chnl_idx(layer_scores, num_key_value_groups, hp_chnl_num, head_dim_pair))

    nmix_dequant_keys = []
    for layer_idx , layer_key_states in enumerate(key_states):
        layer_dequantized = per_channel_mixed_precision_quant(hp_bit,
                                                              lp_bit,
                                                              hp_chnl_idx_list[layer_idx],
                                                              quant_group_size,
                                                              lp_specache_quant,
                                                              layer_key_states)

        nmix_dequant_keys.append(layer_dequantized)

    return nmix_dequant_keys

def qk_pn_prefill_cosine_pseudo_quantize(query_states, key_states, prefill_len, quant_args):
    hp_bit = quant_args['hp_bit']
    hp_ratio = quant_args['hp_ratio']
    lp_bit = quant_args['lp_bit']
    lp_specache_quant = quant_args['lp_specache_quant']
    quant_group_size = quant_args['quant_group_size']

    head_dim = key_states[0].shape[-1]
    head_dim_pair = head_dim // 2

    hp_chnl_num = int(head_dim_pair * hp_ratio) * 2 # total number of high-precision channels in single head
    lp_chnl_num = head_dim - hp_chnl_num            # total number of low-precision channels in single head

    num_key_value_groups = query_states[0].shape[1] // key_states[0].shape[1]

    if print_details:
        print("====== QK-PN Prefill Cosine Configuration ======")
        print("hp_bit                : ", hp_bit)
        print("hp_ratio              : ", hp_ratio)
        print("lp_bit                : ", lp_bit)
        print("> hp_chnl_num       : {}/{}".format(hp_chnl_num, head_dim))
        print("> lp_chnl_num       : {}/{}".format(lp_chnl_num, head_dim))
        print("lp_specache_quant     : ", lp_specache_quant)
        print("quant_group_size      : ", quant_group_size)
        print(">> K Avg. Bit         : {:.2f}".format(calc_mixq_k_avg_bit(hp_bit, lp_bit, hp_ratio, head_dim, quant_group_size)))
        print("================================================")

    score_list = _qk_pn_cosine_pair_scores(query_states, key_states, prefill_len, num_key_value_groups, head_dim_pair)

    hp_chnl_idx_list = []
    for layer_idx in range(len(key_states)):
        # scores are cached on CPU; move to the key states' device so the channel
        # indices end up on the same device as the data they gather from
        layer_scores = score_list[layer_idx].to(key_states[layer_idx].device)
        hp_chnl_idx_list.append(pair_scores_to_hp_chnl_idx(layer_scores, num_key_value_groups, hp_chnl_num, head_dim_pair))

    nmix_dequant_keys = []
    for layer_idx , layer_key_states in enumerate(key_states):
        layer_dequantized = per_channel_mixed_precision_quant(hp_bit,
                                                              lp_bit,
                                                              hp_chnl_idx_list[layer_idx],
                                                              quant_group_size,
                                                              lp_specache_quant,
                                                              layer_key_states)

        nmix_dequant_keys.append(layer_dequantized)

    return nmix_dequant_keys

def qk_pn_diag_cosine_pseudo_quantize(query_states, key_states, quant_args):
    hp_bit = quant_args['hp_bit']
    hp_ratio = quant_args['hp_ratio']
    lp_bit = quant_args['lp_bit']
    lp_specache_quant = quant_args['lp_specache_quant']
    quant_group_size = quant_args['quant_group_size']

    head_dim = key_states[0].shape[-1]
    head_dim_pair = head_dim // 2

    hp_chnl_num = int(head_dim_pair * hp_ratio) * 2 # total number of high-precision channels in single head
    lp_chnl_num = head_dim - hp_chnl_num            # total number of low-precision channels in single head

    num_key_value_groups = query_states[0].shape[1] // key_states[0].shape[1]

    if print_details:
        print("====== QK-PN Diag Cosine Configuration ======")
        print("hp_bit                : ", hp_bit)
        print("hp_ratio              : ", hp_ratio)
        print("lp_bit                : ", lp_bit)
        print("> hp_chnl_num       : {}/{}".format(hp_chnl_num, head_dim))
        print("> lp_chnl_num       : {}/{}".format(lp_chnl_num, head_dim))
        print("lp_specache_quant     : ", lp_specache_quant)
        print("quant_group_size      : ", quant_group_size)
        print(">> K Avg. Bit         : {:.2f}".format(calc_mixq_k_avg_bit(hp_bit, lp_bit, hp_ratio, head_dim, quant_group_size)))
        print("=============================================")

    hp_chnl_idx_list = []
    for i, layer_key_states in enumerate(key_states):
        layer_key_front = layer_key_states[0, :, :, :head_dim_pair].repeat_interleave(num_key_value_groups, dim=0) # (num_query_heads, token_num, head_dim//2)
        layer_key_back = layer_key_states[0, :, :, head_dim_pair:].repeat_interleave(num_key_value_groups, dim=0)
        layer_query_front = query_states[i][0, :, :, :head_dim_pair] # (num_query_heads, token_num, head_dim//2)
        layer_query_back = query_states[i][0, :, :, head_dim_pair:]

        # diagonal cosine: sigma_i = (1/T) sum_t | <q_i^t, k_i^t> |  (same-position pairs only;
        # RoPE rotation cancels at s == t, so this scores pre-RoPE content alignment)
        qk_dot = layer_query_front * layer_key_front + layer_query_back * layer_key_back # (num_query_heads, token_num, head_dim//2)
        qk_score = qk_dot.abs().mean(dim=-2) # (num_query_heads, head_dim//2)

        hp_chnl_idx_list.append(pair_scores_to_hp_chnl_idx(qk_score, num_key_value_groups, hp_chnl_num, head_dim_pair))

    nmix_dequant_keys = []
    for layer_idx , layer_key_states in enumerate(key_states):
        layer_dequantized = per_channel_mixed_precision_quant(hp_bit,
                                                              lp_bit,
                                                              hp_chnl_idx_list[layer_idx],
                                                              quant_group_size,
                                                              lp_specache_quant,
                                                              layer_key_states)

        nmix_dequant_keys.append(layer_dequantized)

    return nmix_dequant_keys

def qk_pn_prefill_diag_cosine_pseudo_quantize(query_states, key_states, prefill_len, quant_args):
    hp_bit = quant_args['hp_bit']
    hp_ratio = quant_args['hp_ratio']
    lp_bit = quant_args['lp_bit']
    lp_specache_quant = quant_args['lp_specache_quant']
    quant_group_size = quant_args['quant_group_size']

    head_dim = key_states[0].shape[-1]
    head_dim_pair = head_dim // 2

    hp_chnl_num = int(head_dim_pair * hp_ratio) * 2 # total number of high-precision channels in single head
    lp_chnl_num = head_dim - hp_chnl_num            # total number of low-precision channels in single head

    num_key_value_groups = query_states[0].shape[1] // key_states[0].shape[1]

    if print_details:
        print("====== QK-PN Prefill Diag Cosine Configuration ======")
        print("hp_bit                : ", hp_bit)
        print("hp_ratio              : ", hp_ratio)
        print("lp_bit                : ", lp_bit)
        print("> hp_chnl_num       : {}/{}".format(hp_chnl_num, head_dim))
        print("> lp_chnl_num       : {}/{}".format(lp_chnl_num, head_dim))
        print("lp_specache_quant     : ", lp_specache_quant)
        print("quant_group_size      : ", quant_group_size)
        print(">> K Avg. Bit         : {:.2f}".format(calc_mixq_k_avg_bit(hp_bit, lp_bit, hp_ratio, head_dim, quant_group_size)))
        print("=====================================================")

    hp_chnl_idx_list = []
    for i, layer_key_states in enumerate(key_states):
        layer_k_prefill = layer_key_states[:, :, :prefill_len, :]
        layer_q_prefill = query_states[i][:, :, :prefill_len, :]

        layer_key_front = layer_k_prefill[0, :, :, :head_dim_pair].repeat_interleave(num_key_value_groups, dim=0) # (num_query_heads, prefill_len, head_dim//2)
        layer_key_back = layer_k_prefill[0, :, :, head_dim_pair:].repeat_interleave(num_key_value_groups, dim=0)
        layer_query_front = layer_q_prefill[0, :, :, :head_dim_pair] # (num_query_heads, prefill_len, head_dim//2)
        layer_query_back = layer_q_prefill[0, :, :, head_dim_pair:]

        # diagonal cosine on prefill: sigma_i = (1/P) sum_{t<=P} | <q_i^t, k_i^t> |
        qk_dot = layer_query_front * layer_key_front + layer_query_back * layer_key_back # (num_query_heads, prefill_len, head_dim//2)
        qk_score = qk_dot.abs().mean(dim=-2) # (num_query_heads, head_dim//2)

        hp_chnl_idx_list.append(pair_scores_to_hp_chnl_idx(qk_score, num_key_value_groups, hp_chnl_num, head_dim_pair))

    nmix_dequant_keys = []
    for layer_idx , layer_key_states in enumerate(key_states):
        layer_dequantized = per_channel_mixed_precision_quant(hp_bit,
                                                              lp_bit,
                                                              hp_chnl_idx_list[layer_idx],
                                                              quant_group_size,
                                                              lp_specache_quant,
                                                              layer_key_states)

        nmix_dequant_keys.append(layer_dequantized)

    return nmix_dequant_keys


"""
hp_chnl_idx : torch.Size([bsz=1, head_num, hp_pair_per_head * 2])
data : torch.Size([bsz=1, head_num, token_num, head_dim])
"""
def per_channel_mixed_precision_quant(hp_bit, lp_bit, hp_chnl_idx, quant_group_size, lp_specache_quant, data):
    bsz = data.size(0)
    head_num = data.size(1)
    token_num = data.size(2)
    head_dim = data.size(-1)
    hp_dim = hp_chnl_idx.size(-1)
    lp_dim = head_dim - hp_dim

    # high-precision channel indices
    hp_chnl_idx_expanded = hp_chnl_idx.unsqueeze(2).expand(-1, -1, token_num, -1)
    
    # low-precision channel indices
    mask = torch.ones((bsz, head_num, head_dim), dtype=torch.bool, device=hp_chnl_idx.device)
    mask.scatter_(dim=-1, index=hp_chnl_idx, value=False) # mark high-precision channels as False
    lp_chnl_idx = mask.nonzero(as_tuple=False)[:, -1].view(bsz, head_num, lp_dim)
    lp_chnl_idx_expanded = lp_chnl_idx.unsqueeze(2).expand(-1, -1, token_num, -1)

    # Split data into high-precision and low-precision channel groups
    layer_pre_rope_key_hp = torch.gather(
        data, 
        dim=-1, 
        index=hp_chnl_idx_expanded
    )

    layer_pre_rope_key_lp = torch.gather(
        data, 
        dim=-1, 
        index=lp_chnl_idx_expanded
    )


    # Quantize each splited data with different precision
    h_q, h_s, h_z = quantize_and_pack_cache(layer_pre_rope_key_hp,
                                            "channel",
                                            quant_group_size,
                                            hp_bit,
                                            simulate=True,
                                            padding=False,
                                            do_specache_ver=False)
    
    l_q, l_s, l_z = quantize_and_pack_cache(layer_pre_rope_key_lp,
                                            "channel",
                                            quant_group_size,
                                            lp_bit,
                                            simulate=True,
                                            padding=False,
                                            do_specache_ver=lp_specache_quant)

    # Dequantize each splited data with different precision
    hp_dequantized = dequantize_and_unpack_cache(h_q, 
                                                 h_s, 
                                                 h_z, 
                                                 "channel", 
                                                 bsz=bsz,
                                                 num_head=head_num, 
                                                 head_dim=hp_dim, 
                                                 simulate=True)
    
    lp_dequantized = dequantize_and_unpack_cache(l_q, 
                                                 l_s, 
                                                 l_z, 
                                                 "channel", 
                                                 bsz=bsz,
                                                 num_head=head_num, 
                                                 head_dim=lp_dim, 
                                                 simulate=True)
    
    # Restore data
    restored_states = torch.zeros_like(data)

    restored_states.scatter_(
        dim=-1, 
        index=hp_chnl_idx_expanded, 
        src=hp_dequantized
    )

    restored_states.scatter_(
        dim=-1, 
        index=lp_chnl_idx_expanded, 
        src=lp_dequantized
    )

    return restored_states