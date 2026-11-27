
def calc_kivi_k_avg_bit(kivi_quant_bit, head_dim, quant_group_size):
    token_num = quant_group_size * 100
    numel = token_num * head_dim

    act_mem = kivi_quant_bit * token_num * head_dim
    s_mem = 16 * (token_num // quant_group_size) * head_dim
    z_mem = 16 * (token_num // quant_group_size) * head_dim
    
    total_mem = act_mem + s_mem + z_mem
    
    return total_mem / numel

def calc_polarquant_k_avg_bit(rho_bit, phi_bit, head_dim, quant_group_size):
    token_num = quant_group_size * 100
    numel = token_num * head_dim

    rho_act_mem = rho_bit * token_num * (head_dim//2)
    rho_s_mem = 16 * (token_num // quant_group_size) * (head_dim//2)
    rho_z_mem = 16 * (token_num // quant_group_size) * (head_dim//2)

    phi_act_mem = phi_bit * token_num * (head_dim//2)
    phi_s_mem = 16 * (token_num // quant_group_size) * (head_dim//2)
    phi_z_mem = 16 * (token_num // quant_group_size) * (head_dim//2)

    total_mem = rho_act_mem + rho_s_mem + rho_z_mem + phi_act_mem + phi_s_mem + phi_z_mem
    
    return total_mem / numel

def calc_mixq_k_avg_bit(hp_bit, lp_bit, hp_ratio, head_dim, quant_group_size):
    token_num = quant_group_size * 100
    numel = token_num * head_dim

    head_dim_pair = head_dim // 2
    hp_chnl_num = int(head_dim_pair * hp_ratio) * 2
    lp_chnl_num = head_dim - hp_chnl_num

    hp_act_mem = hp_bit * token_num * hp_chnl_num
    hp_s_mem = 16 * (token_num // quant_group_size) * hp_chnl_num
    hp_z_mem = 16 * (token_num // quant_group_size) * hp_chnl_num

    lp_act_mem = lp_bit * token_num * lp_chnl_num
    lp_s_mem = 16 * (token_num // quant_group_size) * lp_chnl_num
    lp_z_mem = 16 * (token_num // quant_group_size) * lp_chnl_num

    total_mem = hp_act_mem + hp_s_mem + hp_z_mem + lp_act_mem + lp_s_mem + lp_z_mem
    
    return total_mem / numel