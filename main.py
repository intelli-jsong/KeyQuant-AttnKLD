
from util_methods import eval, get_post_rope_q, get_post_rope_k
from tqdm import tqdm

def get_quant_args_list():
    quant_group_size = 128

    kivi_3 = {
        'method': 'kivi_3',
        'kivi_quant_bit': 3,
        'quant_group_size': quant_group_size,
        'do_specache_quant': False,
    }

    polarquant_3 = {
        'method': 'polarquant_3',
        'rho_bit': 3,
        'rho_do_specache': False,
        'phi_bit': 3,
        'phi_do_specache': False,
        'quant_group_size': quant_group_size,
    }

    kivi_2 = {
        'method': 'kivi_2',
        'kivi_quant_bit': 2,
        'quant_group_size': quant_group_size,
        'do_specache_quant': False,
    }

    polarquant_2 = {
        'method': 'polarquant_2',
        'rho_bit': 2,
        'rho_do_specache': False,
        'phi_bit': 2,
        'phi_do_specache': False,
        'quant_group_size': quant_group_size,
    }


    quant_list = [kivi_3, polarquant_3, kivi_2, polarquant_2]
    # mixq_args_32 = mixq_args_list(hbit=3, hpratio=0.1, lbit=2, lspec=False, quant_group_size=quant_group_size)
    mixq_args_31 = mixq_args_list(hbit=3, hpratio=0.5, lbit=1, lspec=False, quant_group_size=quant_group_size)
    mixq_args_31_spec = mixq_args_list(hbit=3, hpratio=0.5, lbit=1, lspec=True, quant_group_size=quant_group_size)
    mixq_prefill_args_31_spec = mixq_prefill_args_list(hbit=3, hpratio=0.5, lbit=1, lspec=True, quant_group_size=quant_group_size)
    mixq_prefill_args_31 = mixq_prefill_args_list(hbit=3, hpratio=0.5, lbit=1, lspec=False, quant_group_size=quant_group_size)
    
    # quant_list.extend(mixq_args_32)
    quant_list.extend(mixq_args_31)
    quant_list.extend(mixq_args_31_spec)
    quant_list.extend(mixq_prefill_args_31)
    quant_list.extend(mixq_prefill_args_31_spec)

    
    return quant_list

def mixq_args_list(hbit, hpratio, lbit, lspec, quant_group_size):
    k_range_mixq = {
        'method': 'k_range_mixq_{}{}_spec'.format(hbit, lbit) if lspec else 'k_range_mixq_{}{}'.format(hbit, lbit),
        'hp_bit': hbit,
        'hp_ratio': hpratio,
        'lp_bit': lbit,
        'lp_specache_quant': lspec,
        'quant_group_size': quant_group_size,
    }

    k_magnitude_mixq = {
        'method': 'k_magnitude_mixq_{}{}_spec'.format(hbit, lbit) if lspec else 'k_magnitude_mixq_{}{}'.format(hbit, lbit),
        'hp_bit': hbit,
        'hp_ratio': hpratio,
        'lp_bit': lbit,
        'lp_specache_quant': lspec,
        'quant_group_size': quant_group_size,
    }

    k_pairnorm_mixq = {
        'method': 'k_pairnorm_mixq_{}{}_spec'.format(hbit, lbit) if lspec else 'k_pairnorm_mixq_{}{}'.format(hbit, lbit),
        'hp_bit': hbit,
        'hp_ratio': hpratio,
        'lp_bit': lbit,
        'lp_specache_quant': lspec,
        'quant_group_size': quant_group_size,
    }

    qk_pn_diag_joint = {
        'method': 'qk_pn_diag_joint_{}{}_spec'.format(hbit, lbit) if lspec else 'qk_pn_diag_joint_{}{}'.format(hbit, lbit),
        'hp_bit': hbit,
        'hp_ratio': hpratio,
        'lp_bit': lbit,
        'lp_specache_quant': lspec,
        'quant_group_size': quant_group_size,
    }

    qk_pn_separable = {
        'method': 'qk_pn_separable_{}{}_spec'.format(hbit, lbit) if lspec else 'qk_pn_separable_{}{}'.format(hbit, lbit),
        'hp_bit': hbit,
        'hp_ratio': hpratio,
        'lp_bit': lbit,
        'lp_specache_quant': lspec,
        'quant_group_size': quant_group_size,
    }

    qk_pn_joint = {
        'method': 'qk_pn_joint_{}{}_spec'.format(hbit, lbit) if lspec else 'qk_pn_joint_{}{}'.format(hbit, lbit),
        'hp_bit': hbit,
        'hp_ratio': hpratio,
        'lp_bit': lbit,
        'lp_specache_quant': lspec,
        'quant_group_size': quant_group_size,
    }

    qk_pn_cosine = {
        'method': 'qk_pn_cosine_{}{}_spec'.format(hbit, lbit) if lspec else 'qk_pn_cosine_{}{}'.format(hbit, lbit),
        'hp_bit': hbit,
        'hp_ratio': hpratio,
        'lp_bit': lbit,
        'lp_specache_quant': lspec,
        'quant_group_size': quant_group_size,
    }

    qk_pn_diag_cosine = {
        'method': 'qk_pn_diag_cosine_{}{}_spec'.format(hbit, lbit) if lspec else 'qk_pn_diag_cosine_{}{}'.format(hbit, lbit),
        'hp_bit': hbit,
        'hp_ratio': hpratio,
        'lp_bit': lbit,
        'lp_specache_quant': lspec,
        'quant_group_size': quant_group_size,
    }

    return [k_range_mixq, k_magnitude_mixq, k_pairnorm_mixq, qk_pn_diag_joint, qk_pn_separable, qk_pn_joint, qk_pn_cosine, qk_pn_diag_cosine]

def mixq_prefill_args_list(hbit, hpratio, lbit, lspec, quant_group_size):
    k_range_prefill = {
        'method': 'k_range_prefill_{}{}_spec'.format(hbit, lbit) if lspec else 'k_range_prefill_{}{}'.format(hbit, lbit),
        'hp_bit': hbit,
        'hp_ratio': hpratio,
        'lp_bit': lbit,
        'lp_specache_quant': lspec,
        'quant_group_size': quant_group_size,
    }

    k_magnitude_prefill = {
        'method': 'k_magnitude_prefill_{}{}_spec'.format(hbit, lbit) if lspec else 'k_magnitude_prefill_{}{}'.format(hbit, lbit),
        'hp_bit': hbit,
        'hp_ratio': hpratio,
        'lp_bit': lbit,
        'lp_specache_quant': lspec,
        'quant_group_size': quant_group_size,
    }

    k_pairnorm_prefill = {
        'method': 'k_pairnorm_prefill_{}{}_spec'.format(hbit, lbit) if lspec else 'k_pairnorm_prefill_{}{}'.format(hbit, lbit),
        'hp_bit': hbit,
        'hp_ratio': hpratio,
        'lp_bit': lbit,
        'lp_specache_quant': lspec,
        'quant_group_size': quant_group_size,
    }

    qk_pn_prefill_diag_joint = {
        'method': 'qk_pn_prefill_diag_joint_{}{}_spec'.format(hbit, lbit) if lspec else 'qk_pn_prefill_diag_joint_{}{}'.format(hbit, lbit),
        'hp_bit': hbit,
        'hp_ratio': hpratio,
        'lp_bit': lbit,
        'lp_specache_quant': lspec,
        'quant_group_size': quant_group_size,
    }

    qk_pn_prefill_separable = {
        'method': 'qk_pn_prefill_separable_{}{}_spec'.format(hbit, lbit) if lspec else 'qk_pn_prefill_separable_{}{}'.format(hbit, lbit),
        'hp_bit': hbit,
        'hp_ratio': hpratio,
        'lp_bit': lbit,
        'lp_specache_quant': lspec,
        'quant_group_size': quant_group_size,
    }

    qk_pn_prefill_joint = {
        'method': 'qk_pn_prefill_joint_{}{}_spec'.format(hbit, lbit) if lspec else 'qk_pn_prefill_joint_{}{}'.format(hbit, lbit),
        'hp_bit': hbit,
        'hp_ratio': hpratio,
        'lp_bit': lbit,
        'lp_specache_quant': lspec,
        'quant_group_size': quant_group_size,
    }

    qk_pn_prefill_cosine = {
        'method': 'qk_pn_prefill_cosine_{}{}_spec'.format(hbit, lbit) if lspec else 'qk_pn_prefill_cosine_{}{}'.format(hbit, lbit),
        'hp_bit': hbit,
        'hp_ratio': hpratio,
        'lp_bit': lbit,
        'lp_specache_quant': lspec,
        'quant_group_size': quant_group_size,
    }

    qk_pn_prefill_diag_cosine = {
        'method': 'qk_pn_prefill_diag_cosine_{}{}_spec'.format(hbit, lbit) if lspec else 'qk_pn_prefill_diag_cosine_{}{}'.format(hbit, lbit),
        'hp_bit': hbit,
        'hp_ratio': hpratio,
        'lp_bit': lbit,
        'lp_specache_quant': lspec,
        'quant_group_size': quant_group_size,
    }

    return [k_range_prefill, k_magnitude_prefill, k_pairnorm_prefill, qk_pn_prefill_diag_joint, qk_pn_prefill_separable, qk_pn_prefill_joint, qk_pn_prefill_cosine, qk_pn_prefill_diag_cosine]

def main(model_path, dataset_path, question_no):
    quant_args_list = get_quant_args_list()

    results = []

    post_rope_query_states, prefill_len = get_post_rope_q(model_path, dataset_path, question_no)
    post_rope_key_states, _ = get_post_rope_k(model_path, dataset_path, question_no)

    for quant_args in tqdm(quant_args_list):
        attn_kld = eval(post_rope_query_states, post_rope_key_states, prefill_len, quant_args, eval_method="attn_kl")
        quant_error = eval(post_rope_query_states, post_rope_key_states, prefill_len, quant_args, eval_method="key_quant_error")
        results.append({
            'method': quant_args['method'],
            'attn_kl_divergence': attn_kld,
            'key_quant_error': quant_error,
        })

    
    print_results(results, model_path, dataset_path, question_no)

def print_results(results, model_path, dataset_path, question_no):
    print("\nEvaluation Results:")
    print("model: {}, dataset: {}, question_no: {}".format(model_path.split('/')[-1], dataset_path.split('/')[-1].split('.')[0], question_no))
    print("====================================================================================================")

    # baselines print as-is; mixq results are grouped into spec/non-spec pairs per method family
    mixq_families = []   # family = method name without '_spec', in evaluation order
    family_results = {}  # family -> {'base': res, 'spec': res}
    for res in results:
        method = res['method']
        if 'kivi' in method or 'polarquant' in method:
            print("Method: {:<30s} | ∆_K: {:>8.3f} | D_KL: {:>8.5f}".format(
                method, res['key_quant_error'], res['attn_kl_divergence']
            ))
            print("----------------------------------------------------------------------------------------------------")
            continue
        family = method[:-len('_spec')] if method.endswith('_spec') else method
        if family not in family_results:
            family_results[family] = {}
            mixq_families.append(family)
        family_results[family]['spec' if method.endswith('_spec') else 'base'] = res

    oracle_families = [f for f in mixq_families if 'prefill' not in f]
    prefill_families = [f for f in mixq_families if 'prefill' in f]

    for group_title, group_families in [('Oracle', oracle_families), ('Prefill', prefill_families)]:
        print("\n[Mixed-precision {}] values: spec (non-spec)".format(group_title))
        print("====================================================================================================")
        for family in group_families:
            pair = family_results[family]
            base_res, spec_res = pair.get('base'), pair.get('spec')
            kqe_spec = "{:>8.3f}".format(spec_res['key_quant_error']) if spec_res else "       -"
            kqe_base = "{:>8.3f}".format(base_res['key_quant_error']) if base_res else "       -"
            kld_spec = "{:>8.5f}".format(spec_res['attn_kl_divergence']) if spec_res else "       -"
            kld_base = "{:>8.5f}".format(base_res['attn_kl_divergence']) if base_res else "       -"
            print("Method: {:<30s} | ∆_K: {} ({}) | D_KL: {} ({})".format(
                family, kqe_spec, kqe_base, kld_spec, kld_base
            ))
            print("----------------------------------------------------------------------------------------------------")

if __name__ == "__main__":
    import argparse

    # Evaluated settings (activations must be generated first with make_activations.sh):
    #   --model_path deepseek-ai/DeepSeek-R1-Distill-Llama-8B --dataset_path eval/data/livecodebench_v5.jsonl --question_no 9
    #   --model_path deepseek-ai/DeepSeek-R1-Distill-Qwen-7B  --dataset_path eval/data/aime25.jsonl           --question_no 0
    parser = argparse.ArgumentParser(description="Key quantization error / attention KL divergence per quantization method")
    parser.add_argument("--model_path", type=str, default="deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
                        help="HF model id or local model dir (same value used for make_output_simple.py)")
    parser.add_argument("--dataset_path", type=str, default="eval/data/livecodebench_v5.jsonl",
                        help="dataset jsonl used for activation extraction")
    parser.add_argument("--question_no", type=int, default=9,
                        help="question number (line index in the dataset jsonl)")
    args = parser.parse_args()

    main(args.model_path, args.dataset_path, args.question_no)