import os
import json
from transformers import AutoConfig, AutoTokenizer
import torch

# default root: new extractions (make_output_simple.py) are written here,
# i.e. <repo>/activations (created by make_activations.sh)
BASE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "activations")

# roots searched IN ORDER when loading saved activations; a (model_path, dataset_path,
# question_no) combination resolves to the first root containing its question directory
BASE_PATH_CANDIDATES = [
    BASE_PATH,
]

ATTN_POST_SOFTMAX_FILENAME = "attnWeights_post_softmax.pt"
JSON_FILENAME = "outseq_sample0.json"
KVCACHE_FILENAME = "kvcache.pt"
PRE_ROPE_QUERY_FILENAME = "pre_rope_queries.pt"
POST_ROPE_QUERY_FILENAME = "post_rope_queries.pt"
PRE_ROPE_KEY_FILENAME = "pre_rope_keys.pt"
INPUT_ACTIVATIONS_FILENAME = "input_activations.pt"
VOCAB_LOGIT_FILENAME = "raw_output_logits.pt"


def make_tensorlist_to_float32(tensor_list):
    for layer_idx in range(len(tensor_list)):
        tensor_list[layer_idx] = tensor_list[layer_idx].to(torch.float32)
    return tensor_list

def check_path(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found : run `bash make_activations.sh` first!")

def resolve_question_dir(model_path, dataset_path, question_no, must_exist=True):

    rel_dir = os.path.join("{}_{}".format(model_path.split('/')[-1],
                                          dataset_path.split('/')[-1].split('.')[0]),
                           "question{}".format(question_no))
    for base in BASE_PATH_CANDIDATES:
        candidate = os.path.join(base, rel_dir)
        if os.path.isdir(candidate):
            return candidate
    if must_exist:
        raise FileNotFoundError(
            f"{rel_dir} not found under any of {BASE_PATH_CANDIDATES} : "
            "run `bash make_activations.sh` first!")
    return os.path.join(BASE_PATH, rel_dir)

def get_json_data(model_path, dataset_path, question_no):
    print("Loading outseq json data ...")
    json_path = os.path.join(resolve_question_dir(model_path, dataset_path, question_no),
                             JSON_FILENAME)

    check_path(json_path)
    
    with open(json_path, 'r') as f:
        json_data = json.load(f)
    
    return json_data

def get_post_softmax_attnWeight(model_path, dataset_path, question_no):
    print("Loading attention weights (after softmax) ...")
    attn_path = os.path.join(resolve_question_dir(model_path, dataset_path, question_no),
                             ATTN_POST_SOFTMAX_FILENAME)

    check_path(attn_path)

    attn_weights = torch.load(attn_path, map_location='cuda:0')
    # attn_weights = torch.load(attn_path, map_location='cpu')
    return attn_weights

def get_kvcache(model_path, dataset_path, question_no):
    print("Loading key-value cache ...")
    kvcache_path = os.path.join(resolve_question_dir(model_path, dataset_path, question_no),
                                KVCACHE_FILENAME)

    check_path(kvcache_path)

    kvcache = torch.load(kvcache_path, map_location='cuda:0')
    return kvcache

def get_pre_rope_query_states(model_path, dataset_path, question_no):
    print("Loading pre-rope query states ...")
    query_path = os.path.join(resolve_question_dir(model_path, dataset_path, question_no),
                              PRE_ROPE_QUERY_FILENAME)

    check_path(query_path)

    query_states = torch.load(query_path, map_location='cuda:0')
    return query_states

def get_pre_rope_key_states(model_path, dataset_path, question_no):
    print("Loading pre-rope key states ...")
    key_path = os.path.join(resolve_question_dir(model_path, dataset_path, question_no),
                            PRE_ROPE_KEY_FILENAME)

    check_path(key_path)

    key_states = torch.load(key_path, map_location='cuda:0')
    return key_states


def get_post_rope_query_states(model_path, dataset_path, question_no):
    print("Loading post-rope query states ...")
    query_path = os.path.join(resolve_question_dir(model_path, dataset_path, question_no),
                              POST_ROPE_QUERY_FILENAME)
    
    check_path(query_path)

    query_states = torch.load(query_path, map_location='cuda:0')
    return query_states


def get_post_rope_keys(kvcache, model_path):
    config = AutoConfig.from_pretrained(model_path)

    post_rope_key_tensor = [torch.zeros(0, dtype=torch.bfloat16) for _ in range(config.num_hidden_layers)]

    for layer_idx in range(config.num_hidden_layers):
        post_rope_key_tensor[layer_idx] = kvcache[layer_idx][0].to(torch.float32)
        
    return post_rope_key_tensor

def get_values(kvcache, model_path):
    config = AutoConfig.from_pretrained(model_path)

    value_tensor = [torch.zeros(0, dtype=torch.bfloat16) for _ in range(config.num_hidden_layers)]

    for layer_idx in range(config.num_hidden_layers):
        value_tensor[layer_idx] = kvcache[layer_idx][1].to(torch.float32)
        
    return value_tensor

def get_input_activations(model_path, dataset_path, question_no):
    print("Loading input activations ...")
    input_activations_path = os.path.join(resolve_question_dir(model_path, dataset_path, question_no),
                                          INPUT_ACTIVATIONS_FILENAME)
    
    check_path(input_activations_path)

    input_activations = torch.load(input_activations_path, map_location='cuda:0')
    return input_activations

def get_vocab_logits(model_path, dataset_path, question_no):
    print("Loading output logits ...")
    vocab_logit_path = os.path.join(resolve_question_dir(model_path, dataset_path, question_no),
                                    VOCAB_LOGIT_FILENAME)
    
    check_path(vocab_logit_path)

    vocab_logits = torch.load(vocab_logit_path, map_location='cuda:0')
    return vocab_logits

def get_tokenizer(model_path):
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    tokenizer.padding_side = 'left'
    return tokenizer

def make_output_path(model_path, dataset_path, question_no):
    # resolve to the root that actually holds this question dir;
    # falls back to BASE_PATH for combinations that don't exist yet (new outputs)
    return resolve_question_dir(model_path, dataset_path, question_no, must_exist=False)

