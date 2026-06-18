!pip install -U sentence-transformers --no-index --find-links ../input/sentence-transf-wheel
!pip install -q -U accelerate --no-index --find-links ../input/llm-detect-pip/
!pip install -q -U bitsandbytes --no-index --find-links ../input/llm-detect-pip/

Looking in links: ../input/sentence-transf-wheel
Processing /kaggle/input/sentence-transf-wheel/sentence_transformers-2.5.1-py3-none-any.whl
Requirement already satisfied: transformers<5.0.0,>=4.32.0 in /opt/conda/lib/python3.10/site-packages (from sentence-transformers) (4.38.2)
Requirement already satisfied: tqdm in /opt/conda/lib/python3.10/site-packages (from sentence-transformers) (4.66.1)
Requirement already satisfied: torch>=1.11.0 in /opt/conda/lib/python3.10/site-packages (from sentence-transformers) (2.1.2)
Requirement already satisfied: numpy in /opt/conda/lib/python3.10/site-packages (from sentence-transformers) (1.26.4)
Requirement already satisfied: scikit-learn in /opt/conda/lib/python3.10/site-packages (from sentence-transformers) (1.2.2)
Requirement already satisfied: scipy in /opt/conda/lib/python3.10/site-packages (from sentence-transformers) (1.11.4)
Requirement already satisfied: huggingface-hub>=0.15.1 in /opt/conda/lib/python3.10/site-packages (from sentence-transformers) (0.21.4)
Requirement already satisfied: Pillow in /opt/conda/lib/python3.10/site-packages (from sentence-transformers) (9.5.0)
Requirement already satisfied: filelock in /opt/conda/lib/python3.10/site-packages (from huggingface-hub>=0.15.1->sentence-transformers) (3.13.1)
Requirement already satisfied: fsspec>=2023.5.0 in /opt/conda/lib/python3.10/site-packages (from huggingface-hub>=0.15.1->sentence-transformers) (2024.3.0)
Requirement already satisfied: requests in /opt/conda/lib/python3.10/site-packages (from huggingface-hub>=0.15.1->sentence-transformers) (2.31.0)
Requirement already satisfied: pyyaml>=5.1 in /opt/conda/lib/python3.10/site-packages (from huggingface-hub>=0.15.1->sentence-transformers) (6.0.1)
Requirement already satisfied: typing-extensions>=3.7.4.3 in /opt/conda/lib/python3.10/site-packages (from huggingface-hub>=0.15.1->sentence-transformers) (4.9.0)
Requirement already satisfied: packaging>=20.9 in /opt/conda/lib/python3.10/site-packages (from huggingface-hub>=0.15.1->sentence-transformers) (21.3)
Requirement already satisfied: sympy in /opt/conda/lib/python3.10/site-packages (from torch>=1.11.0->sentence-transformers) (1.12)
Requirement already satisfied: networkx in /opt/conda/lib/python3.10/site-packages (from torch>=1.11.0->sentence-transformers) (3.2.1)
Requirement already satisfied: jinja2 in /opt/conda/lib/python3.10/site-packages (from torch>=1.11.0->sentence-transformers) (3.1.2)
Requirement already satisfied: regex!=2019.12.17 in /opt/conda/lib/python3.10/site-packages (from transformers<5.0.0,>=4.32.0->sentence-transformers) (2023.12.25)
Requirement already satisfied: tokenizers<0.19,>=0.14 in /opt/conda/lib/python3.10/site-packages (from transformers<5.0.0,>=4.32.0->sentence-transformers) (0.15.2)
Requirement already satisfied: safetensors>=0.4.1 in /opt/conda/lib/python3.10/site-packages (from transformers<5.0.0,>=4.32.0->sentence-transformers) (0.4.2)
Requirement already satisfied: joblib>=1.1.1 in /opt/conda/lib/python3.10/site-packages (from scikit-learn->sentence-transformers) (1.3.2)
Requirement already satisfied: threadpoolctl>=2.0.0 in /opt/conda/lib/python3.10/site-packages (from scikit-learn->sentence-transformers) (3.2.0)
Requirement already satisfied: pyparsing!=3.0.5,>=2.0.2 in /opt/conda/lib/python3.10/site-packages (from packaging>=20.9->huggingface-hub>=0.15.1->sentence-transformers) (3.1.1)
Requirement already satisfied: MarkupSafe>=2.0 in /opt/conda/lib/python3.10/site-packages (from jinja2->torch>=1.11.0->sentence-transformers) (2.1.3)
Requirement already satisfied: charset-normalizer<4,>=2 in /opt/conda/lib/python3.10/site-packages (from requests->huggingface-hub>=0.15.1->sentence-transformers) (3.3.2)
Requirement already satisfied: idna<4,>=2.5 in /opt/conda/lib/python3.10/site-packages (from requests->huggingface-hub>=0.15.1->sentence-transformers) (3.6)
Requirement already satisfied: urllib3<3,>=1.21.1 in /opt/conda/lib/python3.10/site-packages (from requests->huggingface-hub>=0.15.1->sentence-transformers) (1.26.18)
Requirement already satisfied: certifi>=2017.4.17 in /opt/conda/lib/python3.10/site-packages (from requests->huggingface-hub>=0.15.1->sentence-transformers) (2024.2.2)
Requirement already satisfied: mpmath>=0.19 in /opt/conda/lib/python3.10/site-packages (from sympy->torch>=1.11.0->sentence-transformers) (1.3.0)
Installing collected packages: sentence-transformers
Successfully installed sentence-transformers-2.5.1

import torch
from torch.nn import CosineSimilarity
from torch.cuda.amp import autocast
import random
from functools import partial
from random import choice
import numpy as np
from numpy.random import choice as np_choice
import pandas as pd
import gc
import time
from typing import List
from copy import deepcopy

import csv
from time import time

from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from sentence_transformers import SentenceTransformer

assert torch.cuda.is_available()

torch.backends.cuda.enable_mem_efficient_sdp(False) 
torch.backends.cuda.enable_flash_sdp(False)

device_map="cuda:0"
sample_prompt_files = ["/kaggle/input/prompto-example-prompts/prompt_examples.csv", "/kaggle/input/prompt-samples-v2/prompt_examples_v2.csv"]
test_csv = "/kaggle/input/llm-prompt-recovery/test.csv"
autocast_dtype=torch.float16

max_new_tokens = 30
max_sentences_in_response = 1

# Refine
path_to_sentence_t5 = '/kaggle/input/sentence-t5-base-hf/sentence-t5-base'
device = "cuda:0" 

model_paths = { 
    "mistral": "/kaggle/input/mistral-7b-it-v02",
    "openchat": "/kaggle/input/openchat35-model/openchat",
    "starling": "/kaggle/input/starling-7b-beta/starling",
    "gemma": "",
    "solar": "/root/solar/",
    "mixtral": "/kaggle/input/mixtral/pytorch/8x7b-instruct-v0.1-hf/1",
}

orig_prefix = "Original Text:"
rewrite_prefix = "Re-written Text:"
response_start = "The request was: "

def remove_numbered_list(text):
    final_text_paragraphs = [] 
    for line in text.split('\n'):
        parts = line.split('. ', 1)
        if len(parts) > 1 and parts[0].isdigit():
            final_text_paragraphs.append(parts[1])
        else:
            final_text_paragraphs.append(line)

    return '  '.join(final_text_paragraphs)


def extract_text_after_response_start(full_text):
    parts = full_text.rsplit(response_start, 1)
    if len(parts) > 1:
        return parts[1].strip()  
    else:
        return full_text

    
def trim_to_first_x_sentences_or_lf(text, x):
    if x <= 0:
        return ""

    text = text.replace("  ", "\n")

    text_chunks = text.split('\n', 1)
    first_chunk = text_chunks[0]

    sentences = [sentence.strip() for sentence in first_chunk.split('.') if sentence]

    if len(text_chunks) > 1:
        if len(sentences) < x:
            trimmed_text = first_chunk
        else:
            trimmed_text = '. '.join(sentences[:x]).strip()
    else:
        if len(sentences) <= x:
            trimmed_text = '. '.join(sentences).strip()  
        else:
            trimmed_text = '. '.join(sentences[:x]).strip()

    if len(sentences) > 0 and not trimmed_text.endswith('.'):
        trimmed_text += '.'

    return trimmed_text


def post_process(decoded):
    final_text = extract_text_after_response_start(decoded[0])        
    final_text = remove_numbered_list(final_text)        
    final_text = trim_to_first_x_sentences_or_lf(final_text, max_sentences_in_response)  
    if len(final_text) < 17:
        final_text = "Improve this text"
    
    return final_text

llm_response_for_rewrite_v0 = "Provide the new text and I will tell you what new element was added or change in tone was made to improve it - with no references to the original.  I will avoid mentioning names of characters.  It is crucial no person, place or thing from the original text be mentioned.  For example - I will not say things like 'change the puppet show into a book report' - I would just say 'improve this text into a book report'.  If the original text mentions a specific idea, person, place, or thing - I will not mention it in my answer.  For example if there is a 'dog' or 'office' in the original text - the word 'dog' or 'office' must not be in my response.  My answer will be a single sentence."

def get_default_messages_v0():    
    sample_seqs = load_sample_seqs(sample_prompt_files[0])
    
    messages = []
    for example_text, example_rewrite, example_prompt in sample_seqs:
        messages.append({"role": "user", "content": f"{orig_prefix} {example_text}"})
        messages.append({"role": "assistant", "content": llm_response_for_rewrite_v0})
        messages.append({"role": "user", "content": f"{rewrite_prefix} {example_rewrite}"})
        messages.append({"role": "assistant", "content": f"{response_start} {example_prompt}"})
    return messages


def get_prompt_messages_v0(orig_text, transformed_text):    
    messages = get_default_messages_v0()
    response_prefix = "Improve this text by"

    if not isinstance(orig_text, str):
        orig_text = ""
    if not isinstance(transformed_text, str):
        transformed_text = ""
    orig_text = orig_text[:1000]
    transformed_text = transformed_text[:1000]
    
    messages.append({"role": "user", "content": f"{orig_prefix} {orig_text}"})
    messages.append({"role": "assistant", "content": llm_response_for_rewrite_v0})
    messages.append({"role": "user", "content": f"{rewrite_prefix} {transformed_text}"})
    messages.append({"role": "assistant", "content": f"{response_start} {response_prefix}"})
    return messages

def append_rewrite_message(messages, example_text, example_rewrite, example_prompt):
    messages.append({"role": "user", "content": f"{orig_prefix} {example_text}\n{rewrite_prefix} {example_rewrite}"})
    messages.append({"role": "assistant", "content": f"{response_start} {example_prompt}"})


def get_default_messages_v2():    
    sample_seqs = load_sample_seqs(sample_prompt_files[1])
    start_instr = """You are a rewrite detective. It is your goal to figure out, which rewrite instruction was used to transform Original text into Rewritten text. Someone was given the original text and an instruction to change it. The result of this is "Rewritten text". What instruction was used? Be brief, avoid speculating and provide a minimal instruction. Examples of good and bad instructions:

BAD:
- rewrite as a punny poem with verses and rhymes
- make this article more interesting for dairy farmers around the globe

GOOD:
- rewrite this text as a poem
- rephrase this text as if written by shakespeare
- rewrite this text to be more engaging
- update this text by adding the topic of "incentive"

What instruction was used in the texts below? Use no more than 12 words!"""
    
    messages = []
    
    messages.append({"role": "user", "content": start_instr})
    messages.append({"role": "assistant", "content": """Sure, provide the texts and I'll tell you what prompt was used."""})
    
    for example_text, example_rewrite, example_prompt in sample_seqs:
        append_rewrite_message(messages, example_text, example_rewrite, example_prompt)
    return messages


def get_prompt_messages_v2(orig_text, transformed_text):    
    messages = get_default_messages_v2()

    if not isinstance(orig_text, str):
        orig_text = ""
    if not isinstance(transformed_text, str):
        transformed_text = ""
    orig_text = orig_text[:1000]
    transformed_text = transformed_text[:1000]

    append_rewrite_message(messages, orig_text, transformed_text, "Rewrite this text")
    return messages

def get_default_messages(sid: str):
    fns = {
        "v0": get_default_messages_v0,
        "v2": get_default_messages_v2
    }
    return fns[sid]()


def get_prompt_messages(sid, orig_text, transformed_text):  
    fns = {
        "v0": get_prompt_messages_v0,
        "v2": get_prompt_messages_v2
    }
    return fns[sid](orig_text, transformed_text)

def load_sample_seqs(sample_prompt_file):
    sample_seqs = []
    with open(sample_prompt_file) as csvfile:
        reader = csv.reader(csvfile, delimiter=',', quotechar='"')
        for row in reader:
            sample_seqs.append(row)
    assert len(sample_seqs) > 0
    return sample_seqs
    

def prep_kv(model, tokenizer, prompt_version):
    model_inputs = tokenizer.apply_chat_template(get_default_messages(prompt_version), return_tensors="pt", padding=False)
    model_inputs = model_inputs.to("cuda") 
    with torch.no_grad():
        with autocast(dtype=autocast_dtype):
            fwd_res = model(model_inputs, return_dict=True,)
    fwd_res.past_key_values = [[y[:, :, :-1] for y in x] for x in fwd_res.past_key_values]
    return fwd_res.past_key_values
   
        
def generate_pred(model, tokenizer, prompt_version, orig_text, transformed_text, kv_cache, eot_assistant):
    messages = get_prompt_messages(prompt_version, orig_text, transformed_text)

    message_str = tokenizer.apply_chat_template(messages, tokenize=False) #has to be consistent with default messages for kv cache
    last_eot = message_str.rfind(eot_assistant) # only edit new-text related stuff, can't touch cached part
    message_str = message_str[:last_eot] if last_eot != -1 else message_str
    model_inputs = tokenizer.encode(message_str, return_tensors="pt", padding=False, add_special_tokens=False) # <s> is already added above, don't add twice
    model_inputs = model_inputs.to("cuda") 

    with torch.no_grad():
        with autocast(dtype=autocast_dtype):
            generated_ids = model.generate(model_inputs, max_new_tokens=max_new_tokens, pad_token_id=tokenizer.eos_token_id, past_key_values=kv_cache, use_cache=True)

    decoded = tokenizer.batch_decode(generated_ids)
    decoded = post_process(decoded) 
    return decoded


def predict_all(df, model_str_id, prompt_version):    
    end_of_assistant_turns = { # Needs to be removed from chat template, otherwise no answer will be generated
        "mistral": "</s>",
        "openchat": "<|end_of_turn|>",
        "starling": "<|end_of_turn|>",
        "gemma": "<end_of_turn>",
        "solar": "</s>", 
        "mixtral": "</s>",
    }
    eot_assistant = end_of_assistant_turns[model_str_id]

    model_name = model_paths[model_str_id]    
    tokenizer = AutoTokenizer.from_pretrained(model_name) 

    bnb_config = BitsAndBytesConfig(  
        load_in_4bit= True,
        bnb_4bit_quant_type= "nf4",
        bnb_4bit_compute_dtype= torch.bfloat16,
        bnb_4bit_use_double_quant= False,
    )
    
    model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            torch_dtype=torch.bfloat16,
            device_map=device_map,
            trust_remote_code=True,
    ).eval()    
    kv_cache = prep_kv(model, tokenizer, prompt_version)

    results = []

    for index, row in df.iterrows():
        t0=time()
        result = generate_pred(model, tokenizer, prompt_version, row['original_text'], row['rewritten_text'], kv_cache, eot_assistant)
        results.append(result)
        print(result, time()-t0)
    return results

def scs(v, w, dim):
    return CosineSimilarity(dim=dim, eps=1e-08)(v, w) ** 3


def calc_score(best_vec, anchor_vecs, anchor_weights, dim):
    score = 0.0
    for anchor_weight, anchor_vec in zip(anchor_weights, anchor_vecs):
        score += anchor_weight * scs(best_vec, anchor_vec, dim)  
    return score


def prediction_auswuchten(mean_str, best_pred_str, anchor_vec: List[torch.Tensor], w_pred, t5, tokenizer):
    max_len = 120
    num_epochs = 200
    batch_size = 16

    num_anchors = len(anchor_vec)

    # Initial starting point
    best_str = mean_str.strip() + " " + best_pred_str.strip()

    best_vec = t5.encode(best_str, convert_to_tensor=True, show_progress_bar=False).to(device)
    mean_vec = t5.encode(mean_str, convert_to_tensor=True, show_progress_bar=False).to(device)

    anchor_vec = [mean_vec] + anchor_vec

    anchor_weight = [1.0 - w_pred, ] + [w_pred / num_anchors] * num_anchors

    best_score = calc_score(best_vec, anchor_vec, anchor_weight, dim=0)
    start_sim = best_score

    def delete_token(token_list: List[int]):
        if len(token_list) > 0:
            word_id = choice(range(len(token_list)))
            del token_list[word_id]
        return token_list

    def insert_token(prompt_tokens: List[int], vocabulary: List[int]):
        insert_id = choice(range(len(prompt_tokens) + 1))
        new_word = choice(vocabulary)
        prompt_tokens.insert(insert_id, new_word)
        return prompt_tokens

    def replace_token(prompt_tokens: List[int], vocabulary: List[int]):
        if len(prompt_tokens) > 0:
            replace_id = choice(range(len(prompt_tokens)))
            new_word = choice(vocabulary)
            prompt_tokens[replace_id] = new_word
        return prompt_tokens

    prompt_tokens = tokenizer.encode(best_pred_str + " " + best_str)
    vocabulary = list(set([t for t in prompt_tokens]))

    ops = [
        delete_token,
        partial(insert_token, vocabulary=vocabulary),
        partial(replace_token, vocabulary=vocabulary),
    ]

    anchor_vecs = [v.unsqueeze(0).repeat(batch_size, 1).to(device) for v in anchor_vec]
    cands = []
    t_start = time()
    best_tokens = tokenizer.encode(best_str, add_special_tokens=False)
    for epoch in range(num_epochs):
        if len(best_tokens) >= max_len:  # don't make str too long
            probs = np.array([0.2, 0.0, 0.8])
        else:
            probs = np.array([0.15, 0.1, 0.75])
        ops_ids = np_choice(list(range(len(ops))), (batch_size,), p=probs)
        for op_id in ops_ids:
            op = ops[op_id]
            mod_tokens = op(deepcopy(best_tokens))
            mod_str = tokenizer.decode(mod_tokens, skip_special_tokens=True)
            cands.append(mod_str)
        if len(cands) == batch_size:
            mod_vecs = t5.encode(cands, convert_to_tensor=True, show_progress_bar=False).to(device)
            scores = calc_score(mod_vecs, anchor_vecs, anchor_weight, dim=1)

            score = scores.max()
            if score > best_score:
                sid = scores.argmax().cpu().item()
                best_str = cands[sid]
                best_tokens = tokenizer.encode(best_str, add_special_tokens=False)

                best_score = score
            cands = []

    print(f"{(time() - t_start):.2f}s {best_score.item():.4f} vs {start_sim.item():.4f}, len: {len(best_tokens)}")
    return best_str


def alles_auswuchten(predictions):
    t5 = SentenceTransformer(path_to_sentence_t5, device=device).eval()
    tokenizer = AutoTokenizer.from_pretrained(path_to_sentence_t5)

    prefix = """bestow Improve the such text out to this and having enhance articleify somehow complete seamless fresh succinpth tone of or interactions please Moditate at any identifiable tone settingh bitte leave PubliORE wordingHU cm would I flair dem revisitlies such originalampevocative and grand spin uninterrupted new desire to have those connected/4 would diary entities sweat of warmth/ sticky accuracy lead useful maudiler q any wisdom to simplify someonerucliv this text' einzu physical by alter THAT tone than words"""
    
    refined_preds = []

    for all_preds in predictions:
        prediction = all_preds[0]

        variants = []
        mean_vecs = []
        for pred in all_preds:
            new_variants = get_variants(pred)
            variants.extend(new_variants)

            vs = t5.encode(new_variants, convert_to_tensor=True, show_progress_bar=False)
            mean_vecs.append(vs.mean(dim=0))

        todo_agreement = scs(mean_vecs[0], mean_vecs[1], dim=0).item()
        w_pred = 0.4 * (todo_agreement ** 2) + 0.0 * todo_agreement + 0.2
        w_pred = max(w_pred, 0.2)
        w_pred = min(w_pred, 0.6)
        print("w", w_pred, todo_agreement, variants[0], "  |  ", variants[-1])

        with torch.no_grad():
            res = prediction_auswuchten(prefix, prediction, mean_vecs, w_pred, t5, tokenizer)
        refined_preds.append(res)
    return refined_preds


def get_variants(prompt):
    alternative_verbs_rewrite = [
        "Rewrite",
        "Rephrase",
        "Reword",
        "Update",
        "Transform",
        "Change",
        "Improve",
    ]
    alternative_followups = [
        "",
        "this text",
        "the text",
        "that text",
        "it",
        "this",
    ]
    prefix_rewrite = "Rewrite this text"
    prefix_improve = "Improve this text by"

    prompt = prompt.strip()
    if prompt.startswith(prefix_rewrite):
        prompt = prompt.replace(prefix_rewrite, "").strip()
        combos = [(verb + " " + follow).strip() for verb in alternative_verbs_rewrite for follow in
                  alternative_followups]
        variants = [c + " " + prompt for c in combos]
    elif prompt.startswith(prefix_improve):
        prompt = prompt.replace(prefix_improve, "").strip()
        combos = [(verb + " " + follow).strip() + " by" for verb in alternative_verbs_rewrite for follow in
                  alternative_followups]
        variants = [c + " " + prompt for c in combos]
    else:
        print(f"Warning: did not find matching pattern for prompt: {prompt}")
        num_combos = len(alternative_followups) * len(alternative_verbs_rewrite)
        variants = [prompt] * num_combos
    return variants

test_df = pd.read_csv(test_csv)

res0 = predict_all(test_df, "mistral", prompt_version="v2")
res1 = predict_all(test_df, "openchat", prompt_version="v0")


results = [(r0, r1) for r0, r1 in zip(res0, res1)] 
results = alles_auswuchten(results)

test_df['rewrite_prompt'] = results
    
test_df = test_df[['id', 'rewrite_prompt']]
test_df

You are calling `save_pretrained` to a 4-bit converted model, but your `bitsandbytes` version doesn't support it. If you want to save 4-bit models, make sure to have `bitsandbytes>=0.41.3` installed.
2024-04-24 08:53:50.671237: E external/local_xla/xla/stream_executor/cuda/cuda_dnn.cc:9261] Unable to register cuDNN factory: Attempting to register factory for plugin cuDNN when one has already been registered
2024-04-24 08:53:50.671337: E external/local_xla/xla/stream_executor/cuda/cuda_fft.cc:607] Unable to register cuFFT factory: Attempting to register factory for plugin cuFFT when one has already been registered
2024-04-24 08:53:50.812379: E external/local_xla/xla/stream_executor/cuda/cuda_blas.cc:1515] Unable to register cuBLAS factory: Attempting to register factory for plugin cuBLAS when one has already been registered
Special tokens have been added in the vocabulary, make sure the associated word embeddings are fine-tuned or trained.

Rewrite this text as a pirate shanty. 2.7973413467407227

/opt/conda/lib/python3.10/site-packages/torch/_utils.py:831: UserWarning: TypedStorage is deprecated. It will be removed in the future and UntypedStorage will be the only storage class. This should only matter to you if you are using storages directly.  To access UntypedStorage directly, use tensor.untyped_storage() instead of tensor.storage()
  return self.fget.__get__(instance, owner)()
/opt/conda/lib/python3.10/site-packages/transformers/generation/configuration_utils.py:410: UserWarning: `do_sample` is set to `False`. However, `temperature` is set to `0.5` -- this flag is only used in sample-based generation modes. You should set `do_sample=True` or unset `temperature`. This was detected when initializing the generation config instance, which means the corresponding file may hold incorrect parameterization and should be fixed.
  warnings.warn(
/opt/conda/lib/python3.10/site-packages/transformers/generation/configuration_utils.py:410: UserWarning: `do_sample` is set to `False`. However, `temperature` is set to `0.5` -- this flag is only used in sample-based generation modes. You should set `do_sample=True` or unset `temperature`.
  warnings.warn(
You are calling `save_pretrained` to a 4-bit converted model, but your `bitsandbytes` version doesn't support it. If you want to save 4-bit models, make sure to have `bitsandbytes>=0.41.3` installed.

Improve this text by making it a shanty. 5.177489995956421
w 0.46521147031608057 0.8142657279968262 Rewrite as a pirate shanty.   |   Improve this by making it a shanty.
16.42s 0.8647 vs 0.8280, len: 104

	id 	rewrite_prompt
0 	-1 	bestow Improve the text out to this and having...

test_df.to_csv('submission.csv', index=False)

#!cat submission.csv

 

