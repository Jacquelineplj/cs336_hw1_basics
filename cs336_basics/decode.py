import numpy as np
import torch
import torch.nn as nn
from einops import rearrange
import json
import os

from cs336_basics.bpe_tokenizer import train_bpe, Tokenizer
from cs336_basics.architecture import *
from cs336_basics.training_utils import *
from cs336_basics.training_utils import _to_device_and_compile
from cs336_basics.training_loop import *

@torch.no_grad()
def decode(model, prompt, tokenizer, max_length, device, top_p: float | None, tau = 1):
    """
    input
    - model: lm model to generate text
    - prompt: 1D np array of size (sequence_lenth,)
    - tokenizer: a bpe tokenizer trained before
    - max_length: the maximum number of generated tokens
    - top_p: whether to use top_p sampling
    """
    assert tau > 0, "temperature must be above zero"
    model.eval()

    special_token = tokenizer.token2index['<|endoftext|>'.encode('utf-8')]
    seq_len,original_sequence_length = len(prompt), len(prompt)
    prompt = np.array(prompt)
    prompt = torch.from_numpy(prompt).long().to(device)
    prompt = rearrange(prompt, "seq_len -> 1 seq_len")
    while seq_len < max_length:
        output = model(prompt) #[1,seq_len,vocab_size]
        last_row = output[0, -1, :] # [vocab_size,]
        last_row /= tau
        probs = softmax(last_row, dim = -1)
        if top_p is not None:
            probs = top_p_sampling(probs, top_p)
        next_token = torch.multinomial(probs, num_samples = 1)
        next_token = rearrange(next_token, "1 -> 1 1")
        prompt = torch.cat([prompt,next_token], dim = -1)
        if next_token.item() == special_token:
            break
        seq_len += 1
        print(seq_len)
    new_token_ids = prompt[:, original_sequence_length:]
    return new_token_ids



def top_p_sampling(probs: torch.Tensor, top_p : float):
    """
    probs [vocab_size, ]
    prob_p probability cutoff
    """
    vocab_size = probs.shape[0]
    sorted_probs, sorted_ids = torch.sort(probs, descending = True)

    cdf = torch.cumsum(sorted_probs, dim = 0)
    for cut_off in range(vocab_size):
        if cdf[cut_off].item() >= top_p:
            break
    if cut_off != vocab_size-1:
        no_keep_idx =  sorted_ids[cut_off+1:]
        mask = torch.zeros((vocab_size,), device=probs.device, dtype=torch.bool)
        mask[no_keep_idx] = 1
        probs = probs.masked_fill(mask, 0)
        probs = probs/(probs.sum()+ 1e-12)
    return probs


def main():
        output_path_vocab =  "data/processed_data/tinystory_vocab"
        output_path_merges =  "data/processed_data/tinystory_merges"
        special_tokens = ["<|endoftext|>"]
        tokenizer = Tokenizer.from_files(output_path_vocab, output_path_merges, special_tokens=special_tokens)

        CONFIG_PATH = "cs336_basics/config/config_tiny_story.json"
        with open(CONFIG_PATH, 'r') as f:
            config = json.load(f)
        args = {}
        for par in config.values():
            args.update(par)
        
        model_path = args["save_path"]
        model = Transformer_Lm(**config['model'])
        model, device = _to_device_and_compile(model)
        optimizer = AdamW(model.parameters(), lr = args['lr'], weight_decay = args['weight_decay'])
        resume_path = os.path.join(model_path,f"_{args['resume_checkpoint']}iter_.pt")
        start_iter = load_checkpoint(resume_path, model, optimizer)
        print(f"Resumed at iteration {start_iter}")

        prompt = "Once upon a time, there was"
        prompt_encoded = tokenizer.encode(prompt)
        answer = decode(model, prompt_encoded, tokenizer, 256, device, top_p = 1, tau = 1)
        # Convert tensor to list of integers
        answer = answer.squeeze(0).cpu().tolist()
        answer = tokenizer.decode(answer)
        print(answer)

if __name__ == "__main__":
    main()




