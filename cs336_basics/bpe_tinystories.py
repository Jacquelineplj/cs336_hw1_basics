from cs336_basics.bpe_tokenizer import train_bpe,Tokenizer
import pickle
from typing import Dict, List, Tuple
import argparse
from tqdm import tqdm
import numpy as np
import time


def save_vocab_pkl(path: str, vocab: Dict[int, bytes]) -> None:
    with open(path, "wb") as f:
        pickle.dump(vocab, f, protocol=pickle.HIGHEST_PROTOCOL)

def save_merges_pkl(path: str, merges: List[Tuple[bytes, bytes]]) -> None:
    with open(path, "wb") as f:
        pickle.dump(merges, f, protocol=pickle.HIGHEST_PROTOCOL)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices = ['train','tokenizer'],default = 'tokenizer')
    args = parser.parse_args()

    if args.mode == "train":
        input_path = "data/TinyStoriesV2-GPT4-train.txt"
        vocab_size = 10000
        special_tokens = ["<|endoftext|>"]
        vocab, merges = train_bpe(input_path, vocab_size, special_tokens)
        output_path_vocab =  "data/processed_data/tinystory_vocab"
        output_path_merges =  "data/processed_data/tinystory_merges"
        save_vocab_pkl(output_path_vocab,vocab)
        save_merges_pkl(output_path_merges,merges)

    elif args.mode == "tokenizer":
        input_path = "data/TinyStoriesV2-GPT4-train.txt"
        # input_path = "data/processed_data/tinystories_sample10.txt"
        output_path_vocab =  "data/processed_data/tinystory_vocab"
        output_path_merges =  "data/processed_data/tinystory_merges"
        save_path = "data/processed_data/tinystory_tokenids_train"
        special_tokens = ["<|endoftext|>"]
        tokenizer = Tokenizer.from_files(output_path_vocab, output_path_merges, special_tokens=special_tokens)
        dtype = np.int16

        with open(input_path, 'r', encoding = 'utf-8') as f:
            total_lines = sum(1 for _ in f)
        total_tokens = 0
        total_bytes = 0

        with open(input_path, 'r', encoding = 'utf-8') as f:
            for line in tqdm(f,total=total_lines, desc="Counting tokens"):
                total_tokens += len(tokenizer.encode(line))
        
        tokens_mm = np.memmap(save_path, dtype = dtype, mode = 'w+', shape = (total_tokens,))
        pos = 0
        start_time = time.time()
        with open(input_path, 'r', encoding = 'utf-8') as f:
            for line in tqdm(f,total=total_lines, desc="Tokenizing"):
                ids = tokenizer.encode(line)
                n = len(ids)
                tokens_mm[pos:pos+n] = ids
                pos += n
                total_bytes += len(bytes(line, encoding="utf-8"))
        end_time = time.time()
        throughput = total_bytes/ (end_time-start_time)
        tokens_mm.flush()
        ratio =  total_bytes/total_tokens
        print(f'compression ration is {ratio:.3f}')
        print(f'throughput is {throughput:.1f}')
        
    

if __name__ == "__main__":
    main()
