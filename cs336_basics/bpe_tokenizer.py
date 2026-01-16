from .pretokenization_example import find_chunk_boundaries
import regex as re
import multiprocessing as mp
from collections import defaultdict
from typing import Iterable, Iterator
import pickle

PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

_SPLIT_PAT = None  # 子进程缓存：special token split pattern
_TOK_PAT = None    # 子进程缓存：token pattern

def train_bpe(input_path: str, vocab_size: int, special_tokens: list[str]) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """
    Train a BPE tokenizer on the given input path.
    """
    num_processes = min(mp.cpu_count()//2, 8)
    vocab = vocab_initialization(special_tokens)
    count = pretokenization_parallel(input_path, num_processes, special_tokens)
    merges = merge_tokens(count, vocab, vocab_size)
    return vocab, merges
    

def to_bytes_tuple(token: str) -> tuple[bytes, ...]:
    b = token.encode("utf-8")
    return tuple(bytes([x]) for x in b)


def _build_split_pat(special_tokens: list[str]) -> re.Pattern | None:
    if not special_tokens:
        return None
    # 防止前缀冲突：长的在前
    special_tokens = sorted(special_tokens, key=len, reverse=True)
    sp = "|".join(re.escape(t) for t in special_tokens)
    return re.compile(sp)

def _init_worker(special_tokens: list[str]) -> None:
    global _SPLIT_PAT, _TOK_PAT
    _SPLIT_PAT = _build_split_pat(special_tokens)
    _TOK_PAT = re.compile(PAT)

def vocab_initialization(special_tokens: list[str]) -> dict[int, bytes]:
    vocab = {}
    for i in range(256):
        vocab[i] = bytes([i])
    for special_token in special_tokens:
        vocab[len(vocab)] = special_token.encode("utf-8")
    return vocab


def pretokenization(text: str, special_tokens: list[str]) -> dict[tuple[bytes, ...], int]:
    split_pat = _build_split_pat(special_tokens)
    tok_pat = re.compile(PAT)

    parts = re.split(split_pat, text) if split_pat else [text]

    cnt = {}
    for part in parts:
        for m in re.finditer(tok_pat, part):
            word = m.group(0)
            key = to_bytes_tuple(word)
            cnt[key] = cnt.get(key, 0) + 1
    return cnt

def _worker(args: tuple[str, int, int]) -> dict[tuple[bytes, ...], int]:
    input_path, start, end = args
    with open(input_path, "rb") as f:
        f.seek(start)
        chunk_bytes = f.read(end - start)
    chunk = chunk_bytes.decode("utf-8", errors="ignore")

    assert _TOK_PAT is not None
    parts = re.split(_SPLIT_PAT, chunk) if _SPLIT_PAT else [chunk]

    cnt = {}
    for part in parts:
        for m in _TOK_PAT.finditer(part):
            word = m.group(0)
            key = to_bytes_tuple(word)
            cnt[key] = cnt.get(key, 0) + 1
    return cnt

def pretokenization_parallel(input_path: str, num_processes: int, special_tokens: list[str]) -> dict[tuple[bytes, ...], int]:
    # 1) 主进程算 chunk 边界（避免把 special token 切断）
    with open(input_path, "rb") as f:
        boundaries = find_chunk_boundaries(f, num_processes, special_tokens[0].encode("utf-8"))

    tasks = [(input_path, boundaries[i], boundaries[i + 1]) for i in range(len(boundaries) - 1)]

    # 2) 并行处理
    ctx = mp.get_context("spawn")  # macOS/Windows 推荐
    with ctx.Pool(processes=num_processes, initializer=_init_worker, initargs=(special_tokens,)) as pool:
        partials = pool.map(_worker, tasks)

    # 3) 汇总
    total = {}
    for part in partials:
        for k, v in part.items():
            total[k] = total.get(k, 0) + v
    return total

def merge_tokens(count: dict[tuple[bytes], int], vocab: dict[int, bytes],vocab_size: int) -> list[tuple[bytes, bytes]]:
    current_vocab_size = len(vocab)
    merges = []
    while current_vocab_size < vocab_size:
        pair_counts = defaultdict(int)
        for token,cnt in count.items():
            for i in range(len(token) - 1):
                pair = (token[i], token[i+1])
                pair_counts[pair] += cnt
        if not pair_counts:
            break
        most_common_pair = max(pair_counts.items(), key=lambda x: (x[1], x[0]))[0]
        #update vocab
        a,b = most_common_pair
        new_token = a + b
        vocab[current_vocab_size] = new_token
        current_vocab_size += 1

        #update count dict
        changes = []
        for token,cnt in count.items():
            indices = [i for i in range(len(token) - 1) if token[i:i+2] == most_common_pair]
            if indices:
                new_pre_token = []
                i = 0
                while i < len(token):
                    if i not in indices:
                        new_pre_token.append(token[i])
                        i += 1
                    else:
                        new_pre_token.append(new_token)
                        i += 2
                new_pre_token = tuple(new_pre_token)
                changes.append((token, new_pre_token,cnt))
        for token,new_pre_token,cnt in changes:
            count[new_pre_token] = count.get(new_pre_token, 0) + cnt
            del count[token]
        merges.append(most_common_pair)
    return merges


class Tokenizer():
    """
    given a vocabulary and a list of merges, encodes
    text into integer IDs and decodes integer IDs into text
    """
    def __init__(self, vocab, merges, special_tokens=None):
        """
        Construct a tokenizer from a given vocabulary, list of merges, 
        and (optionally) a list of special tokens. This function should accept
        the following parameters:

        vocab: dict[int, bytes]
        merges: list[tuple[bytes, bytes]]
        special_tokens: list[str] | None = None
        """
        self.vocab = vocab
        self.merges = merges
        self.bpe_ranks = dict(zip(merges,range(len(merges))))

        self.token2index = {v:k for k,v in self.vocab.items()}
        
        self.special_tokens = special_tokens or []
        if special_tokens is not None:
            for st in special_tokens:
                b = st.encode("utf-8")
                if b not in self.token2index:
                    self.vocab[len(self.vocab)] =b
                    self.token2index[b] = len(self.vocab)-1
        sorted_special_tokens = sorted(self.special_tokens, key=len, reverse=True)
        self.pattern = "|".join(map(re.escape, sorted_special_tokens))
        self.tok_pat = re.compile(PAT)


    @classmethod
    def from_files(cls, vocab_filepath, merges_filepath, special_tokens=None):
        """        
        method that constructs and return a Tokenizer from a serialized vocabulary and list of merges
        (in the same format that your BPE training code output) and (optionally) a list of special
        tokens. This method should accept the following additional parameters:

        vocab_filepath: str
        merges_filepath: str
        special_tokens: list[str] | None = None
        """
        with open(vocab_filepath, "rb") as f:
            vocab = pickle.load(f)
        with open(merges_filepath, "rb") as f:
            merges = pickle.load(f)
        return cls(vocab, merges, special_tokens=special_tokens)

    def encode(self, text: str) -> list[int]: 
        """Encode an input text into a sequence of token IDs."""
        res = []

        pattern = self.pattern
        parts = re.split(f"({pattern})", text) if pattern else [text]

        for part in parts:
            if part in self.special_tokens:
                res.append(self.token2index[part.encode("utf-8")])
            else:
                res.extend(self.encode_pretoken(part))
        return res
    
    def _apply_merge(self, byte_tuple:tuple[bytes]) -> list[int]:
        word = list(byte_tuple)
        pairs = set((word[i],word[i+1]) for i in range(len(word) - 1))
        while True:
            if len(word) <= 1:
                break
            bigrams = min(pairs, key = lambda x: self.bpe_ranks.get(x,float('inf')))
            if bigrams not in self.bpe_ranks:
                break
            a,b = bigrams
            indices = [j for j in range(len(word) - 1) if word[j:j+2] == [a,b]]
            indices = set(indices)
            if indices:
                new_word = []
                j = 0
                while j < len(word):
                    if j not in indices:
                        new_word.append(word[j])
                        j += 1
                    else:
                        new_word.append(a+b)
                        j += 2
                word = new_word
                pairs = set((word[i],word[i+1]) for i in range(len(word) - 1))
        #collect result
        res = [self.token2index[t] for t in word]
        return res

    def encode_pretoken(self, part:str) -> list[int]:
        tok_pat = self.tok_pat
        res = []

        for m in re.finditer(tok_pat, part):
            word = m.group(0)
            token = to_bytes_tuple(word)
            res.extend(self._apply_merge(token))
        return res

    
    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        """ 
        Given an iterable of strings (e.g., a Python file handle), 
        return a generator that lazily yields token IDs. 
        This is required for memory-eﬀicient tokenization 
        of large files that we cannot directly load into memory.
        """
        for text in iterable:
            for tid in self.encode(text):
                yield tid

    
    def decode(self, ids: list[int]) -> str:
        """
        Decode a sequence of token IDs into text.
        """
        bs = b"".join(self.vocab[i] for i in ids)
        return bs.decode("utf-8", errors = "replace")
