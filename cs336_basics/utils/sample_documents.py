# sample_tinystories_docs.py

from __future__ import annotations

import random
from typing import Iterator, List

INPUT_PATH = "data/TinyStoriesV2-GPT4-train.txt"
OUTPUT_PATH = "data/processed_data/tinystories_sample10.txt"

SPECIAL_TOKENS = ["<|endoftext|>"]   # 只用第一个作为文档分隔符
N_DOCS = 10
SEED = 42
INCLUDE_SEP = True


def iter_docs(path: str, sep: str, include_sep: bool = True) -> Iterator[str]:
    buf = ""
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            buf += line
            while sep in buf:
                left, _, rest = buf.partition(sep)
                doc = left + (sep if include_sep else "")
                yield doc
                buf = rest
    if buf:
        yield buf


def reservoir_sample_docs(path: str, sep: str, k: int, seed: int, include_sep: bool = True) -> List[str]:
    rng = random.Random(seed)
    reservoir: List[str] = []
    i = 0

    for doc in iter_docs(path, sep, include_sep=include_sep):
        i += 1
        if len(reservoir) < k:
            reservoir.append(doc)
        else:
            j = rng.randrange(i)
            if j < k:
                reservoir[j] = doc

    return reservoir


def main() -> None:
    sep = SPECIAL_TOKENS[0]  # 关键：只用第一个 special token 当作分隔符
    docs = reservoir_sample_docs(INPUT_PATH, sep, N_DOCS, SEED, include_sep=INCLUDE_SEP)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as out:
        for doc in docs:
            out.write(doc)
            if not doc.endswith("\n"):
                out.write("\n")

    print(f"sampled_docs: {len(docs)}")
    print(f"saved_to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
