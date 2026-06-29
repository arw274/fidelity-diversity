import torch
import os, re
import pickle
import numpy as np

from datasets import load_dataset
from transformers import AutoTokenizer, AutoModel
from huggingface_hub import HfFileSystem

from typing import Dict, List, Tuple


SENTENCE_SPLIT_REGEX = re.compile(
    r'(?<!\w\.\w.)(?<![A-Z][a-z]\.)(?<!\d)[.!?]+(?!\d)\s+'
)
MIN_WORDS = 5


def process_sentences(text, no_split=False):
    if no_split:
        return [text]
    return re.split(SENTENCE_SPLIT_REGEX, text)


def _is_valid(sentence):
    return len(sentence.split()) >= MIN_WORDS


def embed_texts(texts, model_name="intfloat/e5-small", batch_size=32, instruction=""):
    """Embed a list of strings using a HuggingFace sentence encoder."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(model_name)
    enc = AutoModel.from_pretrained(model_name).to(device).eval()
    if instruction:
        texts = [instruction + t for t in texts]
    all_embs = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        ids = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=512)
        ids = {k: v.to(device) for k, v in ids.items()}
        with torch.no_grad():
            reps = enc(**ids).last_hidden_state.mean(dim=1)
            reps = torch.nn.functional.normalize(reps, dim=-1)
        all_embs.append(reps.cpu().numpy())
    return np.concatenate(all_embs, axis=0)


def _paloma_cache_prefix(dataset_name, split, subsets, size):
    base = (
        f"output/{os.path.basename(dataset_name)}"
        f"{'_'+str(size) if size is not None else ''}"
    )
    name = ""
    for dom in (subsets or []):
        name += f"_{dom.split('/')[-1].replace('.jsonl.gz','').replace(f'{split}_','')}"
    if len(name) <= 200:
        return base + name
    truncated = base
    for dom in (subsets or []):
        truncated += f"_{dom.split('/')[-1].replace('.jsonl.gz','').replace(f'{split}_','')[-12:]}"
    return truncated


def _load_paloma(dataset_name, split, subsets, size) -> Tuple[List, str]:
    prefix = _paloma_cache_prefix(dataset_name, split, subsets, size)
    cache_file = prefix + ".pkl"

    if os.path.exists(cache_file):
        with open(cache_file, "rb") as f:
            samples = pickle.load(f)
        print(f"[✓] Loaded {len(samples)} cached samples from {cache_file}")
        return samples, prefix

    fs = HfFileSystem()
    base_dir = f"datasets/{dataset_name}/{split}"
    files = fs.ls(base_dir)
    samples = []

    for dom in subsets:
        batch = []
        full_names = [
            "hf://" + f["name"]
            for f in files
            if f["name"].endswith(".jsonl.gz") and dom in f["name"]
        ]
        for name in full_names:
            ds = load_dataset("json", data_files=name, split="train", streaming=True)
            dom_name = name.split("/")[-1].replace(".jsonl.gz", "").replace(f"{split}_", "")
            sentences = process_sentences(next(iter(ds))["text"])
            valid = [{"text": s, "mode": dom_name} for s in sentences if _is_valid(s)]
            if size is not None:
                per = size // len(subsets)
                if len(valid) < per:
                    raise RuntimeError(
                        f"requested {size} total from {len(subsets)} subsets; "
                        f"{name} only had {len(valid)}"
                    )
                valid = valid[:per]
            batch.extend(valid)
        if batch:
            samples.extend(batch)
            print(f"domain {dom} had {len(batch)} samples.")

    os.makedirs(os.path.dirname(cache_file) or ".", exist_ok=True)
    try:
        with open(cache_file, "wb") as f:
            pickle.dump(samples, f)
        print(f"[→] Cached {len(samples)} sentences to {cache_file}")
    except Exception as e:
        print(e)

    return samples, prefix


def _load_gsm8k(rate, questions_only, answers_only, no_split) -> Tuple[List, str]:
    hf_rate = "r100" if rate == "original" else rate
    ds = load_dataset("arw274/gsm8k-synthetic", hf_rate, split="train")
    if rate == "original":
        ds = ds.filter(lambda ex: ex["seed"] == "original")

    suffix = ""
    if questions_only:
        suffix += "_questions_only"
    if answers_only:
        suffix += "_answers_only"
    if no_split:
        suffix += "_no-split"
    prefix = f"output/gsm8k_{rate}{suffix}"
    os.makedirs("output", exist_ok=True)

    samples = []
    for ex in ds:
        if questions_only:
            sentences = process_sentences(ex["question"], no_split)
        elif answers_only:
            sentences = process_sentences(ex["answer"], no_split)
        else:
            sentences = (
                process_sentences(ex["question"], no_split)
                + process_sentences(ex["answer"], no_split)
            )
        seed_val = ex.get("seed", "original")
        samples.extend(
            {
                "text": s,
                "mode": "original" if seed_val == "original" else "synthetic",
                "seed": seed_val,
            }
            for s in sentences
            if _is_valid(s)
        )
    print(f"Collected {len(samples)} sentences.")
    return samples, prefix


def load_samples(
    dataset_name,
    split="train",
    subsets=None,
    questions_only=False,
    answers_only=False,
    no_split=False,
    size=None,
) -> Tuple[List[Dict], str]:
    """
    Load text samples from HuggingFace with pkl caching.

    Returns (samples, cache_prefix). The cache_prefix encodes the dataset
    identity and is used by the caller to locate or write the embedding cache.
    Half-splitting (top/bottom) is intentionally left to the caller so that
    the full embedding cache is shared across experiments that split differently.
    """
    if dataset_name.startswith("gsm8k_"):
        return _load_gsm8k(dataset_name[6:], questions_only, answers_only, no_split)
    return _load_paloma(dataset_name, split, subsets, size)
