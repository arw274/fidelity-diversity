import os
from tqdm import tqdm
import numpy as np

from collections import defaultdict
from datasets import Dataset, load_dataset, load_from_disk
from post.utils import extract_answer, solution_is_valid, log, clear_log, remove_brackets


r = 100
n = 1
base_path = f"post/gens/datasets/generated_gsm8k_r{r}"


dataset = load_dataset("openai/gsm8k", "main", split="train")
SHOTS = 3

total = len(dataset) - SHOTS    # exclude problems used in prompt
seed_dataset = dataset.select(range(SHOTS, SHOTS + total))
gen_dataset = Dataset.load_from_disk(base_path + "/full")
gen_seeds = gen_dataset["seed"]

print(gen_seeds[0])
print(seed_dataset[0]['question'])

print("Seed problems:", len(seed_dataset))
print("Synthetic problems:", n * len(seed_dataset))


skipped = {}

for i in tqdm(range(len(seed_dataset))):
    skipped[i] = 0 if seed_dataset[i]['question'] in gen_seeds else 1


np.save(base_path + f"/skipped", np.array(skipped))
print("Total skipped:", sum(skipped.values()))
    
    
    

