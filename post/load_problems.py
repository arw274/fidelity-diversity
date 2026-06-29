from datasets import Dataset, concatenate_datasets, load_dataset
import numpy as np
import os, argparse
from post.utils import solution_is_valid

parser = argparse.ArgumentParser()
parser.add_argument('--ratio', type=float, default=100, help='The percentage of original data to use.')
args = parser.parse_args()

r = args.ratio
base_path = f"post/gens/datasets/generated_gsm8k_r{r}"

dataset = load_dataset("openai/gsm8k", "main", split="train")
SHOTS = 3

total = len(dataset) - SHOTS    # exclude problems used in prompt
seed_dataset = dataset.select(range(SHOTS, SHOTS + int(total * r // 100)))

shard_paths = [
    os.path.join(base_path, "shards", d)
    for d in os.listdir(base_path + "/shards/")
]

datasets = [Dataset.load_from_disk(p) for p in shard_paths]

full_dataset = concatenate_datasets(datasets).shuffle(seed=42)
full_dataset.save_to_disk(base_path + f"/full")

data = ""
invalid_data = ""
valid_data = ""
invalid = 0
for i, ex in enumerate(full_dataset):
    data += f"\nquestion {i}: " + ex['question']
    data += f"\nanswer {i}: " + ex['answer']
    data += f"\nseed {i}: " + ex['seed']
    data += "\n"

    if solution_is_valid(ex['answer']):
        valid_data += f"\nquestion {i - invalid}: " + ex['question']
        valid_data += f"\nanswer {i - invalid}: " + ex['answer']
        valid_data += f"\nseed {i - invalid}: " + ex['seed']
        valid_data += "\n"
    else:
        invalid_data += f"\nquestion {invalid}: " + ex['question']
        invalid_data += f"\nanswer {invalid}: " + ex['answer']
        invalid_data += f"\nseed {invalid}: " + ex['seed']
        invalid_data += "\n"
        invalid += 1

with open(base_path + f"/loaded.txt", 'w') as f:
    f.write(data)
with open(base_path + "/invalid.txt", 'w') as f:
    f.write(invalid_data)
with open(base_path + "/valid.txt", 'w') as f:
    f.write(valid_data)

print(f"invalid = {invalid}/{len(full_dataset)}")

skipped = np.load(base_path + f"/skipped.npy", allow_pickle=True).item()
with open(base_path + f"/skipped.txt", 'w') as f:
    f.write(f"Total skipped = {sum(skipped.values())}\n\n")
with open(base_path + f"/skipped.txt", 'a') as f:
    for k, v in skipped.items():
        if skipped[k] > 0:
            f.write(f"seed {k} (skipped {v}): {seed_dataset[k]['question']}\n\n")