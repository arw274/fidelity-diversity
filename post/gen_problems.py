import os, argparse
from tqdm import tqdm
import numpy as np
import math

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datasets import Dataset, load_dataset, concatenate_datasets
from openai import OpenAI
from post.utils import extract_answer, solution_is_valid, log, clear_log, remove_brackets


client = OpenAI()
dir_name = "post/gens/datasets/"

parser = argparse.ArgumentParser()
parser.add_argument('--ratio', type=float, default=100, help='The percentage of original data to use.')
parser.add_argument('--scratch', default=False, action='store_true', help='Start generations from scratch.')
args = parser.parse_args()
os.makedirs(dir_name + f"generated_gsm8k_r{args.ratio}/shards", exist_ok=True)
log_path = dir_name+f"generated_gsm8k_r{args.ratio}/log.txt"
if args.scratch: clear_log(log_path)


problem_prefix = """Help the user create a new math dataset by generating problems one at a time. You will be given a reference problem from an existing dataset, from which you should generate a similar problem. 
Be creative with the names and contexts. Each problem you generate should be different. The problem must have a positive integer answer.

Here are some examples of how to complete this task.

Problem: 
Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?

Write another problem similar to this one.
Ryan sold 8 packs of gum in September, and then he sold twice as many packs in October. How many packs did Ryan sell in total during September and October?

Problem: 
Weng earns $12 an hour for babysitting. Yesterday, she just did 50 minutes of babysitting. How much did she earn?

Write another problem similar to this one.
Ali makes $48 an hour as a tutor. On Mondays, she tutors for 45 minutes. How much does she make on Mondays?

Problem: 
Betty is saving money for a new wallet which costs $100. Betty has only half of the money she needs. Her parents decided to give her $15 for that purpose, and her grandparents twice as much as her parents. How much more money does Betty need to buy the wallet?

Write another problem similar to this one.
Andre works at a bike repair shop with Tom and Brady. On Tuesday, there are twenty bikes they need to repair. By noon, Andre has repaired a quarter of them. Tom has repaired three, and Brady has repaired double that. How many remaining bikes do they need to repair in the afternoon?

Here is the problem from the user:
"""
problem_suffix = """

Write another problem similar to this one. Start directly with the problem statement and DO NOT include any phrases such as "Here is a new problem similar to a given one".
After the problem is generated, finish your response right away."""

solution_prefix = """Here are some examples of problems and solutions, followed by a new problem that you need to solve.
Make sure to include each step in your reasoning. You may use either x or * to indicate multiplication, and / for division. 
Write your answer (and only the numeric answer) on a new line beginning with "#### ".


Problem: 
Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?

Solution:
Natalia sold 48/2 = 24 clips in May.
Natalia sold 48+24 = 72 clips altogether in April and May.
#### 72


Problem:
Weng earns $12 an hour for babysitting. Yesterday, she just did 50 minutes of babysitting. How much did she earn?

Solution:
Weng earns 12/60 = $0.2 per minute.
Working 50 minutes, she earned 0.2 x 50 = $10.
#### 10


Problem:
Betty is saving money for a new wallet which costs $100. Betty has only half of the money she needs. Her parents decided to give her $15 for that purpose, and her grandparents twice as much as her parents. How much more money does Betty need to buy the wallet?

Solution:
In the beginning, Betty has only 100 / 2 = $50.
Betty's grandparents gave her 15 * 2 = $30.
This means Betty needs 100 - 50 - 30 - 15 = $5 more.
#### 5


Problem:
"""
solution_suffix = """

Solution:
"""

fix_prefix = """Help the user fix a math problem to have positive integer solutions by changing the numbers involved.
Make sure to leave the rest of the problem and solution unchanged. Here are some examples of how to complete this task.


Problem: Six coworkers go out for lunch and order the following items: 6 slices of pizza at $2 each; 3 bowls of salad at $3.50 each; 6 bottles of juice at $1.25 each; and 2 plates of pasta at $4.75 each. If they split the total bill evenly, how much does each coworker need to pay?

Solution: Pizza costs 6 x $2 = $12.  
Salad costs 3 x $3.50 = $10.50.  
Juice costs 6 x $1.25 = $7.50.  
Pasta costs 2 x $4.75 = $9.50.  

Total bill is $12 + $10.50 + $7.50 + $9.50 = $39.50.  
Split among 6 coworkers: $39.50 / 6 = $6.5833..., which rounds to $6.58.

#### 6.58

Fixed Problem: Six coworkers go out for lunch and order the following items: 6 slices of pizza at $2 each; 3 bowls of salad at $3.50 each; 6 bottles of juice at $0.75 each; and 2 plates of pasta at $4.50 each. If they split the total bill evenly, how much does each coworker need to pay?

Fixed Solution: Pizza costs 6 x $2 = $12.  
Salad costs 3 x $3.50 = $10.50.  
Juice costs 6 x $0.75 = $4.50.  
Pasta costs 2 x $4.50 = $9.  

Total bill is $12 + $10.50 + $4.50 + $9 = $36.  
Split among 6 coworkers: $36 / 6 = $6.

#### 6


Problem: In a zoo, 16 parrots are sharing 15 bowls of seeds. 7 bowls each have 13 scoops, where each scoop contains 11 seeds. The other bowls each contain 8 scoops, and each scoop has 15 seeds. If the total seeds are divided equally among all the parrots, how many seeds does each parrot get?

Solution: 7 bowls have 13 * 11 = 143 seeds each, so they have 7 * 143 = 1001 seeds total.  
The other 15-7=8 bowls have 8 * 15 = 120 seeds each, so they have 8 * 120 = 960 seeds total.  
Altogether there are 1001 + 960 = 1961 seeds.  
Dividing equally among 16 parrots gives 1961 / 16 = 122.5625 seeds per parrot.

#### 122.5625


Fixed Problem: In a zoo, 16 parrots are sharing 15 bowls of seeds. 7 bowls each have 9 scoops, where each scoop contains 16 seeds. The other bowls each contain 8 scoops, and each scoop has 15 seeds. If the total seeds are divided equally among all the parrots, how many seeds does each parrot get?

Fixed Solution: 7 bowls have 9 * 16 = 144 seeds each, so they have 7 * 144 = 1008 seeds total.  
The other 15-7=8 bowls have 8 * 15 = 120 seeds each, so they have 8 * 120 = 960 seeds total.  
Altogether there are 1008 + 960 = 1968 seeds.  
Dividing equally among 16 parrots gives 1968 / 16 = 123 seeds per parrot.

#### 123


Here is the problem and solution from the user:

Problem: """

fix_suffix = """

"""


dataset = load_dataset("openai/gsm8k", "main", split="train")
SHOTS = 3

total = len(dataset) - SHOTS    # exclude problems used in prompt
seed_dataset = dataset.select(range(SHOTS, SHOTS + int(total * args.ratio // 100)))
n = 1 if args.ratio == 100 else math.ceil((100 - args.ratio)/args.ratio)

print("Seed problems:", len(seed_dataset))
print("Synthetic problems:", n * len(seed_dataset))

# optionally generate solutions by majority vote; return none if no majority reached
def gen_solution(gen_problem, model="gpt-5.2", votes=1):
    answers = defaultdict(int)

    for i in range(votes):
        solution = client.responses.create(
                model=model,
                reasoning={"effort": "high"},
                text={"verbosity": "medium"},
                input=solution_prefix + gen_problem + solution_suffix,
            ).output_text
        
        if votes == 1: 
            return solution
        
        answer = extract_answer(solution)
        answers[answer] += 1
        if answers[answer] >= votes//2:
            return solution
    return None
    

def gen_example(seed, log_path=log_path):
    gen_sol = None
    #counter = 0
    
    #while not solution_is_valid(gen_sol) and counter < 3:
    #    if counter > 0:
    #        message = f"""
#Regeneration {counter} for:
#    seed: {seed['question']}
#    previous gen: {gen_prob}
#    previous sol: {gen_sol if gen_sol is not None else 'None'}
#"""
    #        log(message, log_path)

    gen_prob = client.responses.create(
        model="gpt-4.1",
    #    reasoning={"effort": "medium"},
    #    text={"verbosity": "medium"},
        temperature=1.5,
        input=problem_prefix + seed["question"] + problem_suffix,
    ).output_text
    
    gen_sol = gen_solution(gen_prob)
    #counter += 1

    if gen_sol is not None and solution_is_valid(gen_sol):
        return {
            "question": gen_prob,
            "answer": gen_sol,
            "seed": seed["question"]
        }
    # if solution isn't positive integer, fix it
    return fix_example(gen_prob, gen_sol, seed["question"])


def fix_example(prob, sol, seed_q, model="gpt-5.4", log_path=log_path):
    text = client.responses.create(
            model=model,
            reasoning={"effort": "high"},
            text={"verbosity": "medium"},
            input=fix_prefix + prob + "\n\nSolution: " + sol + fix_suffix,
        ).output_text
    
    block = text.split("Fixed Problem:")[1]
    problem, solution = block.split("Fixed Solution:")[0].strip(), block.split("Fixed Solution:")[1].strip()
    message = f"""
Fixing... 
    seed: {seed_q}
    old problem: {prob}
    old solution: {sol}
    -> new problem: {problem}
    -> new solution: {solution}
"""
    log(message, log_path)
    
    if solution_is_valid(solution):
        return {
            "question": problem,
            "answer": solution,
            "seed": seed_q
        }
    return None

todo = defaultdict(lambda: n)
if args.scratch:
    buffer = [{
        "question": ex["question"], 
        "answer": remove_brackets(ex["answer"]),
        "seed": "original"} for ex in seed_dataset] if args.ratio != 100 else []
    
    shard_path = dir_name + f"generated_gsm8k_r{args.ratio}/seed"
    seed_dataset.save_to_disk(shard_path)
    total_written = 0
    print(f"Saved seed problems to disk, current total = {total_written}")
    
else:
    buffer = []
    todo = np.load(dir_name + f"generated_gsm8k_r{args.ratio}/skipped.npy", allow_pickle=True).item()
    print("Loaded skipped.npy!")
    total_written = n * len(seed_dataset) - sum(todo.values()) if args.ratio == 100 else (n+1) * len(seed_dataset) - sum(todo.values())
    print("total_written =", total_written)

start_written = total_written

skipped = defaultdict(int)
pbar = tqdm(total=sum(todo.values()))
future_to_id = {}
WRITE_EVERY = 500 

with ThreadPoolExecutor(max_workers=20) as executor:
    for i, seed in enumerate(seed_dataset):
        if i in todo or args.scratch:  
            for _ in range(todo[i]):
                task_id = i
                future = executor.submit(gen_example, seed)
                future_to_id[future] = task_id


    for future in as_completed(future_to_id):
        task_id = future_to_id[future]

        try:
            result = future.result()
            if result is None:  # generation failed
                skipped[task_id] += 1
            else:
                buffer.append(result)
        except Exception as e:
            print(f"Seed {task_id} failed:", e)
            skipped[task_id] += 1
            continue
        
        # periodic flush
        if len(buffer) >= WRITE_EVERY:
            ds = Dataset.from_list(buffer)
            shard_path = dir_name + f"generated_gsm8k_r{args.ratio}/shards/{total_written}:{total_written + len(buffer)}"
            ds.save_to_disk(shard_path)

            total_written += len(buffer)
            print(f"Flushed problems to disk, current total = {total_written}")
            buffer = []

        pbar.set_postfix(skipped=sum(skipped.values()), buffer=len(buffer))
        pbar.update(1)

    if buffer:
        ds = Dataset.from_list(buffer)
        shard_path = dir_name + f"generated_gsm8k_r{args.ratio}/shards/{total_written}:{total_written + len(buffer)}"
        ds.save_to_disk(shard_path)

        total_written += len(buffer)
        print(f"Flushed leftover problems to disk, current total = {total_written}")
        buffer = []

    np.save(dir_name + f"generated_gsm8k_r{args.ratio}/skipped", np.array(skipped))

    print("Total expected:", sum(todo.values()))
    print("Total generated:", total_written - start_written)  
    print("Total skipped:", sum(skipped.values()))
    
    
    

