import re, os, argparse
import torch
from torch.utils.data import DataLoader
from datasets import load_dataset
from datasets import Dataset as HFDataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm
from post.utils import extract_solution, extract_answer, remove_brackets
from collections import defaultdict

LOG_EVERY = 100
    

# -----------------------------------------
# Evaluate accuracy on test or val split
# -----------------------------------------
def evaluate_gsm8k(
    model, 
    tokenizer, 
    dataset,
    max_samples=None, 
    log="",
    batch_size=8, 
    context=0, 
    ks=[],
    max_new_tokens=256, 
):
    in_context_prompt = ""
    
    if max_samples is None:
        eval_dataset = dataset.select(range(context, len(dataset)))
        in_context_examples = dataset.select(range(0, context))
    else:   # use last max_samples examples in dataset for eval
        eval_dataset = dataset.select(range(len(dataset) - max_samples + context, len(dataset)))
        in_context_examples = dataset.select(range(len(dataset) - max_samples, len(dataset) - max_samples + context))
    
    if context > 0:
        for ex in in_context_examples:
            in_context_prompt += f"""Solve the following problem step by step.
Problem:
{ex['question']}

Solution:
{remove_brackets(ex['answer'])}

    """

    model.eval()
    old_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    correct = defaultdict(int)
    total = 0


    loader = DataLoader(eval_dataset, batch_size=batch_size)

    for batch in tqdm(loader):
        questions = batch['question']
        answers = batch['answer']
        
        prompts = [
            in_context_prompt + f"""Solve the following problem step by step.
Problem:
{q}

Solution:
"""
            for q in questions
        ]
        #answers = [ex["answer"] for ex in batch]

        for p in prompts:
            if not p.strip():
                print("EMPTY PROMPT DETECTED")
                print(repr(p))
                raise ValueError("Empty prompt")

        inputs = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
#            truncation=True,
        ).to(model.device)

        if inputs["input_ids"].shape[1] == 0:
            print("TOKENIZER RETURNED EMPTY!")
            print(prompts)
            raise ValueError("Empty tokenization")
        
        if ks:
            max_k = max(ks)

            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.9,
                    num_return_sequences=max_k,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            
            decoded_full = tokenizer.batch_decode(outputs, skip_special_tokens=True)
            expanded_prompts = [
                p for p in prompts for _ in range(max_k)
            ]
            decoded = [
                full[len(inp):]
                for full, inp in zip(decoded_full, expanded_prompts)
            ]
            grouped_outputs = [
                decoded[i:i+max_k]
                for i in range(0, len(decoded), max_k)
            ]

            for output_group, prompt, gt_raw in zip(grouped_outputs, prompts, answers):
                gt = extract_answer(gt_raw).strip()
                preds = [extract_answer(out).strip() for out in output_group]

                for k in ks:
                    if any(p == gt for p in preds[:k]):
                        correct[k] += 1
                total += 1

                if log and total % LOG_EVERY == 0:
                    with open(log, 'a') as f:
                        for k in ks:
                            f.write(f"\n\nacc[k={k}] (total={total}): {correct[k]/total:.4f}")
                        f.write("\n************ PROMPT: ***************\n" + prompt)
                        f.write("\n************ ANS: ******************\n" + str(preds))
                        f.write("\n************ GT: *******************\n" + gt_raw)

        else:
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            
            decoded_full = tokenizer.batch_decode(outputs, skip_special_tokens=True)
            decoded = [
                full[len(inp):]
                for full, inp in zip(decoded_full, prompts)
            ]

            for out, prompt, gt_raw in zip(decoded, prompts, answers):
                pred = extract_answer(out).strip()
                gt = extract_answer(gt_raw).strip()
                if pred == gt:
                    correct[1] += 1
                total += 1

                if log and total % LOG_EVERY == 0:
                    with open(log, 'a') as f:
                        f.write(f"\n\nacc (total={total}): {correct[1]/total:.4f}")
                        f.write("\n************ PROMPT: ***************\n" + prompt)
                        f.write("\n************ GEN: ******************\n" + out)
                        f.write("\n************ ANS: ******************\n" + pred)
                        f.write("\n************ GT: *******************\n" + gt_raw)



    accs = {k: v / total for k, v in correct.items()}
    for k in accs.keys():
        print(f"GSM8K Accuracy (pass@{k}): {accs[k]:.4f}\n")
    tokenizer.padding_side = old_padding_side
    return accs


# ----------------------------
# Final accuracy
# ----------------------------
if __name__ == "__main__":
    from huggingface_hub import login
    login()

    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default="")
    parser.add_argument('--base', type=str, default="")
    parser.add_argument('--shots', type=int, default=0)
    parser.add_argument('--pass_k', action='store_true', default=False)
    args = parser.parse_args()

    model = args.model #"meta-llama/Llama-3.2-1B" #"out/best_r1_lr2e-05_bs4_ga8_ep3"    # "out/best_r0_lr2e-05_ga6_ep3" "EleutherAI/pythia-2.8b" 
    base =  args.base if args.base else model #"meta-llama/Llama-3.2-1B"    #"Qwen/Qwen3-0.6B-Base" "EleutherAI/pythia-2.8b"
    ks = [1, 3, 5, 8, 10] if args.pass_k else []

    device = "cuda" if torch.cuda.is_available() else "cpu"
    save_path = f"post/eval/{model.split('/')[-1]}{'_pass@k' if args.pass_k else ''}.txt"
    
    # clear log
    with open(save_path, 'w') as f:
        f.write("")

    tokenizer = AutoTokenizer.from_pretrained(
        base, 
        trust_remote_code=True, 
        padding_side="left",
        use_fast=True,
    )
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model, 
        torch_dtype=torch.bfloat16, 
        trust_remote_code=True,
        device_map="auto"
    )
    #model.to(device)

    dataset = load_dataset("openai/gsm8k", "main", split="test")
    accs = evaluate_gsm8k(model, tokenizer, dataset, log=save_path, context=args.shots, ks=ks, max_new_tokens=256)
    with open(save_path, 'a') as f:
        f.write(f"\n\nFinal accs:\n")
        for k in accs.keys():
            f.write(f"pass@{k}: {accs[k]:.4f}\n")
