import argparse
import copy
import torch
from torch.utils.data import Dataset
import torch.nn.functional as F
import wandb
from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM, 
    Trainer, 
    TrainingArguments, 
    TrainerCallback,
    EarlyStoppingCallback,
)
from datasets import load_dataset, Dataset as HFDataset
from post.evaluate import evaluate_gsm8k


IGNORE_TOKEN_ID = -100


def preprocess(examples, tokenizer, max_len=512):
    input_ids, labels = [], []

    for q, a in zip(examples["question"], examples["answer"]):
        prompt = f"""Solve the following problem step by step.
Problem:
{q}

Solution:
"""
        target = a

        prompt_ids = tokenizer(prompt).input_ids
        target_ids = tokenizer(target, add_special_tokens=False).input_ids

        ids = prompt_ids + target_ids
        labs = [IGNORE_TOKEN_ID] * len(prompt_ids) + target_ids

        # truncate
        ids = ids[:max_len]
        labs = labs[:max_len]

        # pad
        pad_len = max_len - len(ids)
        ids += [tokenizer.pad_token_id] * pad_len
        labs += [IGNORE_TOKEN_ID] * pad_len

        input_ids.append(ids)
        labels.append(labs)

    input_ids = torch.tensor(input_ids)
    labels = torch.tensor(labels)
    attention_mask = input_ids.ne(tokenizer.pad_token_id)

    return {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": attention_mask,
    }


# =========================
# Dataset
# =========================
def get_gsm8k_dataset(tokenizer, max_len, synthetic=0, eval_len=200, seed=42):
    if synthetic % 1 == 0:
        synthetic = int(synthetic)
    if synthetic == 0:
        raw = load_dataset("openai/gsm8k", "main", split="train")
    else:
        raw = HFDataset.load_from_disk(
            f"post/gens/datasets/generated_gsm8k_r{synthetic}/full"
        )
        # shuffle original and synthetic examples
        raw = raw.shuffle(seed=seed)
    raw_train = raw.select(range(0, len(raw) - eval_len))
    raw_val = raw.select(range(len(raw) - eval_len, len(raw)))
    raw_test = load_dataset("openai/gsm8k", "main", split="test")

    # use map instead of manual tensors
    def preprocess_fn(examples):
        return preprocess(examples, tokenizer, max_len)

    train_dataset = raw_train.map(preprocess_fn, batched=True)
    train_dataset.set_format(type="torch", columns=["input_ids", "labels", "attention_mask"])
    val_dataset = raw_val.map(preprocess_fn, batched=True)
    val_dataset.set_format(type="torch", columns=["input_ids", "labels", "attention_mask"])

    return raw_test, train_dataset, val_dataset, raw_val 


#class GSM8KDataset(HFDataset):
#    def __init__(self, split, tokenizer, max_len, synthetic=0, eval_len=200):
#        if split == "test":
#            raw = load_dataset("openai/gsm8k", "main", split="test")
#        else:
#            if synthetic == 0:
#                raw = load_dataset("openai/gsm8k", "main", split="train")
#            else:
#                raw = HFDataset.load_from_disk(f"post/gens/datasets/generated_gsm8k_r{synthetic}/full")
#            if split == "val":
#                raw = raw.select(range(len(raw) - eval_len, len(raw)))
#            elif split == "train":
#                raw = raw.select(range(0, len(raw) - eval_len))
#            else:
#                raise Exception(f"split {split} not supported!")
#
#        data = preprocess(raw, tokenizer, max_len)
#
#        self.input_ids = data["input_ids"]
#        self.labels = data["labels"]
#        self.attention_mask = data["attention_mask"]
#
#    def __len__(self):
#        return len(self.input_ids)
#
#    def __getitem__(self, i):
#        return {
#            "input_ids": self.input_ids[i],
#            "labels": self.labels[i],
#            "attention_mask": self.attention_mask[i],
#        }


# =========================
# Training
# =========================
class RegularizedTrainer(Trainer):
    def __init__(self, base_params, lambda_reg=1e-4, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.base_params = base_params
        self.lambda_reg = lambda_reg

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        outputs = model(**inputs)
        loss = outputs.loss

        reg_loss = 0.0
        for name, param in model.named_parameters():
            if param.requires_grad:
                base_param = self.base_params[name].to(param.device)
                reg_loss += torch.sum((param - base_param) ** 2)

        loss = loss + self.lambda_reg * reg_loss

        return (loss, outputs) if return_outputs else loss
    

class KLRegularizedTrainer(Trainer):
    def __init__(self, base_model, kl_lambda=0.1, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.base_model = base_model
        self.kl_lambda = kl_lambda

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        outputs = model(**inputs)
        loss = outputs.loss  # standard CE loss

        with torch.no_grad():
            base_outputs = self.base_model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
            )

        # logits: (B, T, V)
        logits = outputs.logits
        base_logits = base_outputs.logits

        # convert to distributions
        log_probs = F.log_softmax(logits, dim=-1)
        base_probs = F.softmax(base_logits, dim=-1)

        # KL divergence (token-wise)
        kl = F.kl_div(
            log_probs,
            base_probs,
            reduction="none"
        ).sum(-1)  # sum over vocab

        # mask padding + prompt tokens (same as labels)
        mask = inputs["labels"].ne(-100)

        kl = (kl * mask).sum() / mask.sum()

        loss = loss + self.kl_lambda * kl

        return (loss, outputs) if return_outputs else loss
    
    
class GSM8KEvalCallback(TrainerCallback):
    def __init__(self, eval_fn, tokenizer, dataset, test_dataset, max_samples, log=""):
        self.eval_fn = eval_fn
        self.tokenizer = tokenizer
        self.trainer = None
        self.dataset = dataset
        self.test_dataset = test_dataset
        self.max_samples = max_samples
        self.log = log
    
    #def on_init_end(self, args, state, control, **kwargs):
    #    self.trainer = kwargs.get("trainer")

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        model = kwargs.get("model")
        model.eval()
        with torch.no_grad():
            eval_accs = self.eval_fn(model, self.tokenizer, self.dataset, self.max_samples, log=self.log)
            test_accs = self.eval_fn(model, self.tokenizer, self.test_dataset, self.max_samples, log=self.log)

        wandb.log({"eval_gsm8k_accuracy": eval_accs[1]})
        metrics["eval_gsm8k_accuracy"] = eval_accs[1]
        wandb.log({"test_gsm8k_accuracy": test_accs[1]})
        metrics["test_gsm8k_accuracy"] = test_accs[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--b', type=int, default=1)
    parser.add_argument('--r', type=float, default=0, help="Original gsm8k if 0, otherwise synthetic with r percent original data.")
    parser.add_argument('--lr', type=float, default=4e-5)
    parser.add_argument('--ep', type=int, default=2)
    parser.add_argument('--reg', type=str, default='', help="Regularize loss using KL ('kl') or L2 ('l2').")
    args = parser.parse_args()

    model_name = f"meta-llama/Llama-3.2-{args.b}B" #"EleutherAI/pythia-1b" #"TinyLlama/TinyLlama_v1.1" #"Qwen/Qwen3-0.6B-Base"
    project_name = f"llama_3-2_{args.b}B_r{args.r}"
    wandb.init(project=project_name)

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
        padding_side="right",
    )
    tokenizer.pad_token_id = tokenizer.eos_token_id     # check this

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        #force_download=True,
    )

    #model = copy.deepcopy(base_model)

    #train_dataset = GSM8KDataset(
    #    split="train",
    #    tokenizer=tokenizer,
    #    max_len=512,
    #    synthetic = args.r,
    #)
#
    #eval_dataset = GSM8KDataset(
    #    split="val",
    #    tokenizer=tokenizer,
    #    max_len=512,
    #    synthetic = args.r,
    #)

    lr = args.lr
    bs = 4 # batch size
    ga = 8 # grad accum
    ep = args.ep
    
    wd = 0.01 # weight decay
    ls = 0.02 # label smoothing
    wu = 0.1 # warmup ratio
    min_lr_ratio = 0.1
    save_name = f"llama-3.2-{args.b}b_r{args.r}_lr{lr}_bs{bs}_ga{ga}_ep{ep}_wd{wd}_ls{ls}"

    training_args = TrainingArguments(
        output_dir=f"./out/checkpoints/{save_name}",
        logging_dir="./logs",
        per_device_train_batch_size=bs,
        gradient_accumulation_steps=ga,
        num_train_epochs=ep,
        learning_rate=lr,
        warmup_ratio=wu,
        lr_scheduler_type="cosine_with_min_lr",
        lr_scheduler_kwargs={"min_lr": min_lr_ratio * lr},
        max_grad_norm=0.8,
        weight_decay=wd,
        label_smoothing_factor=ls,

        logging_strategy="steps",
        logging_steps=10,
        save_steps=100, #500
        save_total_limit=2,
        bf16=True,
        report_to="wandb",
        run_name=f"r{args.r}_lr{lr}_bs{bs}_ga{ga}_ep{ep}_wd{wd}_{args.reg}_ls{ls}",

        eval_strategy="steps",
        eval_steps=50, # 50

        load_best_model_at_end=True,
        metric_for_best_model="eval_gsm8k_accuracy",
        greater_is_better=True,
    )

    #print("Train size:", len(train_dataset))
    #print("Eval size:", len(eval_dataset))

    #if args.reg == "kl":
    #    base_model.eval()
    #    for p in base_model.parameters():
    #        p.requires_grad = False
    #    base_model = base_model.to("cuda").to(torch.bfloat16)
    #    
    #    reg=0.04
    #    training_args.kl_lambda = reg
#
    #    trainer = KLRegularizedTrainer(
    #        model=model,
    #        base_model=base_model,
    #        kl_lambda=reg,
    #        args=training_args,
    #        train_dataset=train_dataset,
    #        eval_dataset=eval_dataset,
    #        callbacks=[
    #            GSM8KEvalCallback(evaluate_gsm8k, tokenizer, load_dataset("openai/gsm8k", "main", split="train")),
    #            #EarlyStoppingCallback(early_stopping_patience=3),
    #        ],
    #    )
    reg = ''
    test_dataset, train_dataset, val_dataset, raw_val = get_gsm8k_dataset(tokenizer, max_len=512, synthetic=args.r)

    if args.reg == "l2":
        # freeze a copy of initial params
        base_params = {
            name: param.detach().clone()
            for name, param in base_model.named_parameters()
        }

        base_params = {k: v.cpu() for k, v in base_params.items()}

        reg = 1e-4
        training_args.kl_lambda = reg

        trainer = RegularizedTrainer(
            model=model,
            base_params=base_params,
            lambda_reg=reg,  # tune this
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            callbacks=[
                GSM8KEvalCallback(evaluate_gsm8k, tokenizer, raw_val, test_dataset, max_samples=200, log=f"post/val/{save_name}.txt"),
                #EarlyStoppingCallback(early_stopping_patience=3),
            ],
        )
    else:
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            callbacks=[
                GSM8KEvalCallback(evaluate_gsm8k, tokenizer, raw_val, test_dataset, max_samples=200),
                #EarlyStoppingCallback(early_stopping_patience=3),
            ],
        )

    wandb.config.update({
        "dataset": "original" if args.r==0 else f"synthetic_r{args.r}"
    }, allow_val_change=True)

    trainer.train()
    trainer.save_model(f"./out/{save_name}")


if __name__ == "__main__":
    main()
