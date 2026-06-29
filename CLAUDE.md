# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this project does

Research codebase for evaluating text generation fidelity and diversity using Wasserstein distances between Gaussian Mixture Models (GMMs) fitted to sentence embeddings. The core idea: embed a reference corpus and a test corpus (e.g. model-generated text) into a shared embedding space, fit discrete distributions (GMM, k-means, oracle) to each, then compute a fidelity/diversity decomposition of the Wasserstein-1 distance between them.

The decomposition: `W1(test, ref) = fidelity + diversity`, where fidelity measures how close test atoms are to their nearest reference counterpart, and diversity measures the spread of the test measure relative to the reference.

## Commands

There is no build step or test suite. All scripts are run from the repo root with the `diversity` conda environment active.

All datasets (GSM8K, Paloma/M2D2 Wikipedia, S2) go through `experiments.main` with a YAML config:

```bash
# Fit reference distribution and compute metrics
python -m experiments.main --cfg paloma_wiki_random0

# Reuse a previously fitted reference distribution for subsequent runs
python -m experiments.main --cfg paloma_wiki_random0_disjoint --ref_cfg paloma_wiki_random0
python -m experiments.main --cfg generated_gsm8k_r1_ref100_nosplit_kmeans \
    --ref_cfg generated_gsm8k_r0.1_ref100_nosplit_kmeans

# Use exact OT (POT emd2) instead of Sinkhorn approximation
python -m experiments.main --cfg <cfg> --exact_ot

# Plot results after running
python -m experiments.plot_all_wiki_scores        # Paloma Wikipedia
python -m experiments.plot_all_s2_scores          # S2 (scientific papers)
python -m experiments.plot_nosplit_ref100_kmeans_scores  # GSM8K
```

Shell scripts in the root (`wiki_metrics.sh`, `s2_metrics.sh`, `gsm_nosplit_ref100_kmeans.sh`, etc.) batch multiple configs for each dataset.

```bash
# 4-way P&R comparison on Wikipedia (see below for details)
bash wiki_pr_comparison.sh                              # all 10 seeds
bash wiki_pr_comparison.sh 0 1 2                        # specific seeds
python experiments/wiki_pr_comparison.py --seed 0               # single seed
python experiments/plot_wiki_pr_comparison.py                   # plot all seeds
```

## Architecture

### Core abstractions

**`MixingMeasure`** (`mixing_measure.py`) — the central data structure. Wraps a discrete measure: `centers` (atom locations), `weights` (probability masses), optional `covariances`. The `name` field controls behavior in metric computation: `"gmm"` uses Gaussian cost (mean + covariance distance), `"kmeans"`/`"oracle"` use Euclidean cost only, `"embeds"` uses Sinkhorn approximation for large point clouds.

**`metrics.py`** — stateless functions operating on `MixingMeasure` pairs:
- `compute_pairwise_distances` — cost matrix between two sets of atoms
- `compute_projection_P_H(G, H)` — nearest-neighbor projection of G onto H's support
- `compute_unscaled_fidelity_and_diversity(G, H)` — the main decomposition
- `compute_all_metrics(G, H)` — returns dict with unscaled and scaled (by S1/S2) fidelity/diversity

### Pipeline

All experiments go through **`experiments/main.py`**, which is config-driven via YAML files in `experiments/configs/`. It uses `experiments/dataloader.py` (`DataModule`) to embed datasets, fits k-means/GMM/HDBSCAN/FPS quantizations, saves `.npz` mixing measures per partition, and calls `fit_metrics` which writes `metrics_fixed_{partition}.txt`. The `--ref_cfg` flag reuses a previously fitted reference distribution.

Dataset families and their config naming conventions:
- **Paloma M2D2 Wikipedia** — `paloma_wiki_randomN.yaml` / `paloma_wiki_randomN_disjoint.yaml`
- **S2 (scientific papers)** — `paloma_s2_randomN.yaml`
- **GSM8K (math word problems)** — `generated_gsm8k_rRATE_ref100_nosplit_METHOD.yaml`

### Config YAML schema (experiments/configs/)
```yaml
data:
  ref_name: <HuggingFace dataset name>
  test_name: <HuggingFace dataset name>
  ref_subsets: null | [list of subset strings]
  test_subsets: null | "range" | "disjoint"
  no_split: true/false        # treat each sentence as a point vs. whole doc
  size: null | int            # subsample size

model:
  quantization: kmeans | gmm  # fitting method
  ks: [list of k values]      # atoms per distribution; BIC selects best k for GMM
  ic: bic | aic               # model selection criterion (GMM only)
```

### Data flow for `experiments/main.py`
1. `DataModule.get_embeds()` → embeds cached as `.pt` files under the dataset path
2. Fit quantization → save `mm_{k}.npz` under `results/experiments/<cfg>/<partition>/`
3. `fit_metrics(test_mm, ref_mm)` → append to `results/experiments/<cfg>/metrics_fixed_{partition}.txt`
4. Plotting scripts read `metrics_fixed_*.txt` files and produce figures under `results/experiments/<cfg>/`

### Comparison with P&R metrics (Precision & Recall for LLM)

`experiments/wiki_pr_comparison.py` runs a 4-way comparison on the Wikipedia range experiment (same data as `paloma_wiki_randomX`):

| Condition | Method | Embeddings |
|-----------|--------|-----------|
| 1 | Our W1 fidelity/diversity (k-means k=100) | E5-small |
| 2 | P&R precision/recall (PRDC, knn=5) | E5-small |
| 3 | Our W1 fidelity/diversity (k-means k=100) | GPT-2-large |
| 4 | P&R precision/recall (PRDC, knn=5) | GPT-2-large |

- **ref** = top half of all 10 subsets from the chosen seed's config
- **test_k** = bottom half of the first k subsets (k = 1..10)
- E5 and GPT-2 per-subdomain embeddings are read from `output/m2d2_wikipedia_unsplit-_{subdomain}[_gpt2-large].npz` (pre-computed by `mass_imbalance_wiki.py`)
- Results: `results/experiments/wiki_pr_comparison_random{seed}/k{k}.txt`
- Existing GMM condition-1 results are also read from `results/experiments/paloma_wiki_random{seed}/` and recorded as `fidelity_e5_gmm` for reference
- Plot script: `experiments/plot_wiki_pr_comparison.py` → `results/QD_charts/wiki_pr_comparison_*.png`
- The P&R library is at `/home/arw274/pr-4-llm` (installed as `pr_llm` in the `diversity-cuda` env only)
- Must use `diversity-cuda` env (not `diversity`) for any script that imports `pr_llm`

### Subdirectories
- `experiments/models/` — PyTorch `nn.Module` implementations of GMM and MoE used in the older SGD-based fitting (largely superseded by sklearn in `experiments/main.py`)
- `experiments/data/` — dataset loaders and embedding scripts for GSM8K, Wikitext, DeepSeek outputs
- `post/` — fine-tuning and evaluation scripts for downstream math (GSM8K) experiments
- `notebooks/` — statistical simulation notebooks (`notebooks/src/`) for theoretical validation

### Output conventions
- `results/experiments/<cfg>/` — per-config results; each partition gets its own subdirectory with `.npz` mixing measure files and `metrics_fixed_*.txt`
- Embedding caches: `.pt` files named by dataset + embedding model to avoid re-embedding
