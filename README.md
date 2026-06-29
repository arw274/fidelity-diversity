# Fidelity-Diversity Metrics

Evaluate text quality using a fidelity/diversity decomposition of the Wasserstein-1 distance between discrete mixing measures fitted to sentence embeddings.

## Overview

Given a **reference corpus** and a **test corpus**, the pipeline:

1. Embeds both corpora into a shared embedding space (E5-small by default)
2. Fits a discrete measure (via k-means, GMM, or empirical distribution) to each
3. Computes a decomposition of the W1 distance between them:

```
W1(test, ref) = fidelity_term + diversity_term
```

**Fidelity** measures how close test atoms are to their nearest reference counterpart (higher → test distribution is closer to reference). **Diversity** measures the spread of the test measure relative to the reference (higher → test covers more of the reference). Both are reported as scores in [0, 1], where 1 is best.

## Usage

All experiments from the paper are driven by YAML configs in `experiments/configs/`:

```bash
# Fit reference distribution and compute metrics
python -m experiments.main --cfg paloma_wiki/paloma_wiki_random0

# Reuse a previously fitted reference distribution
python -m experiments.main --cfg paloma_wiki/paloma_wiki_random1 \
    --ref_cfg paloma_wiki/paloma_wiki_random0

# Use exact OT (POT emd2) instead of Sinkhorn approximation
python -m experiments.main --cfg <cfg> --exact_ot
```

### Standalone CLI

Compare any two corpora directly without a config file:

```bash
python metrics.py \
    --ref path/to/reference.npz \
    --test path/to/test.npz \
    --input_type embeddings \
    --quantization kmeans \
    --k 100

# From raw text (embeds on the fly)
python metrics.py \
    --ref reference.txt \
    --test test.txt \
    --quantization gmm \
    --k 50 \
    --bootstrap
```


## Architecture

**`MixingMeasure`** (`mixing_measure.py`) — data structure wrapping a discrete measure: `centers`, `weights`, and optional `covariances`. The `name` field controls the distance type used in metric computation (`"gmm"` uses Gaussian cost, otherwise use Euclidean between atoms only).

**`metrics.py`**
- `compute_pairwise_distances` — cost matrix between two sets of atoms; for GMMs computes `sqrt(||μ1 − μ2||_2^2 + z|σ1^2 − σ1^2|)` where `σ^2 Id_z` is covariance of the gaussian atom
- `compute_projection_P_H(G, H)` — nearest-neighbour projection of mixing measure G onto H's support
- `compute_unscaled_fidelity_and_diversity(G, H)` — main decomposition
- `compute_all_metrics(G, H)` — returns dict with unscaled and scaled fidelity/diversity

**`experiments/main.py`** — config-driven pipeline: load and embed data, fit quantization, save `.npz` mixing measures, write `metrics_fixed_{partition}.txt` results.

**`experiments/wiki_pr_comparison.py`** — 4-way comparison of our W1 fidelity/diversity against P&R across E5-small and GPT-2-large embeddings on the Wikipedia experiment (Figure 5 from paper).

