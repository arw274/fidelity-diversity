"""
4-way comparison on the Wikipedia range experiment.

Conditions:
  1. Our W1 method + E5-small embeddings (spherical GMM quantization)
  2. P&R (PRDC)   + E5-small embeddings
  3. Our W1 method + GPT-2-large embeddings (spherical GMM quantization, L2-normalized)
  4. P&R (PRDC)   + GPT-2-large embeddings (L2-normalized)

Mirrors paloma_wiki_random{seed} range setup:
  ref   = top half of all 10 subsets
  test_k = bottom half of the first k subsets (k = 1..10)

GPT-2 and E5 embeddings for each subdomain are read from the cache
files written by mass_imbalance_wiki.py:
  output/m2d2_wikipedia_unsplit-_{subdomain}.npz        (E5)
  output/m2d2_wikipedia_unsplit-_{subdomain}_gpt2-large.npz  (GPT-2)

Results saved to:
  results/experiments/wiki_pr_comparison_random{seed}/k{k}.txt

Run with:
  python experiments/wiki_pr_comparison.py              # all seeds 0-9
  python experiments/wiki_pr_comparison.py --seeds 0 1 2  # specific seeds
"""

import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import yaml
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import normalize

from pr_llm.PR import compute_PR

from mixing_measure import MixingMeasure
from metrics import compute_all_metrics


HF_BASENAME  = "m2d2_wikipedia_unsplit"
SPLIT        = "test"
N_INIT       = 1
RANDOM_STATE = 0
REF_N_COMPONENTS = 100  # fixed k for ref GMM (all 10 subsets)


# ── helpers ───────────────────────────────────────────────────────────────────

def subdomain_from_path(path):
    """Extract short subdomain name from a full subset path."""
    return (
        os.path.basename(path)
        .replace(".jsonl.gz", "")
        .replace(f"{SPLIT}_", "")
    )


def load_embeds_e5(subdomain):
    npz = f"output/{HF_BASENAME}-_{subdomain}.npz"
    if not os.path.exists(npz):
        raise FileNotFoundError(f"E5 cache not found: {npz}")
    return np.load(npz, allow_pickle=True)["embeds"].astype(np.float32)


def load_embeds_gpt2(subdomain):
    npz = f"output/{HF_BASENAME}-_{subdomain}_gpt2-large.npz"
    if not os.path.exists(npz):
        raise FileNotFoundError(f"GPT-2 cache not found: {npz}")
    return np.load(npz, allow_pickle=True)["embeds"].astype(np.float32)


def load_bic_selected_ks(seed):
    """Read BIC-selected k for each test partition from existing paloma_wiki results.

    Returns a dict mapping num_subsets (1..10) -> best_k.
    Falls back to 10 * num_subsets if a result file is missing.
    """
    ks = {}
    for num_subsets in range(1, 11):
        path = f"results/experiments/paloma_wiki_random{seed}/metrics_test_{num_subsets}.txt"
        best_k = None
        if os.path.exists(path):
            with open(path) as f:
                for line in f:
                    if line.startswith("best k for test was "):
                        best_k = int(line.split("best k for test was ")[1].strip())
        if best_k is None:
            best_k = 10 * num_subsets
            print(f"  [warn] no BIC result for seed={seed} test_{num_subsets}; "
                  f"falling back to {best_k}")
        ks[num_subsets] = best_k
    return ks


def fit_gmm_mm(embeds, k, seed=RANDOM_STATE):
    gmm = GaussianMixture(
        n_components=k, covariance_type="spherical", max_iter=200,
        n_init=N_INIT, random_state=seed,
    )
    gmm.fit(embeds.astype(np.float64))
    return MixingMeasure(centers=gmm.means_, covariances=gmm.covariances_,
                         weights=gmm.weights_, name="gmm")


# ── main ─────────────────────────────────────────────────────────────────────

def run(seed, knn=5):
    cfg_path = f"experiments/configs/paloma_wiki/paloma_wiki_random{seed}.yaml"
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    subsets = cfg["data"]["ref_subsets"]  # 10 subset paths
    subdomains = [subdomain_from_path(s) for s in subsets]
    N = len(subdomains)
    print(f"Seed {seed}: {N} subdomains")

    # Load full-subdomain embeddings (no half-split yet)
    print("Loading E5 embeddings...")
    e5_all   = [load_embeds_e5(sd)   for sd in subdomains]
    print("Loading GPT-2 embeddings...")
    gpt2_all = [load_embeds_gpt2(sd) for sd in subdomains]

    # L2-normalise GPT-2 embeddings (E5 already unit-norm from DataModule)
    gpt2_all = [normalize(e, norm="l2") for e in gpt2_all]

    # Half-split: top = first half (ref), bottom = second half (test pool)
    e5_top   = [e[: len(e) // 2]  for e in e5_all]
    e5_bot   = [e[len(e) // 2 :]  for e in e5_all]
    gpt2_top = [e[: len(e) // 2]  for e in gpt2_all]
    gpt2_bot = [e[len(e) // 2 :]  for e in gpt2_all]

    # Build ref sets (all 10 top halves concatenated)
    ref_e5   = np.concatenate(e5_top,   axis=0)
    ref_gpt2 = np.concatenate(gpt2_top, axis=0)

    print(f"Fitting ref GMM (E5,   n={len(ref_e5)},   k={REF_N_COMPONENTS})...")
    ref_mm_e5   = fit_gmm_mm(ref_e5,   k=REF_N_COMPONENTS, seed=RANDOM_STATE)
    print(f"Fitting ref GMM (GPT-2, n={len(ref_gpt2)}, k={REF_N_COMPONENTS})...")
    ref_mm_gpt2 = fit_gmm_mm(ref_gpt2, k=REF_N_COMPONENTS, seed=RANDOM_STATE)

    # BIC-selected k from existing paloma_wiki_random{seed} results
    # (same test sets: bottom halves of first k subsets).
    # Used for both E5 and GPT-2 — same topical structure, different embedding space.
    bic_ks = load_bic_selected_ks(seed)
    print(f"BIC-selected k per test size: {bic_ks}")

    save_dir = f"results/experiments/wiki_pr_comparison_random{seed}"
    os.makedirs(save_dir, exist_ok=True)

    for k in range(1, N + 1):
        n_components = bic_ks[k]
        print(f"\n  k={k}/{N} (n_components={n_components}) ─────────────────────")

        test_e5   = np.concatenate(e5_bot[:k],   axis=0)
        test_gpt2 = np.concatenate(gpt2_bot[:k], axis=0)

        # ── Condition 1: our method + E5 (spherical GMM) ────────────────────
        print(f"    [1] fitting test GMM E5   (n={len(test_e5)}, k={n_components})...")
        test_mm_e5 = fit_gmm_mm(test_e5, k=n_components, seed=RANDOM_STATE)
        m1 = compute_all_metrics(test_mm_e5, ref_mm_e5)
        q1, d1 = m1["fidelity"], m1["diversity"]

        # ── Condition 2: P&R + E5 ──────────────────────────────────────────
        print(f"    [2] P&R on E5 features...")
        pr2 = compute_PR(
            p_features=ref_e5,
            q_features=test_e5,
            featurize_model_name=None,
            pca=True,
            knn=knn,
            seed=RANDOM_STATE,
            verbose=False,
        )

        # ── Condition 3: our method + GPT-2 (spherical GMM) ────────────────
        print(f"    [3] fitting test GMM GPT-2 (n={len(test_gpt2)}, k={n_components})...")
        test_mm_gpt2 = fit_gmm_mm(test_gpt2, k=n_components, seed=RANDOM_STATE)
        m3 = compute_all_metrics(test_mm_gpt2, ref_mm_gpt2)
        q3, d3 = m3["fidelity"], m3["diversity"]

        # ── Condition 4: P&R + GPT-2 ───────────────────────────────────────
        print(f"    [4] P&R on GPT-2 features...")
        pr4 = compute_PR(
            p_features=ref_gpt2,
            q_features=test_gpt2,
            featurize_model_name=None,
            pca=True,
            knn=knn,
            seed=RANDOM_STATE,
            verbose=False,
        )

        print(f"    cond1 Q={q1:.4f} D={d1:.4f}  "
              f"cond2 P={pr2.iP:.4f} R={pr2.iR:.4f}  "
              f"cond3 Q={q3:.4f} D={d3:.4f}  "
              f"cond4 P={pr4.iP:.4f} R={pr4.iR:.4f}")

        out_path = os.path.join(save_dir, f"k{k}.txt")
        with open(out_path, "w") as f:
            f.write(f"k={k}\n")
            f.write(f"n_ref={len(ref_e5)}\n")
            f.write(f"n_test={len(test_e5)}\n")
            f.write(f"n_components={n_components}\n")
            f.write(f"ref_n_components={REF_N_COMPONENTS}\n")
            f.write(f"knn={knn}\n")
            f.write(f"subdomains_in_test={subdomains[:k]}\n")
            # Condition 1: our method + E5 (spherical GMM)
            f.write(f"fidelity_e5_gmm={q1}\n")
            f.write(f"diversity_e5_gmm={d1}\n")
            # Condition 2: P&R + E5
            f.write(f"precision_e5={pr2.iP}\n")
            f.write(f"recall_e5={pr2.iR}\n")
            f.write(f"density_e5={pr2.D}\n")
            f.write(f"coverage_e5={pr2.C}\n")
            # Condition 3: our method + GPT-2 (spherical GMM)
            f.write(f"fidelity_gpt2_gmm={q3}\n")
            f.write(f"diversity_gpt2_gmm={d3}\n")
            # Condition 4: P&R + GPT-2
            f.write(f"precision_gpt2={pr4.iP}\n")
            f.write(f"recall_gpt2={pr4.iR}\n")
            f.write(f"density_gpt2={pr4.D}\n")
            f.write(f"coverage_gpt2={pr4.C}\n")

        print(f"    → saved {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(10)),
                        help="Seeds to run (default: 0-9)")
    parser.add_argument("--knn", type=int, default=5,
                        help="k for P&R nearest-neighbour radius (default 5)")
    args = parser.parse_args()
    for seed in args.seeds:
        print(f"\n{'='*60}")
        print(f"Seed {seed}")
        print(f"{'='*60}")
        run(seed, knn=args.knn)
