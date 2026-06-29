import numpy as np
from typing import Tuple
import warnings

import ot
import torch
from geomloss import SamplesLoss

from mixing_measure import MixingMeasure

warnings.filterwarnings('ignore')


def compute_pairwise_distances(mu1, sigma1, mu2, sigma2, is_gmm=False):
    mean_term = np.sum((mu1[:, None] - mu2[None, :])**2, axis=2)
    if not is_gmm:
        return np.sqrt(mean_term)

    # GMM: Euclidean distance over (mean, covariance) parameter space.
    # Spherical covariances are stored as 1-D vectors of length K.
    iso1 = (sigma1.ndim == 1)
    iso2 = (sigma2.ndim == 1)
    if iso1:
        sigma1 = sigma1[:, None]
    if iso2:
        sigma2 = sigma2[:, None]
    diff = sigma1[:, None, :] - sigma2[None, :, :]
    sigma_term = np.sqrt(np.sum(diff**2, axis=2))
    if iso1 and iso2:
        sigma_term *= mu1.shape[1]
    return np.sqrt(mean_term + sigma_term)


def wasserstein_1_discrete(mu1, sigma1, weights1, mu2, sigma2, weights2,
                           mm_type='gmm', blur=0.05, exact=False):
    if mm_type == 'embeds' and not exact:
        loss = SamplesLoss(loss="sinkhorn", p=1, debias=True, blur=blur, backend="tensorized")
        X = torch.tensor(mu1, dtype=torch.float32).cuda()
        Y = torch.tensor(mu2, dtype=torch.float32).cuda()
        a = torch.tensor(weights1, dtype=torch.float32).cuda()
        b = torch.tensor(weights2, dtype=torch.float32).cuda()
        return loss(a, X, b, Y).item()
    else:
        cost_matrix = compute_pairwise_distances(mu1, sigma1, mu2, sigma2, mm_type == 'gmm')
        weights1 = weights1 / np.sum(weights1)
        weights2 = weights2 / np.sum(weights2)
        return ot.emd2(weights1, weights2, cost_matrix)


def compute_projection_P_H(G: MixingMeasure, H: MixingMeasure) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Compute the projection P_H(G): nearest-neighbour assignment of G's atoms onto H's support."""
    g_centers, g_sigma, g_weights = G.get_atoms()
    h_centers, h_sigma, h_weights = H.get_atoms()

    projected_weights = np.zeros(len(h_centers))
    total_distance = 0

    if G.name == "embeds":
        for i, g_center in enumerate(g_centers):
            distances = np.linalg.norm(h_centers - g_center, axis=1)
            nearest_index = np.argmin(distances)
            projected_weights[nearest_index] += g_weights[i]
            total_distance += g_weights[i] * np.min(distances)
    else:
        distances = compute_pairwise_distances(g_centers, g_sigma, h_centers, h_sigma,
                                               is_gmm=G.name == 'gmm')
        nearest_indices = np.argmin(distances, axis=1)
        nearest_distances = np.min(distances, axis=1)
        total_distance = np.dot(g_weights, nearest_distances)
        for i, nn_idx in enumerate(nearest_indices):
            projected_weights[nn_idx] += g_weights[i]

    return h_centers, h_sigma, projected_weights, total_distance


def compute_unscaled_fidelity_and_diversity(G: MixingMeasure, H: MixingMeasure,
                                            blur=0.001, exact=False) -> Tuple[float, float]:
    """Decompose W1(G, H) = fidelity + diversity."""
    g_centers, g_sigma, g_weights = G.get_atoms()
    h_centers, h_sigma, h_weights = H.get_atoms()

    _, _, _, fidelity = compute_projection_P_H(G, H)

    direct_w1 = wasserstein_1_discrete(
        g_centers, g_sigma, g_weights, h_centers, h_sigma, h_weights,
        G.name, blur, exact=exact,
    )
    diversity = direct_w1 - fidelity
    return fidelity, diversity


def compute_scaling_factor(H: MixingMeasure) -> float:
    """Compute S2: expected pairwise distance under H."""
    h_centers, h_sigma, h_weights = H.get_atoms()

    if H.name == "embeds":
        s2 = 0.0
        for i in range(len(h_centers)):
            d = np.linalg.norm(h_centers[i+1:] - h_centers[i], axis=1)
            s2 += 2 * np.sum(h_weights[i] * h_weights[i+1:] * d)
    else:
        cost_matrix = compute_pairwise_distances(h_centers, h_sigma, h_centers, h_sigma,
                                                 is_gmm=H.name == 'gmm')
        s2 = np.sum((h_weights[:, None] * h_weights[None, :]) * cost_matrix)

    return s2


def compute_all_metrics(G: MixingMeasure, H: MixingMeasure, blur=0.001, exact=False) -> dict:
    """
    Compute fidelity/diversity decomposition of W1(G, H).

    G is the test measure, H is the reference measure.
    """
    unscaled_fidelity, unscaled_diversity = compute_unscaled_fidelity_and_diversity(G, H, blur, exact=exact)
    s2 = compute_scaling_factor(H)

    sf = unscaled_fidelity / s2 if s2 > 0 else 0
    sd = unscaled_diversity / s2 if s2 > 0 else 0
    return {
        'unscaled_fidelity':  unscaled_fidelity,
        'unscaled_diversity': unscaled_diversity,
        'scaling_factor':     s2,
        'scaled_fidelity':    sf,
        'scaled_diversity':   sd,
        'fidelity':           np.exp(-sf),
        'diversity':          np.exp(-sd),
    }


# ---------------------------------------------------------------------------
# Standalone entry point
# ---------------------------------------------------------------------------

def _load_embeddings(path):
    """Load embeddings from a .npy or .npz file."""
    if path.endswith(".npy"):
        return np.load(path)
    data = np.load(path, allow_pickle=True)
    key = "embeds" if "embeds" in data else list(data.keys())[0]
    return data[key]


def _load_texts_and_embed(path, embedding_model):
    """Read one text sample per line and embed with the given model."""
    with open(path) as f:
        texts = [line.strip() for line in f if line.strip()]
    print(f"Embedding {len(texts)} samples from {path} with {embedding_model}...")
    from experiments.dataloader import embed_texts
    return embed_texts(texts, model_name=embedding_model)


if __name__ == "__main__":
    import argparse
    from quantize import quantize

    parser = argparse.ArgumentParser(
        description="Compute fidelity-diversity metrics between two corpora."
    )
    parser.add_argument("--ref", required=True,
                        help="Reference corpus: text file (one sample/line) or .npy/.npz embeddings.")
    parser.add_argument("--test", required=True,
                        help="Test corpus: text file (one sample/line) or .npy/.npz embeddings.")
    parser.add_argument("--input_type", default="text", choices=["text", "embeddings"],
                        help="Whether inputs are raw text (default) or pre-computed embeddings.")
    parser.add_argument("--quantization", default="kmeans",
                        choices=["kmeans", "gmm", "fps", "hdbscan", "empirical"],
                        help="Quantization method (default: kmeans).")
    parser.add_argument("--k", type=int, default=100,
                        help="Number of quantization atoms, or min_cluster_size for hdbscan (default: 100).")
    parser.add_argument("--sinkhorn", action="store_true",
                        help="Use Sinkhorn approximation instead of exact OT (POT emd2).")
    parser.add_argument("--blur", type=float, default=0.001,
                        help="Sinkhorn blur/regularization parameter (default: 0.001).")
    parser.add_argument("--bootstrap", action="store_true",
                        help="Compute 95%% bootstrap confidence intervals.")
    parser.add_argument("--n_bootstrap", type=int, default=1000,
                        help="Number of bootstrap resamples (default: 1000).")
    parser.add_argument("--embedding_model", default="intfloat/e5-small",
                        help="HuggingFace model for embedding text input (default: intfloat/e5-small).")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    np.random.seed(args.seed)

    if args.input_type == "embeddings":
        ref_emb = _load_embeddings(args.ref)
        test_emb = _load_embeddings(args.test)
    else:
        ref_emb = _load_texts_and_embed(args.ref, args.embedding_model)
        test_emb = _load_texts_and_embed(args.test, args.embedding_model)

    print(f"ref:  {ref_emb.shape}  test: {test_emb.shape}")
    print(f"quantization: {args.quantization}  k: {args.k}")

    ref_mm = quantize(ref_emb, args.quantization, args.k)
    test_mm = quantize(test_emb, args.quantization, args.k)

    exact = not args.sinkhorn
    blur = args.blur

    if args.bootstrap:
        from experiments.bootstrap import bootstrap_metrics
        fidelities, diversities = bootstrap_metrics(
            test_emb, ref_mm, args.quantization, args.k,
            n_bootstrap=args.n_bootstrap, blur=blur, exact=exact, seed=args.seed,
        )
        print(f"\nFidelity:  {fidelities.mean():.4f}  95% CI [{np.percentile(fidelities, 2.5):.4f}, {np.percentile(fidelities, 97.5):.4f}]")
        print(f"Diversity: {diversities.mean():.4f}  95% CI [{np.percentile(diversities, 2.5):.4f}, {np.percentile(diversities, 97.5):.4f}]")
    else:
        m = compute_all_metrics(test_mm, ref_mm, blur=blur, exact=exact)
        print(f"\nUnscaled fidelity:   {m['unscaled_fidelity']:.6f}")
        print(f"Unscaled diversity:  {m['unscaled_diversity']:.6f}")
        print(f"Fidelity:            {m['fidelity']:.6f}")
        print(f"Diversity:           {m['diversity']:.6f}")
