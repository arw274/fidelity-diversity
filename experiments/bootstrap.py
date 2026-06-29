import numpy as np

from mixing_measure import MixingMeasure
from metrics import compute_all_metrics
from quantize import quantize


def bootstrap_metrics(test_emb, ref_mm, quantization, k, n_bootstrap=1000,
                      blur=0.001, exact=True, seed=42):
    """
    Bootstrap confidence intervals for fidelity/diversity by resampling test embeddings.

    The reference quantization is fixed; the test measure is re-quantized on each resample.

    Returns:
        fidelities:  (n_bootstrap,) array of scaled fidelity values
        diversities: (n_bootstrap,) array of scaled diversity values
    """
    rng = np.random.default_rng(seed)
    n_test = len(test_emb)
    fidelities, diversities = [], []
    for i in range(n_bootstrap):
        idx = rng.integers(0, n_test, n_test)
        test_mm_b = quantize(test_emb[idx], quantization, k)
        m = compute_all_metrics(test_mm_b, ref_mm, blur=blur, exact=exact)
        fidelities.append(m["scaled_fidelity"])
        diversities.append(m["scaled_diversity"])
        if (i + 1) % 100 == 0:
            print(f"  bootstrap {i+1}/{n_bootstrap}")
    return np.array(fidelities), np.array(diversities)
