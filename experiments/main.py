import numpy as np
import yaml
import argparse
import os, logging
import contextlib
from collections import defaultdict

from sklearn.mixture import GaussianMixture
from sklearn.mixture._gaussian_mixture import _compute_precision_cholesky

from mixing_measure import MixingMeasure
from experiments.dataloader import load_samples, embed_texts
from metrics import compute_all_metrics
from quantize import fit_kmeans, fit_gmm, fit_fps, fit_hdbscan, fit_empirical


def fit_metrics(test_mm, ref_mm, partition, save_path, test_k=None, ref_k=None, ics=[], blur=None, exact=False):
    print(f"\ncomputing metrics for ref and {partition}...")
    logging.info(f"computing metrics for ref and {partition}...")
    all_metrics = compute_all_metrics(test_mm, ref_mm, blur, exact=exact)
    print("Fidelity:", all_metrics['fidelity'])
    print("Diversity:", all_metrics['diversity'])

    os.makedirs(save_path, exist_ok=True)
    with open(save_path + f"/metrics_{partition}.txt", 'a') as f:
        f.write(f"Metrics for ref and {partition}:")
        f.write(f"\nFidelity: {all_metrics['fidelity']}\n")
        f.write(f"Diversity: {all_metrics['diversity']}\n")
        f.write(f"Scaling factor: {all_metrics['scaling_factor']}\n")
        if test_k is not None:
            f.write(f"best k for test was {test_k}\n")
        if ref_k is not None:
            f.write(f"best k for ref was {ref_k}\n")
        if ics:
            f.write(f"ics: {ics}\n")
        if exact:
            f.write(f"exact_ot=True\n")
        elif blur is not None:
            f.write(f"blur={blur}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--cfg', type=str, required=True)
    parser.add_argument('--ref_cfg', type=str, default=None,
                        help='Reuse ref quantization from a previous run.')
    parser.add_argument('--sinkhorn', action='store_true',
                        help='Use Sinkhorn approximation instead of exact OT (POT emd2).')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()

    np.random.seed(args.seed)

    cfg_path = os.path.join("experiments", "configs", args.cfg + ".yaml")
    print("cfg =", args.cfg)

    save_path = os.path.join("results", "experiments", args.cfg + ("_sinkhorn" if args.sinkhorn else ""))
    os.makedirs(save_path, exist_ok=True)

    logging.basicConfig(
        filename=save_path + '/log.log',
        level=logging.DEBUG,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )

    if args.ref_cfg is not None:
        ref_path = os.path.join("results", "experiments", args.ref_cfg, "ref")

    with open(cfg_path, "r") as f:
        cfg = yaml.safe_load(f)

    data_cfg, model_cfg = cfg["data"], cfg["model"]
    method = model_cfg.get('quantization', 'empirical')
    use_ic = model_cfg.get("ic", "bic")
    blur = model_cfg.get("blur", 0.001)  # Sinkhorn regularization (ignored when exact OT is used)
    use_sinkhorn = args.sinkhorn or model_cfg.get('sinkhorn', False)

    # build partition list
    if data_cfg["test_subsets"] == "range" or "swap" in data_cfg:
        start_at = data_cfg.get("start_at", 0)
        end_at = data_cfg.get("end_at", len(data_cfg["ref_subsets"]))
        if "swap" in data_cfg:
            partitions = ["ref"] + [f"test_{i}" for i in range(start_at, end_at + 1)]
        else:
            partitions = ["ref"] + [f"test_{i+1}" for i in range(start_at, end_at)]
    elif data_cfg["test_subsets"] == "disjoint":
        i, n = 1, [0]
        while i + n[-1] <= len(data_cfg["ref_subsets"]):
            n.append(i + n[-1])
            i += 1
        partitions = ["ref"] + [f"test_{n[idx]}:{i}" for idx, i in enumerate(n[1:])]
    else:
        partitions = ["ref", "test"]

    mm = defaultdict(dict)

    print("partitions:", partitions)
    for partition in partitions:
        print(f"\nfitting partition {partition}...")
        logging.info(f"fitting partition {partition}...")
        partition_path = os.path.join(save_path, partition)
        os.makedirs(partition_path, exist_ok=True)

        p = "ref" if partition == "ref" else "test"
        ks = model_cfg.get("ref_ks", model_cfg.get("ks", [])) if p == "ref" else model_cfg.get("ks", [])

        # --- load cached ref quantization from a previous run ---
        if args.ref_cfg is not None and p == "ref":
            for k in ks:
                cache = os.path.join(ref_path, f"mm_{k}.npz")
                mm_data = np.load(cache, allow_pickle=True)
                mm["ref"][k] = MixingMeasure(
                    centers=mm_data["centers"], covariances=mm_data["covariances"],
                    weights=mm_data["weights"], name=str(mm_data["name"]),
                )
            continue

        # --- resolve subset list for this partition ---
        if p == "test" and (isinstance(data_cfg["test_subsets"], str) or "swap" in data_cfg):
            ids = partition[5:].split(":")
            hi = int(ids[-1])
            lo = 0 if len(ids) < 2 else int(ids[0])
            if "swap" in data_cfg:
                subsets = data_cfg["test_subsets"][lo:hi] + data_cfg["ref_subsets"][hi:]
            else:
                subsets = data_cfg["ref_subsets"][lo:hi]
        else:
            subsets = data_cfg.get(f"{partition}_subsets")

        embedding_model = data_cfg.get("embedding", "intfloat/e5-small")
        samples, cache_prefix = load_samples(
            dataset_name=data_cfg[f"{p}_name"],
            split=data_cfg.get(f"{p}_split", "train"),
            subsets=subsets,
            questions_only=data_cfg.get("questions_only", False),
            answers_only=data_cfg.get("answers_only", False),
            no_split=data_cfg.get("no_split", False),
            size=data_cfg.get("size"),
        )

        embed_suffix = "" if embedding_model == "intfloat/e5-small" else "_" + embedding_model.split("/")[-1]
        embed_cache = cache_prefix + embed_suffix + ".npz"
        if os.path.exists(embed_cache):
            print(f"  -> found cached embeddings at {embed_cache}")
            embeds = np.load(embed_cache, allow_pickle=True)["embeds"]
        else:
            embeds = embed_texts(
                [s["text"] for s in samples],
                model_name=embedding_model,
                instruction=data_cfg.get("instruction", ""),
            )
            np.savez(embed_cache, embeds=embeds)
            print(f"  -> cached embeddings to {embed_cache}")

        half = data_cfg.get(f"{p}_half", "")
        if half == "top":
            embeds = embeds[: len(embeds) // 2]
        elif half == "bottom":
            embeds = embeds[len(embeds) // 2 :]

        # --- empirical: no quantization loop, use all embeddings directly ---
        if method == "empirical":
            mm_emp = fit_empirical(embeds)
            if partition == "ref":
                mm["ref"]["empirical"] = mm_emp
            else:
                fit_metrics(mm_emp, mm["ref"]["empirical"], partition, save_path,
                            blur=blur, exact=not use_sinkhorn)
            continue

        # --- fit quantization for each k ---
        ics, fitted_mms = [], []
        for k in ks:
            log_path = os.path.join(partition_path, f"k{k}_log.txt")
            cache = os.path.join(partition_path, f"mm_{k}.npz")

            if method in ("kmeans", "fps", "hdbscan"):
                if os.path.exists(cache):
                    mm_data = np.load(cache, allow_pickle=True)
                    mm[partition][k] = MixingMeasure(
                        centers=mm_data["centers"], weights=mm_data["weights"],
                        name=str(mm_data["name"]),
                    )
                else:
                    if method == "fps":
                        mm[partition][k] = fit_fps(embeds, k)
                    elif method == "hdbscan":
                        mm[partition][k] = fit_hdbscan(embeds, min_cluster_size=k)
                    else:
                        mm[partition][k] = fit_kmeans(embeds, k, log_path=log_path)
                    mm[partition][k].save(cache)
                    if partition != "ref":
                        fit_metrics(mm[partition][k], mm["ref"][k], partition, save_path,
                                    test_k=k, ref_k=k, blur=blur, exact=not use_sinkhorn)

            elif method == "gmm":
                if os.path.exists(cache):
                    mm_data = np.load(cache, allow_pickle=True)
                    mm[partition][k] = MixingMeasure(
                        centers=mm_data["centers"], covariances=mm_data["covariances"],
                        weights=mm_data["weights"], name="gmm",
                    )
                    # reconstruct sklearn object to evaluate IC on cached fit
                    gmm_obj = GaussianMixture(n_components=k, covariance_type='spherical')
                    gmm_obj.means_ = mm_data["centers"]
                    gmm_obj.covariances_ = mm_data["covariances"]
                    gmm_obj.weights_ = mm_data["weights"]
                    gmm_obj.precisions_cholesky_ = _compute_precision_cholesky(
                        mm_data["covariances"], 'spherical'
                    )
                    gmm_obj.converged_ = True
                    gmm_obj.n_iter_ = 1
                    ic_val = gmm_obj.bic(embeds) if use_ic == "bic" else gmm_obj.aic(embeds)
                else:
                    fitted_gmm = GaussianMixture(
                        n_components=k, covariance_type='spherical', reg_covar=1e-4,
                        max_iter=200, n_init=1, init_params='kmeans',
                        random_state=42, verbose=2, verbose_interval=10, tol=1e-4,
                    )
                    with open(log_path, "w") as lf:
                        with contextlib.redirect_stdout(lf):
                            fitted_gmm.fit(embeds.astype(np.float64))
                    ic_val = fitted_gmm.bic(embeds) if use_ic == "bic" else fitted_gmm.aic(embeds)
                    mm[partition][k] = MixingMeasure(
                        centers=fitted_gmm.means_, covariances=fitted_gmm.covariances_,
                        weights=fitted_gmm.weights_, name="gmm",
                    )
                    mm[partition][k].save(cache)

                ics.append(ic_val)
                fitted_mms.append(mm[partition][k])

        # GMM: select best k by IC and save
        if method == "gmm" and ics:
            best_idx = int(np.argmin(ics))
            best_k = ks[best_idx]
            print(f"best k for {partition}: {best_k}  {use_ic}s: {ics}")
            mm[partition] = fitted_mms[best_idx]
            mm[partition].save(os.path.join(partition_path, "best_mm.npz"))
            if partition != "ref":
                fit_metrics(mm[partition], mm["ref"], partition, save_path, blur=blur, exact=not use_sinkhorn)
