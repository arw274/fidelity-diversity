"""
Plot wiki_pr_comparison results: 8 individual panel PNGs
(4 metrics × 2 embedding types: E5, GPT-2).

All 8 panels share the same y-axis window size so trends are visually comparable.
Output: results/QD_charts/wiki_pr_comparison_panel_{metric}_{emb}.png
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

SEEDS = [1, 7, 8, 9, 10]
K_VALUES = list(range(1, 11))
RESULTS_DIR = "results/experiments"
OUT_DIR = "results/QD_charts"

sns.set_theme(style="whitegrid", font_scale=1.5)
palette = sns.color_palette("deep", len(SEEDS))

PANELS = [
    ("Fidelity",  "fidelity_e5_gmm",   "fidelity_e5_gmm"),
    ("Fidelity",  "fidelity_gpt2_gmm", "fidelity_gpt2_gmm"),
    ("Diversity", "diversity_e5_gmm",  "diversity_e5_gmm"),
    ("Diversity", "diversity_gpt2_gmm","diversity_gpt2_gmm"),
    ("Precision", "precision_e5",      "precision_e5"),
    ("Precision", "precision_gpt2",    "precision_gpt2"),
    ("Recall",    "recall_e5",         "recall_e5"),
    ("Recall",    "recall_gpt2",       "recall_gpt2"),
]


def read_result(seed, k):
    path = f"{RESULTS_DIR}/wiki_pr_comparison_random{seed}/k{k}.txt"
    if not os.path.exists(path):
        return None
    data = {}
    with open(path) as f:
        for line in f:
            if "=" in line:
                key, val = line.strip().split("=", 1)
                try:
                    data[key] = float(val)
                except ValueError:
                    pass
    return data


all_data = {seed: {k: read_result(seed, k) for k in K_VALUES} for seed in SEEDS}

# Collect per-panel values
panel_vals = []
for _, key, _ in PANELS:
    vals = [
        all_data[seed][k][key]
        for seed in SEEDS
        for k in K_VALUES
        if all_data[seed][k] and key in all_data[seed][k]
    ]
    panel_vals.append(vals)

# Two shared windows: fidelity+diversity vs precision+recall
w1_window = max(max(v) - min(v) for v in panel_vals[:4]) * 1.1   # indices 0-3
pr_window = max(max(v) - min(v) for v in panel_vals[4:]) * 1.1   # indices 4-7
windows = [w1_window] * 4 + [pr_window] * 4

os.makedirs(OUT_DIR, exist_ok=True)

for (ylabel, key, suffix), vals, window in zip(PANELS, panel_vals, windows):
    fig, ax = plt.subplots(figsize=(5.15, 4.14))
    mid = (min(vals) + max(vals)) / 2

    for i, seed in enumerate(SEEDS):
        xs, ys = [], []
        for k in K_VALUES:
            d = all_data[seed][k]
            if d and key in d:
                xs.append(k)
                ys.append(d[key])
        ax.plot(xs, ys, color=palette[i], linewidth=2,
                marker="o", markersize=9)

    ax.set_ylim(mid - window / 2, mid + window / 2)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("")
    ax.set_title("")
    ax.set_xticks(K_VALUES)

    out = os.path.join(OUT_DIR, f"wiki_pr_comparison_panel_{suffix}.png")
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved → {out}")
