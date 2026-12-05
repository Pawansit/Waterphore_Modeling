"""Figures (paper Figures 3C, 4, S1, S11 analogues).

Uses matplotlib's object-oriented API (no pyplot), so importing or calling this
module never changes the global backend -- safe in notebooks and headless runs.
Every function saves a PNG and returns its path.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
import matplotlib.patches as mpatches

MODEL_COLORS = {
    "Waterphore":     "#8B0000",  # dark red  (paper)
    "IBP-N3":         "#006400",  # dark green
    "IBP-Telaprevir": "#800080",  # purple
    "IBP-Boceprevir": "#00CED1",  # cyan
    "IBP-GRL2420":    "#90EE90",  # light green
    "IBP-TG0203770":  "#4169E1",  # blue
}

# Feature labels as produced by ensemble.map_fragments_to_water_clusters.
FEATURE_COLORS = {"HBA": "red", "HBD": "blue", "HYD": "gold", "RING": "green",
                  "AMBIGUOUS": "purple", "UNMAPPED": "grey"}


def _save(fig, out_path) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    return out_path


def plot_ef_bar(ef_data: dict, out_path, title_suffix: str = "") -> Path:
    """Figure 4A analogue - enrichment-factor bar chart."""
    fracs = ["EF@1%", "EF@5%", "EF@10%"]
    models = list(ef_data.keys())
    x = np.arange(len(fracs))
    width = 0.13
    fig = Figure(figsize=(10, 5))
    ax = fig.subplots()
    for i, model in enumerate(models):
        ax.bar(x + i * width, ef_data[model], width, color=MODEL_COLORS.get(model, "gray"),
               label=model, edgecolor="black", linewidth=0.6)
    ax.set_xticks(x + width * (len(models) - 1) / 2)
    ax.set_xticklabels(fracs, fontsize=12)
    ax.set_ylabel("Enrichment Factor (EF)", fontsize=12)
    ax.set_title("Enrichment Factors for Waterphore vs. IBP Models" + title_suffix, fontsize=11)
    ax.axhline(1.0, color="black", linestyle="--", linewidth=0.8, label="Random")
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    return _save(fig, out_path)


def plot_ahr_bar(ahr_data: dict, out_path, title_suffix: str = "") -> Path:
    """Figure 4B analogue - active-hit-rate bar chart."""
    models = list(ahr_data.keys())
    vals = [ahr_data[m] for m in models]
    fig = Figure(figsize=(8, 5))
    ax = fig.subplots()
    bars = ax.bar(models, vals, color=[MODEL_COLORS.get(m, "gray") for m in models],
                  edgecolor="black", linewidth=0.6)
    ax.set_ylabel("Active Hit Rate (AHR)", fontsize=12)
    ax.set_title("Active Hit Rates for Waterphore vs. IBP Models" + title_suffix, fontsize=11)
    ax.set_ylim(0, 1.0)
    ax.tick_params(axis="x", labelrotation=25, labelsize=9)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                f"{val:.0%}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    return _save(fig, out_path)


def plot_roc_curves(roc_data: dict, out_path, title_suffix: str = "") -> Path:
    """Figure 4C analogue. ``roc_data``: model -> (fpr, tpr, auc)."""
    fig = Figure(figsize=(7, 6))
    ax = fig.subplots()
    for model, (fpr, tpr, roc_auc) in roc_data.items():
        ax.plot(fpr, tpr, color=MODEL_COLORS.get(model, "gray"),
                lw=2.5 if model == "Waterphore" else 1.2,
                linestyle="-" if model == "Waterphore" else "--",
                label=f"{model} (AUC={roc_auc:.2f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="Random (AUC=0.50)")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curves for Waterphore vs. IBP Models" + title_suffix, fontsize=11)
    ax.legend(fontsize=8, loc="lower right")
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.02])
    fig.tight_layout()
    return _save(fig, out_path)


def plot_water_clusters(cluster_info: dict, out_path):
    """3D scatter of retained water-cluster centres, coloured by mapped feature.

    Returns the output path, or None when there are no clusters to draw.
    """
    if not cluster_info:
        return None
    fig = Figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection="3d")
    for cid, info in cluster_info.items():
        c = info["center"]
        col = FEATURE_COLORS.get(str(info.get("feature", "UNMAPPED")).upper(), "grey")
        r = max(0.5, info["radius"])
        ax.scatter(*c, s=r * 80, c=col, alpha=0.75, edgecolors="black", linewidths=0.5)
        ax.text(c[0], c[1], c[2] + 0.5, f"C{cid}", fontsize=7)
    ax.legend(handles=[mpatches.Patch(color=v, label=k) for k, v in FEATURE_COLORS.items()],
              fontsize=8, loc="upper left")
    ax.set_xlabel("X (Å)"); ax.set_ylabel("Y (Å)"); ax.set_zlabel("Z (Å)")
    ax.set_title("Waterphore: Displaceable Water Cluster Centers\n"
                 "(coloured by fragment-derived pharmacophore feature)", fontsize=11)
    fig.tight_layout()
    return _save(fig, out_path)


def pharmstring_figure(pharmstring_df, title: str = "PharmString feature availability"):
    """Figure for a binary table with structures/ligands as rows and features as columns.

    Features run down the y-axis and structures along the x-axis (so the matrix is transposed).
    """
    mat = pharmstring_df.T.values.astype(float)
    fig = Figure(figsize=(max(8, len(pharmstring_df) * 0.35), max(3, 0.4 * len(pharmstring_df.columns) + 1.5)))
    ax = fig.subplots()
    im = ax.imshow(mat, aspect="auto", cmap="Blues", vmin=0, vmax=1)
    ax.set_yticks(range(len(pharmstring_df.columns)))
    ax.set_yticklabels(pharmstring_df.columns, fontsize=8)
    ax.set_xticks(range(len(pharmstring_df)))
    ax.set_xticklabels(pharmstring_df.index, rotation=45, ha="right", fontsize=7)
    ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.02)
    fig.tight_layout()
    return fig


def plot_pharmstring_heatmap(pharmstring_df, out_path, title: str = "PharmString feature availability"):
    """Binary feature heatmap (Figure 3C analogue). Rows of the table = structures, columns = features."""
    if pharmstring_df.empty:
        return None
    return _save(pharmstring_figure(pharmstring_df, title), out_path)


def plot_butina_clusters(clusters: dict, out_path, title_suffix: str = "") -> Path:
    """Cluster-size distribution (Figure S11 analogue)."""
    sizes = sorted([len(v) for v in clusters.values()], reverse=True)
    singletons = sum(1 for s in sizes if s == 1)
    multi = [s for s in sizes if s > 1]
    fig = Figure(figsize=(12, 5))
    axes = fig.subplots(1, 2)
    axes[0].bar(range(1, len(sizes) + 1), sizes,
                color=["steelblue" if s > 1 else "lightgray" for s in sizes],
                edgecolor="black", linewidth=0.4)
    axes[0].set_xlabel("Cluster rank", fontsize=11)
    axes[0].set_ylabel("Number of compounds", fontsize=11)
    axes[0].set_title(f"Butina Cluster Size Distribution\n({len(clusters)} clusters, "
                      f"{singletons} singletons)", fontsize=11)
    if sizes:
        axes[1].pie([max(sum(multi), 0), singletons],
                    labels=[f"Multi-member clusters ({sum(multi)} cpds)", f"Singletons ({singletons})"],
                    colors=["steelblue", "lightgray"], autopct="%1.0f%%", startangle=140,
                    textprops={"fontsize": 10})
    axes[1].set_title("Scaffold Diversity of Hits", fontsize=11)
    fig.suptitle("Chemical Scaffold Clustering" + title_suffix, fontsize=12)
    fig.tight_layout()
    return _save(fig, out_path)


def plot_mw_distribution(frag_mws, inhib_mws, out_path, cutoff: float = 300.0,
                         title_suffix: str = "") -> Path:
    """Fragment vs inhibitor molecular-weight histogram with the cut-off line."""
    fig = Figure(figsize=(8, 5))
    ax = fig.subplots()
    bins = np.linspace(0, 1000, 50)
    ax.hist(frag_mws, bins=bins, color="steelblue", alpha=0.7, label=f"Fragment-bound (<= {cutoff:.0f} Da)")
    ax.hist(inhib_mws, bins=bins, color="tomato", alpha=0.7, label=f"Inhibitor-bound (> {cutoff:.0f} Da)")
    ax.axvline(cutoff, color="black", linestyle="--", linewidth=1.5, label=f"{cutoff:.0f} Da cutoff")
    ax.set_xlabel("Molecular Weight (Da)", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.set_title("MW Distribution: Fragment vs. Inhibitor Classification" + title_suffix, fontsize=11)
    ax.legend(fontsize=9)
    fig.tight_layout()
    return _save(fig, out_path)
