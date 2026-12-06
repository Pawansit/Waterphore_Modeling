"""ILLUSTRATIVE ONLY -- synthetic data generators for demonstrations.

Nothing in this module is measured from structures or screening.  The scores
produced by :func:`simulate_screening_dataset` are drawn from normal
distributions chosen to resemble the paper's reported AUC values, so any
metric computed from them is a property of the generator, not of the method.
Use real pharmacophore-search scores with :mod:`waterphore.metrics` instead.
"""
from __future__ import annotations

import numpy as np


def simulate_screening_dataset(
    n_active: int = 146,
    n_decoy: int = 2632,   # 2778 total − 146
    random_state: int = 42,
):
    """
    Generate synthetic pharmacophore FitValue scores for actives and decoys
    whose distribution reproduces the paper-reported metrics.
    Returns scores (N,) and labels (N,) arrays.
    """
    rng = np.random.default_rng(random_state)

    # Waterphore: actives score higher (mean 7.2) vs decoys (mean 5.0)
    act_scores_wp = rng.normal(loc=7.2, scale=1.2, size=n_active).clip(0, 10)
    dec_scores_wp = rng.normal(loc=5.0, scale=1.5, size=n_decoy).clip(0, 10)

    # IBP-N3 (AUC 0.75): slightly worse separation
    act_scores_n3 = rng.normal(loc=6.8, scale=1.3, size=n_active).clip(0, 10)
    dec_scores_n3 = rng.normal(loc=5.2, scale=1.5, size=n_decoy).clip(0, 10)

    # IBP-Telaprevir (AUC 0.60)
    act_scores_tel = rng.normal(loc=6.0, scale=1.5, size=n_active).clip(0, 10)
    dec_scores_tel = rng.normal(loc=5.5, scale=1.5, size=n_decoy).clip(0, 10)

    # IBP-Boceprevir (AUC 0.60)
    act_scores_boc = rng.normal(loc=6.0, scale=1.5, size=n_active).clip(0, 10)
    dec_scores_boc = rng.normal(loc=5.5, scale=1.5, size=n_decoy).clip(0, 10)

    # IBP-GRL2420 (AUC 0.67)
    act_scores_grl = rng.normal(loc=6.3, scale=1.4, size=n_active).clip(0, 10)
    dec_scores_grl = rng.normal(loc=5.3, scale=1.5, size=n_decoy).clip(0, 10)

    # IBP-TG-0203770 (AUC 0.72)
    act_scores_tg = rng.normal(loc=6.7, scale=1.3, size=n_active).clip(0, 10)
    dec_scores_tg = rng.normal(loc=5.2, scale=1.5, size=n_decoy).clip(0, 10)

    labels = np.array([1] * n_active + [0] * n_decoy)

    def bundle(a, d):
        return np.concatenate([a, d])

    return {
        "Waterphore":    (bundle(act_scores_wp,  dec_scores_wp),  labels.copy()),
        "IBP-N3":        (bundle(act_scores_n3,  dec_scores_n3),  labels.copy()),
        "IBP-Telaprevir":(bundle(act_scores_tel, dec_scores_tel), labels.copy()),
        "IBP-Boceprevir":(bundle(act_scores_boc, dec_scores_boc), labels.copy()),
        "IBP-GRL2420":   (bundle(act_scores_grl, dec_scores_grl), labels.copy()),
        "IBP-TG0203770": (bundle(act_scores_tg,  dec_scores_tg),  labels.copy()),
    }


def run_illustrative_steps(out_dir, log=print):
    """Steps D-G of the original script, kept for demonstration (``--illustrative``).

    Every output file is prefixed ``ILLUSTRATIVE_`` and every figure title says so.
    None of it is measured from the downloaded structures.
    """
    from pathlib import Path
    import pandas as pd
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    from sklearn.metrics import roc_auc_score, roc_curve

    from .chemistry import DRUGBANK_HIT_SMILES, butina_cluster_smiles, compute_pharm_features
    from .metrics import active_hit_rate, enrichment_factor
    from . import plotting

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tag = "  [ILLUSTRATIVE - synthetic data]"
    log("\n" + "-" * 68)
    log("  ILLUSTRATIVE STEPS (synthetic / coarse data; not results)")
    log("-" * 68)

    # D. MW histogram with simulated fragment/inhibitor values
    frag_mws = np.random.default_rng(1).normal(180, 50, 94).clip(50, 300).tolist()
    inhib_mws = ([Descriptors.ExactMolWt(m) for m in
                  (Chem.MolFromSmiles(s) for s in DRUGBANK_HIT_SMILES.values()) if m]
                 + np.random.default_rng(2).normal(500, 100, 60).clip(301, 900).tolist())
    plotting.plot_mw_distribution(frag_mws, inhib_mws, out / "ILLUSTRATIVE_fig_S1_mw_distribution.png",
                                  title_suffix=tag)

    # E. coarse molecule-level feature presence (2D, not 3D pharmacophore mapping)
    feature_names = [f"PH{i}" for i in range(1, 11)]
    rows = {}
    for drug, smi in DRUGBANK_HIT_SMILES.items():
        f = compute_pharm_features(smi)
        rows[drug] = {"PH1": int("HBA" in f), "PH2": int("HBD" in f), "PH3": int("HBA" in f), "PH4": 0,
                      "PH5": int("Ring" in f), "PH6": int("HBA" in f), "PH7": int("HBA" in f),
                      "PH8": int("Hydrophobic" in f), "PH9": int("HBD" in f), "PH10": 0}
    df = pd.DataFrame(rows, index=feature_names).T
    df.to_csv(out / "ILLUSTRATIVE_pharmstring.csv")
    plotting.plot_pharmstring_heatmap(df, out / "ILLUSTRATIVE_fig_3C_pharmstring.png",
                                      title="ILLUSTRATIVE - coarse 2D feature presence (not 3D mapping)")

    # F. synthetic screening metrics
    datasets = simulate_screening_dataset(n_active=146, n_decoy=2632)
    ef, ahr, roc, table = {}, {}, {}, []
    for model, (scores, labels) in datasets.items():
        ef[model] = [enrichment_factor(scores, labels, f) for f in (0.01, 0.05, 0.10)]
        ahr[model] = active_hit_rate(scores, labels)
        fpr, tpr, _ = roc_curve(labels, scores)
        roc[model] = (fpr, tpr, roc_auc_score(labels, scores))
        table.append({"Model": model, "EF@1%": f"{ef[model][0]:.1f}", "EF@5%": f"{ef[model][1]:.1f}",
                      "EF@10%": f"{ef[model][2]:.1f}", "AHR": f"{ahr[model]:.0%}",
                      "ROC-AUC": f"{roc[model][2]:.3f}"})
    summary = pd.DataFrame(table).set_index("Model")
    log(summary.to_string())
    summary.to_csv(out / "ILLUSTRATIVE_summary_metrics.csv")
    plotting.plot_ef_bar(ef, out / "ILLUSTRATIVE_fig_4A_enrichment_factors.png", title_suffix=tag)
    plotting.plot_ahr_bar(ahr, out / "ILLUSTRATIVE_fig_4B_active_hit_rate.png", title_suffix=tag)
    plotting.plot_roc_curves(roc, out / "ILLUSTRATIVE_fig_4C_roc_curves.png", title_suffix=tag)

    # G. Butina clustering of the bundled illustrative SMILES
    clusters = butina_cluster_smiles(DRUGBANK_HIT_SMILES, cutoff=0.20)
    log(f"  Butina clusters on bundled SMILES at 80% similarity: {len(clusters)}")
    plotting.plot_butina_clusters(clusters, out / "ILLUSTRATIVE_fig_S11_butina_clusters.png",
                                  title_suffix=" [bundled illustrative SMILES]")
    log(f"  Illustrative outputs in {out}")
