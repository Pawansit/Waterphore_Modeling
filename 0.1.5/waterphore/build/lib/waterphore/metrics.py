"""Virtual-screening metrics (paper Section 2.6): EF, AHR, ROC-AUC helpers."""
from __future__ import annotations

import numpy as np


def enrichment_factor(scores: np.ndarray,
                      labels: np.ndarray,
                      subset_frac: float) -> float:
    """
    EF at `subset_frac` fraction of the ranked dataset.
    labels: 1 = active, 0 = decoy.  Higher score = better hit.
    """
    n_total = len(labels)
    n_active_total = labels.sum()
    n_sampled = max(1, int(np.ceil(subset_frac * n_total)))

    # rank by descending score
    order = np.argsort(-scores)
    top_labels = labels[order[:n_sampled]]
    n_active_sampled = top_labels.sum()

    ef = (n_active_sampled / n_sampled) / (n_active_total / n_total)
    return float(ef)


def active_hit_rate(scores: np.ndarray,
                    labels: np.ndarray,
                    score_cutoff=None):
    """
    AHR = (active hits retrieved) / (total actives in database)
    Uses score_cutoff if supplied, else takes all retrieved hits (score > median).
    """
    if score_cutoff is None:
        score_cutoff = np.median(scores)
    hit_mask = scores > score_cutoff
    hits_active = labels[hit_mask].sum()
    total_active = labels.sum()
    return float(hits_active / total_active) if total_active > 0 else 0.0
