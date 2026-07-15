"""Evaluation metrics, chosen to be fair across methods with different outputs.

Every method here emits an edge *score* (higher = stronger). The primary metrics
are therefore threshold-free ranking metrics computed over all candidate ordered
pairs, which every method can legitimately be judged on:

* ROC-AUC and average precision (PR-AUC) of scores vs. the true edge set.
* precision / recall / F1 at a chosen operating threshold.

Rate error (MAE of beta) is reported *only* for methods that actually estimate
transmission rates (NetRate, EPI-SIR); it is meaningless for counting/first-edge
and is skipped for them by the caller.
"""

from __future__ import annotations

import numpy as np

from .graphs import Network


def _all_ordered_pairs(n: int) -> list[tuple[int, int]]:
    return [(j, i) for j in range(n) for i in range(n) if j != i]


def _labels_and_scores(net: Network, scores: dict[tuple[int, int], float]):
    pairs = _all_ordered_pairs(net.n_nodes)
    true = net.edge_set
    y = np.array([1 if p in true else 0 for p in pairs], dtype=int)
    s = np.array([scores.get(p, 0.0) for p in pairs], dtype=float)
    return y, s


def roc_auc(y: np.ndarray, s: np.ndarray) -> float:
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    # Rank-based AUC (Mann-Whitney U), ties handled by average rank.
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=float)
    ranks[order] = np.arange(1, len(s) + 1)
    # average ranks for ties
    _, inv, counts = np.unique(s, return_inverse=True, return_counts=True)
    cum = np.cumsum(counts)
    start = cum - counts
    avg_rank_by_group = (start + cum + 1) / 2.0
    ranks = avg_rank_by_group[inv]
    r_pos = ranks[y == 1].sum()
    n_pos, n_neg = len(pos), len(neg)
    return float((r_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def average_precision(y: np.ndarray, s: np.ndarray) -> float:
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    tp = np.cumsum(y_sorted)
    fp = np.cumsum(1 - y_sorted)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / max(int(y.sum()), 1)
    # Sum of precision at each positive, divided by total positives (standard AP).
    ap = 0.0
    prev_recall = 0.0
    for k in range(len(y_sorted)):
        if y_sorted[k] == 1:
            ap += precision[k] * (recall[k] - prev_recall)
            prev_recall = recall[k]
    return float(ap)


def prf_at_threshold(y: np.ndarray, s: np.ndarray, threshold: float) -> tuple[float, float, float]:
    pred = (s > threshold).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return precision, recall, f1


def rate_mae(net: Network, scores: dict[tuple[int, int], float]) -> float:
    """MAE of estimated beta on the TRUE edges only (rate estimators only)."""

    if not net.edges:
        return float("nan")
    errs = [abs(scores.get(e, 0.0) - b) for e, b in net.edges.items()]
    return float(np.mean(errs))


def evaluate(
    net: Network,
    scores: dict[tuple[int, int], float],
    *,
    threshold: float = 0.0,
    is_rate_estimator: bool = False,
) -> dict[str, float]:
    y, s = _labels_and_scores(net, scores)
    precision, recall, f1 = prf_at_threshold(y, s, threshold)
    out = {
        "roc_auc": roc_auc(y, s),
        "avg_precision": average_precision(y, s),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "n_pred_edges": float((s > threshold).sum()),
        "n_true_edges": float(len(net.edges)),
    }
    if is_rate_estimator:
        out["rate_mae"] = rate_mae(net, scores)
    return out
