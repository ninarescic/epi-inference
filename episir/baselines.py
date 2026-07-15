"""Sanity-floor baselines.

These are deliberately dumb. If the epidemiological method cannot clearly beat
plain co-occurrence counting, the extra machinery is not earning its place, so
these matter more than they look.

Both return an edge-score dict ``{(source, target): score}`` where higher means
stronger inferred influence. Scores are comparable to any other method under
threshold-free ranking metrics (AUC / average precision).
"""

from __future__ import annotations

from collections import defaultdict

import pandas as pd


def _ordered_events(cascades: pd.DataFrame):
    for cid, group in cascades.groupby("cascade_id", sort=False):
        g = group.sort_values(["infection_time", "node_id"])
        yield list(zip(g["node_id"].tolist(), g["infection_time"].astype(float).tolist()))


def frequency_counting(cascades: pd.DataFrame) -> dict[tuple[int, int], float]:
    """Score(j -> i) = number of cascades where j is infected before i."""

    scores: dict[tuple[int, int], float] = defaultdict(float)
    for events in _ordered_events(cascades):
        seen: set[int] = set()
        for node, _t in events:
            for j in seen:
                if j != node:
                    scores[(j, node)] += 1.0
            seen.add(node)
    return dict(scores)


def first_edge(cascades: pd.DataFrame) -> dict[tuple[int, int], float]:
    """Score(j -> i) = number of times j is the immediate predecessor of i.

    The classic First-Edge heuristic (Abrahao et al., 2013): attribute each
    infection to whoever was infected just before it.
    """

    scores: dict[tuple[int, int], float] = defaultdict(float)
    for events in _ordered_events(cascades):
        for pos in range(1, len(events)):
            prev = events[pos - 1][0]
            cur = events[pos][0]
            if prev != cur:
                scores[(prev, cur)] += 1.0
    return dict(scores)
