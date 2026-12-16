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

import numpy as np
import pandas as pd

from .netrate import _first_infections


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


def netinf_baseline(cascades: pd.DataFrame, *, rate: float = 1.0) -> dict[tuple[int, int], float]:
    """NetInf-style weighted baseline (Gomez-Rodriguez, Leskovec & Krause, 2012).

    Score(j -> i) = sum over cascades of the transmission-time density
    evaluated at the observed gap between j's and i's (first) infections:
    ``pdf(dt) = rate * exp(-rate * dt)`` -- the same constant-hazard
    exponential kernel this repo's own NetRate implementation (netrate.py)
    is built on, reused directly rather than introducing a second,
    inconsistent kernel. Unlike plain counting (purely ordinal: did j
    precede i, yes/no), closer-in-time predecessors get more weight.

    NetInf doesn't fit a per-edge rate the way NetRate does; ``rate``
    is a single fixed global parameter. Default 1.0 matches both
    episir.py's own delay-kernel convention (alpha = 1/D with D=1.0 in
    this project's usual experiments) and the simulator's typical true-beta
    scale (graphs.py draws true edge rates from [0.5, 1.5]).

    Uses the same first-infection (SI, single activation per cascade)
    collapse as netrate.py, for a like-for-like comparison.
    """

    scores: dict[tuple[int, int], float] = defaultdict(float)
    for times in _first_infections(cascades).values():
        items = sorted(times.items(), key=lambda kv: kv[1])
        for pos, (i, t_i) in enumerate(items):
            for j, t_j in items[:pos]:
                dt = t_i - t_j
                if dt > 0:
                    scores[(j, i)] += rate * np.exp(-rate * dt)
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
