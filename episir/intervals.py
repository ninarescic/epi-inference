"""Reconstruct infectious / susceptible time-intervals from infection events.

An inference method only observes infection *timestamps*, not compartment
states. To build the survival ("time at risk") term that makes the model
epidemiologically principled, we reconstruct, per cascade:

* each node's infectious intervals  [t_infect, t_infect + D]
* each node's susceptible intervals  (depend on the assumed compartmental model)

using a single assumed mean infectious period ``D``. This is the only structural
assumption the inference needs; the simulator knows the true periods, the
inference assumes a scalar. Sensitivity to ``D`` is therefore a study you can run.
"""

from __future__ import annotations

import numpy as np


def _union_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if not intervals:
        return []
    intervals = sorted(intervals)
    merged = [intervals[0]]
    for start, end in intervals[1:]:
        last_start, last_end = merged[-1]
        if start <= last_end:
            merged[-1] = (last_start, max(last_end, end))
        else:
            merged.append((start, end))
    return merged


def infectious_intervals(
    infection_times: list[float], D: float, horizon: float
) -> list[tuple[float, float]]:
    """Infectious windows: [t, t+D] for each infection, unioned."""

    raw = [(t, min(t + D, horizon)) for t in sorted(infection_times)]
    return _union_intervals(raw)


def susceptible_intervals(
    infection_times: list[float], D: float, horizon: float, model: str
) -> list[tuple[float, float]]:
    """Susceptible windows, depending on the assumed compartmental model.

    * SI  : susceptible only before the first (only) infection.
    * SIR : susceptible before first infection, then immune forever.
    * SIS : susceptible before first infection and again after each recovery
            (t_k + D), until the next infection or the horizon.
    """

    times = sorted(infection_times)
    if not times:
        return [(0.0, horizon)]

    if model in {"SI", "SIR"}:
        first = times[0]
        return [(0.0, first)] if first > 0 else []

    if model == "SIS":
        windows: list[tuple[float, float]] = []
        if times[0] > 0:
            windows.append((0.0, times[0]))
        for k, t in enumerate(times):
            resus = t + D  # becomes susceptible again after recovery
            next_inf = times[k + 1] if k + 1 < len(times) else horizon
            if resus < next_inf:
                windows.append((resus, next_inf))
        return _union_intervals(windows)

    raise ValueError(f"Unknown model {model!r}")


def overlap_length(a: list[tuple[float, float]], b: list[tuple[float, float]]) -> float:
    """Total length of the intersection of two interval sets (both sorted/merged)."""

    total = 0.0
    ia = ib = 0
    while ia < len(a) and ib < len(b):
        lo = max(a[ia][0], b[ib][0])
        hi = min(a[ia][1], b[ib][1])
        if hi > lo:
            total += hi - lo
        if a[ia][1] < b[ib][1]:
            ia += 1
        else:
            ib += 1
    return total


def point_in_intervals(t: float, intervals: list[tuple[float, float]], eps: float = 1e-9) -> bool:
    for lo, hi in intervals:
        if lo - eps <= t <= hi + eps:
            return True
    return False
