"""NetRate-style baseline: per-target survival MLE, single activation (SI).

This is a clean re-implementation of the NetRate idea (Gomez-Rodriguez,
Balduzzi & Scholkopf, 2011) with a constant-hazard (exponential) transmission
model, matched to our simulator so the comparison is fair. It is intentionally
an SI method: it uses only the *first* infection of each node per cascade and
has no notion of recovery or reappearance. It therefore serves as the "expected
prior method" rung of the ladder — and, by construction, cannot exploit the
reinfection signal, which is exactly the point the proposed method makes.

For each target i the per-target negative log-likelihood is convex in the
incoming rates beta[:, i] >= 0:

    -LL_i = sum_c [ survival terms: beta_ji * (t_i - t_j) for parents before i,
                    or beta_ji * (T - t_j) if i is NOT infected in cascade c ]
            - sum_{c: i infected} log( sum_{j before i} beta_ji )

minimised independently per target with L-BFGS-B under nonnegativity.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd

try:
    from scipy.optimize import minimize

    _HAVE_SCIPY = True
except Exception:  # pragma: no cover
    _HAVE_SCIPY = False


def _first_infections(cascades: pd.DataFrame) -> dict[int, dict[int, float]]:
    """cascade_id -> {node: earliest infection time}."""

    out: dict[int, dict[int, float]] = defaultdict(dict)
    for cid, group in cascades.groupby("cascade_id", sort=False):
        g = group.sort_values("infection_time")
        for node, t in zip(g["node_id"].tolist(), g["infection_time"].astype(float).tolist()):
            if node not in out[cid]:
                out[cid][node] = float(t)
    return out


def infer_netrate_si(
    cascades: pd.DataFrame,
    horizon: float,
    *,
    l1: float = 1e-3,
    thr: float = 1e-4,
) -> dict[tuple[int, int], float]:
    """Return {(source, target): beta} from an SI survival MLE."""

    if not _HAVE_SCIPY:
        raise RuntimeError("scipy is required for the NetRate baseline (pip install scipy).")

    first = _first_infections(cascades)
    nodes = sorted({int(n) for n in cascades["node_id"].unique()})

    # Candidate-parent pruning (disclosed modeling choice, not a silent
    # optimization -- see caller/report): a node i is only ever considered as
    # a possible target of j's non-infection survival hazard if i and j have
    # co-occurred in at least one cascade in the dataset. A pair that never
    # co-occurs has no plausible transmission event to begin with, so this
    # drops "phantom" candidates rather than real evidence. Without it, the
    # loop below is cascades x *global* node count; with it, cascades x each
    # cascade's own co-occurrence neighbourhood, which is what makes this
    # tractable at Higgs scale (tens of thousands of nodes).
    co_occurring: dict[int, set[int]] = defaultdict(set)
    for times in first.values():
        participants = set(times.keys())
        for n in participants:
            co_occurring[n] |= participants

    # Per target i, gather: predecessor lists (per infected cascade) and total
    # survival exposure per candidate parent j.
    preds_by_target: dict[int, list[list[tuple[int, float]]]] = defaultdict(list)
    exposure_by_target: dict[int, dict[int, float]] = defaultdict(lambda: defaultdict(float))

    for cid, times in first.items():
        items = sorted(times.items(), key=lambda kv: kv[1])
        infected_nodes = set(times.keys())
        for pos, (i, t_i) in enumerate(items):
            preds = []
            for j, t_j in items[:pos]:
                if t_j < t_i:
                    dt = t_i - t_j
                    preds.append((j, dt))
                    exposure_by_target[i][j] += dt
            preds_by_target[i].append(preds)
        # Non-infection survival: any infected j exerts hazard on every node
        # not infected in this cascade that j actually co-occurs with
        # elsewhere in the dataset, up to the horizon.
        candidate_targets: set[int] = set()
        for j in times:
            candidate_targets |= co_occurring[j]
        candidate_targets -= infected_nodes
        for i in candidate_targets:
            co_occurring_i = co_occurring[i]
            for j, t_j in times.items():
                # i must actually co-occur with THIS j somewhere in the dataset --
                # candidate_targets is a union over every j in the cascade, so
                # without this check i could pick up survival evidence from a j
                # it never shares a cascade with, just because some other
                # participant of this same cascade happens to co-occur with i.
                if j in co_occurring_i:
                    exposure_by_target[i][j] += (horizon - t_j)

    result: dict[tuple[int, int], float] = {}
    for i in nodes:
        parents = sorted(exposure_by_target[i].keys())
        if not parents:
            continue
        pidx = {p: k for k, p in enumerate(parents)}
        exposure = np.array([exposure_by_target[i][p] for p in parents], dtype=float)

        pred_events = []
        for preds in preds_by_target[i]:
            local = [(pidx[j], dt) for j, dt in preds if j in pidx]
            if local:
                pred_events.append(local)

        def neg_ll(beta):
            surv = float(exposure @ beta)
            log_term = 0.0
            for local in pred_events:
                s = sum(beta[k] for k, _dt in local)
                log_term += np.log(s + 1e-12)
            return surv - log_term + l1 * float(beta.sum())

        def grad(beta):
            g = exposure.copy() + l1
            for local in pred_events:
                s = sum(beta[k] for k, _dt in local) + 1e-12
                for k, _dt in local:
                    g[k] -= 1.0 / s
            return g

        x0 = np.full(len(parents), 0.1)
        res = minimize(
            neg_ll, x0, jac=grad, method="L-BFGS-B",
            bounds=[(0.0, None)] * len(parents),
        )
        for p, b in zip(parents, res.x):
            if b > thr:
                result[(p, i)] = float(b)
    return result
