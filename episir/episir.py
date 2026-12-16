"""EPI-SIR inference: the proposed epidemiological network-inference method.

Generative story (a latent-source SIR/SIS model):

* Each directed edge j -> i carries a transmission rate beta_ji >= 0.
* While node j is infectious (for a period of mean D after each infection) it
  exerts constant hazard beta_ji on every susceptible neighbour i.
* Node i may also activate through an exogenous background rate mu_i.
* After recovery, an SIS node becomes susceptible again -> it can be reinfected,
  producing repeated infection events. This is the signal SI methods discard.

Inference is Expectation-Maximisation over the latent infector of each event:

* E-step: for each infection of i, split responsibility across the neighbours
  that were infectious at that instant (weighted by beta_ji) plus background.
* M-step: beta_ji = (expected infections attributed to j->i) / (time i spent at
  risk while j was infectious).  <-- the survival/exposure denominator is what
  calibrates the rate; dropping it is one of the ablations below.
* L1 soft-thresholding drives sparsity.

The four epidemiological ingredients can each be switched off for ablation:
``use_reinfection``, ``use_recovery``, ``use_survival``, ``use_background``.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .intervals import (
    infectious_intervals,
    overlap_length,
    susceptible_intervals,
)


@dataclass
class EpiSIRConfig:
    infectious_period: float = 1.0   # assumed mean infectious period D
    horizon: float = 20.0
    l1: float = 1e-3
    max_iter: int = 50
    tol: float = 1e-6
    thr: float = 1e-4                # drop edges below this final weight
    background_init: float = 1e-3
    epsilon: float = 1e-12
    # Delay-sensitive attribution: recent infectors are likelier the true parent.
    # alpha defaults to 1 / infectious_period when None. Set use_delay_kernel=False
    # to recover the pure constant-hazard SIR attribution.
    use_delay_kernel: bool = True
    attribution_alpha: float | None = None
    # Ablation switches (all True = full proposed method).
    use_reinfection: bool = True
    use_recovery: bool = True
    use_background: bool = True
    use_survival: bool = True


@dataclass
class EpiSIRResult:
    edges: dict[tuple[int, int], float]
    background: dict[int, float]
    diagnostics: dict[str, float]


def _prepare_cascade(times_by_node, D, horizon, model, use_recovery):
    inf_D = np.inf if not use_recovery else D
    infectious = {n: infectious_intervals(ts, inf_D, horizon) for n, ts in times_by_node.items()}
    susceptible = {n: susceptible_intervals(ts, D, horizon, model) for n, ts in times_by_node.items()}
    return infectious, susceptible


def infer_episir(cascades: pd.DataFrame, config: EpiSIRConfig) -> EpiSIRResult:
    D = config.infectious_period
    horizon = config.horizon
    model = "SIS" if config.use_reinfection else "SI"

    # Group infection times per cascade per node.
    per_cascade: list[dict[int, list[float]]] = []
    for _cid, group in cascades.groupby("cascade_id", sort=False):
        g = group.sort_values("infection_time")
        times_by_node: dict[int, list[float]] = defaultdict(list)
        for node, t in zip(g["node_id"].tolist(), g["infection_time"].astype(float).tolist()):
            times_by_node[int(node)].append(float(t))
        if not config.use_reinfection:
            times_by_node = {n: [min(ts)] for n, ts in times_by_node.items()}
        per_cascade.append(dict(times_by_node))

    # Precompute intervals, infection events with their infectious-parent sets,
    # exposure per candidate edge, and per-node susceptible time (background exposure).
    event_parents: list[tuple[int, list[tuple[int, float]]]] = []  # (target, [(parent, dt)])
    exposure: dict[tuple[int, int], float] = defaultdict(float)
    opportunity: dict[tuple[int, int], float] = defaultdict(float)  # for no-survival ablation
    susceptible_time: dict[int, float] = defaultdict(float)
    candidate_pairs: set[tuple[int, int]] = set()

    cascade_intervals = []
    for times_by_node in per_cascade:
        infectious, susceptible = _prepare_cascade(
            times_by_node, D, horizon, model, config.use_recovery
        )
        cascade_intervals.append((infectious, susceptible, times_by_node))

        for i, ivs in susceptible.items():
            susceptible_time[i] += sum(hi - lo for lo, hi in ivs)

        # Infection events (including repeats) with infectious parents at that time.
        events = []
        for node, ts in times_by_node.items():
            for t in ts:
                events.append((t, node))
        events.sort()
        for t_i, i in events:
            parents = []
            for j, ivs in infectious.items():
                if j == i:
                    continue
                for lo, hi in ivs:
                    if lo < t_i <= hi:
                        parents.append((j, t_i - lo))  # dt since j's onset
                        candidate_pairs.add((j, i))
                        opportunity[(j, i)] += 1.0
                        break
            event_parents.append((i, parents))

    # Exposure (survival denominator) for candidate edges. Restricted to each
    # cascade's own participants (infectious.keys() x susceptible.keys()) rather
    # than rechecking the whole dataset-global candidate_pairs set against every
    # cascade -- (j, i) can only have nonzero overlap here if both are already
    # keys of this cascade's local infectious/susceptible dicts, so this is the
    # same computation, just without the global re-scan.
    for (infectious, susceptible, _t) in cascade_intervals:
        for j in infectious:
            for i in susceptible:
                if j == i or (j, i) not in candidate_pairs:
                    continue
                ov = overlap_length(infectious[j], susceptible[i])
                if ov > 0:
                    exposure[(j, i)] += ov

    # Initialise edge weights and background.
    beta: dict[tuple[int, int], float] = {e: 0.1 for e in candidate_pairs}
    mu: dict[int, float] = defaultdict(lambda: config.background_init if config.use_background else 0.0)
    alpha = config.attribution_alpha if config.attribution_alpha is not None else 1.0 / D

    def kernel(dt: float) -> float:
        return np.exp(-alpha * dt) if config.use_delay_kernel else 1.0

    max_change = np.nan
    for _it in range(config.max_iter):
        expected: dict[tuple[int, int], float] = defaultdict(float)
        expected_bg: dict[int, float] = defaultdict(float)

        for i, parents in event_parents:
            scores = [(j, beta.get((j, i), 0.0) * kernel(dt)) for j, dt in parents]
            denom = sum(s for _j, s in scores)
            bg = mu[i] if config.use_background else 0.0
            denom_total = denom + bg
            if denom_total <= config.epsilon:
                if config.use_background:
                    expected_bg[i] += 1.0
                continue
            for j, s in scores:
                expected[(j, i)] += s / denom_total
            if config.use_background:
                expected_bg[i] += bg / denom_total

        max_change = 0.0
        new_beta: dict[tuple[int, int], float] = {}
        for e, exp_cnt in expected.items():
            if config.use_survival:
                raw_denom = exposure.get(e, 0.0)
            else:
                raw_denom = opportunity.get(e, 0.0)  # count, not time
            if raw_denom <= config.epsilon:
                # No real exposure/opportunity was ever observed for this
                # candidate edge -- treat as no information, not a near-zero
                # rate. Dividing by epsilon here blows up toward 1/epsilon
                # and can dominate the whole ranking.
                updated = 0.0
            else:
                raw = exp_cnt / raw_denom
                updated = max(0.0, raw - config.l1)
            new_beta[e] = updated
            max_change = max(max_change, abs(updated - beta.get(e, 0.0)))
        beta = {e: b for e, b in new_beta.items() if b > 0.0}

        if config.use_background:
            for i in list(mu.keys()) + list(expected_bg.keys()):
                s_time = susceptible_time.get(i, 0.0)
                if s_time <= config.epsilon:
                    # No susceptible exposure was ever observed for this node
                    # (e.g. reinfected faster than the assumed infectious
                    # period D, or seeded with no time left to recover) --
                    # treat as no information rather than dividing by epsilon
                    # and exploding.
                    mu[i] = 0.0
                else:
                    mu[i] = expected_bg.get(i, 0.0) / s_time

        if np.isfinite(max_change) and max_change < config.tol:
            break

    edges = {e: b for e, b in beta.items() if b > config.thr}
    diagnostics = {
        "n_candidate_edges": float(len(candidate_pairs)),
        "n_final_edges": float(len(edges)),
        "n_events": float(len(event_parents)),
        "final_max_change": float(max_change) if np.isfinite(max_change) else float("nan"),
        "mean_background": float(np.mean(list(mu.values()))) if mu else 0.0,
    }
    return EpiSIRResult(edges=edges, background=dict(mu), diagnostics=diagnostics)
