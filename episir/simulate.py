"""Continuous-time epidemic cascade simulator over a known network.

This is the heart of the testbed: because we simulate spreading over a network
we control, the true edge set and true transmission rates are known exactly, so
any inference method can be scored against ground truth.

Four compartmental regimes are supported:

* ``"SI"``   susceptible -> infected (single activation; classic NetRate setting)
* ``"SIR"``  susceptible -> infected -> recovered (immune; no reappearance)
* ``"SIS"``  susceptible -> infected -> susceptible (reappearance / reinfection)
* ``"SEIS"`` susceptible -> exposed -> infected -> susceptible. Contact moves a
  node to Exposed, not directly to Infected; it sits there, unable to
  transmit, for a drawn delay before becoming Infected (and hence
  observable/active and able to transmit itself). The recorded event time is
  the E->I transition, matching how a real retweet is observed at the moment
  someone *acts*, not the (unobserved) moment they were first exposed to the
  content. This reshapes *when* cascades unfold without reducing *how many*
  events occur -- unlike decaying the transmission rate itself, which was
  tried and abandoned for suppressing cascade growth too aggressively (see
  SESSION_NOTES_2026-07-23.md). The delay is a two-component mixture (see
  ``SimConfig``): a fast log-normal for the typical case, plus a small-
  probability "late reactivation" component, because a single unimodal
  distribution cannot simultaneously match the real verified cascades' tight
  typical inter-event gap (median ~378s) and their occasional very long gap
  (p90 ~28.6h among 24h+-spanning cascades) -- confirmed analytically before
  writing this (see SESSION_NOTES_2026-08-09.md): a log-normal fit tightly to
  the former's median/p90 only reaches that tail at its 99.99th percentile,
  far too rarely; forcing the tail to be frequent enough blows the bulk fit
  out to ~7x the target p90.

The simulation is an exact event-driven (Gillespie) process for the
memoryless parts (contact hazards, recovery); the SEIS exposure delay is
non-Markovian, so it is handled the same way recovery already is -- as a
pre-drawn scheduled time competing against the next stochastic contact event,
not as a competing exponential rate. While a node ``j`` is infectious it
exerts a constant hazard ``beta[j, i]`` on every susceptible out-neighbour
``i`` (the standard SIR mass-action assumption). Infectious periods are
exponential with mean ``infectious_period``. An optional exogenous rate
``mu`` lets nodes activate without an in-network parent (external seeds).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .graphs import Network


@dataclass
class Event:
    node: int
    time: float
    kind: str  # "infection" or "recovery"
    parent: int | None = None  # ground-truth infector (None = exogenous)


@dataclass
class Cascade:
    cascade_id: int
    events: list[Event] = field(default_factory=list)

    def infections(self) -> list[Event]:
        return [e for e in self.events if e.kind == "infection"]


@dataclass
class SimConfig:
    model: str = "SIS"               # "SI" | "SIR" | "SIS" | "SEIS"
    infectious_period: float = 1.0   # mean infectious duration (exp)
    mu: float = 0.0                  # exogenous per-node activation rate
    horizon: float = 20.0            # max simulated time per cascade
    max_events: int = 10_000         # safety cap
    n_seeds: int = 1                 # initial infections per cascade
    # SEIS only: E->I delay is a two-component log-normal mixture (fast/typical
    # vs. rare "late reactivation") -- see module docstring for why a single
    # component can't fit both the real cascades' tight bulk and long tail.
    # mu/sigma are log-space parameters of each component, in HOURS (same
    # units as horizon/infectious_period elsewhere in this config); late_prob
    # is the mixture weight on the late component.
    expose_delay_mu: float = -2.2534      # fast component: median ~0.105h (377.8s)
    expose_delay_sigma: float = 1.4698    # fast component: p90 ~0.690h (2485s)
    expose_delay_late_prob: float = 0.08  # calibrated against 24h+-cascade frequency, see report
    expose_delay_late_mu: float = 2.9957  # late component: median ~20h
    expose_delay_late_sigma: float = 0.5

    def validate(self) -> None:
        if self.model not in {"SI", "SIR", "SIS", "SEIS"}:
            raise ValueError(f"model must be SI/SIR/SIS/SEIS, got {self.model!r}")
        if self.infectious_period <= 0:
            raise ValueError("infectious_period must be positive")
        if self.horizon <= 0:
            raise ValueError("horizon must be positive")
        if self.model == "SEIS":
            if self.expose_delay_sigma <= 0 or self.expose_delay_late_sigma <= 0:
                raise ValueError("expose_delay sigmas must be positive")
            if not (0.0 <= self.expose_delay_late_prob <= 1.0):
                raise ValueError("expose_delay_late_prob must be in [0, 1]")


_SEIS_S, _SEIS_E, _SEIS_I = 0, 1, 2


def _draw_expose_delay(config: SimConfig, rng: np.random.Generator) -> float:
    """SEIS only: draw an E->I dwell time from the two-component mixture."""

    if rng.random() < config.expose_delay_late_prob:
        return float(rng.lognormal(config.expose_delay_late_mu, config.expose_delay_late_sigma))
    return float(rng.lognormal(config.expose_delay_mu, config.expose_delay_sigma))


def simulate_cascade(
    net: Network,
    config: SimConfig,
    cascade_id: int,
    rng: np.random.Generator,
) -> Cascade:
    """Simulate a single cascade with an exact event-driven method."""

    config.validate()
    n = net.n_nodes
    is_seis = config.model == "SEIS"
    # Adjacency in source-major form for fast lookup of out-neighbours.
    out_adj: dict[int, list[tuple[int, float]]] = {j: [] for j in range(n)}
    for (j, i), b in net.edges.items():
        out_adj[j].append((i, b))

    # State codes: SI/SIR/SIS use 0=S, 1=I, 2=R; SEIS uses 0=S, 1=E, 2=I (see
    # _SEIS_* constants) -- disjoint code paths below, no cross-model reuse.
    state = np.zeros(n, dtype=np.int8)
    recovery_time = np.full(n, np.inf)
    expose_infect_time = np.full(n, np.inf) if is_seis else None
    pending_parent: dict[int, int | None] = {}
    t = 0.0
    events: list[Event] = []

    # Seed infections at t=0 -- the seed is already "acting" from the start,
    # matching how a cascade's origin post has no exposure phase of its own.
    seeds = rng.choice(n, size=min(config.n_seeds, n), replace=False)
    for s in np.atleast_1d(seeds):
        state[s] = _SEIS_I if is_seis else 1
        recovery_time[s] = t + rng.exponential(config.infectious_period)
        events.append(Event(node=int(s), time=0.0, kind="infection", parent=None))

    while len(events) < config.max_events:
        if is_seis:
            infectious = np.nonzero(state == _SEIS_I)[0]
            susceptible_mask = state == _SEIS_S
            exposed = np.nonzero(state == _SEIS_E)[0]
        else:
            infectious = np.nonzero(state == 1)[0]
            susceptible_mask = state == 0
            exposed = np.empty(0, dtype=int)

        if infectious.size == 0 and exposed.size == 0 and config.mu <= 0:
            break

        # Build the list of competing stochastic events: contact hazards +
        # exogenous. For SEIS a contact moves the target to Exposed, not
        # directly to Infected -- resolved below, not in this list.
        hazards: list[tuple[float, int, int | None]] = []  # (rate, node, parent)
        for j in infectious:
            for i, b in out_adj[int(j)]:
                if susceptible_mask[i]:
                    hazards.append((b, i, int(j)))
        if config.mu > 0:
            for i in np.nonzero(susceptible_mask)[0]:
                hazards.append((config.mu, int(i), None))

        total_infection_rate = sum(h[0] for h in hazards)

        # Next recovery (I->S/I->R) -- deterministic given scheduled recovery_time.
        next_det_t = np.inf
        next_det_kind = None
        next_det_node = None
        if infectious.size > 0:
            k = int(infectious[np.argmin(recovery_time[infectious])])
            next_det_t, next_det_kind, next_det_node = recovery_time[k], "recovery", k
        # SEIS only: next E->I transition -- also deterministic (pre-drawn), not
        # a competing exponential rate, since the delay is non-Markovian.
        if is_seis and exposed.size > 0:
            k2 = int(exposed[np.argmin(expose_infect_time[exposed])])
            if expose_infect_time[k2] < next_det_t:
                next_det_t, next_det_kind, next_det_node = expose_infect_time[k2], "expose_to_infect", k2

        if total_infection_rate <= 0 and next_det_node is None:
            break

        t_stoch = t + rng.exponential(1.0 / total_infection_rate) if total_infection_rate > 0 else np.inf
        t_next = min(t_stoch, next_det_t)
        if t_next > config.horizon or not np.isfinite(t_next):
            break
        t = t_next

        if next_det_t <= t_stoch:
            if next_det_kind == "recovery":
                j = next_det_node
                if config.model in ("SIS", "SEIS"):
                    state[j] = _SEIS_S if is_seis else 0  # back to susceptible (reappearance possible)
                else:
                    state[j] = 2  # recovered/immune (SIR) or absorbing (SI never recovers)
                recovery_time[j] = np.inf
                events.append(Event(node=int(j), time=t, kind="recovery"))
                # In SI there is no recovery; guard by never scheduling finite recovery below.
            else:
                # SEIS: exposed node reaches Infected -- this is the observed
                # event (a real retweet is seen at the moment of acting, not
                # the earlier, unobserved moment of exposure).
                node = next_det_node
                state[node] = _SEIS_I
                expose_infect_time[node] = np.inf
                recovery_time[node] = t + rng.exponential(config.infectious_period)
                parent = pending_parent.pop(node, None)
                events.append(Event(node=int(node), time=t, kind="infection", parent=parent))
        else:
            # Contact event: pick which hazard fired, proportional to rate.
            rates = np.array([h[0] for h in hazards])
            idx = int(rng.choice(len(hazards), p=rates / rates.sum()))
            _, node, parent = hazards[idx]
            if is_seis:
                state[node] = _SEIS_E
                expose_infect_time[node] = t + _draw_expose_delay(config, rng)
                pending_parent[node] = parent
                # No Event recorded yet -- happens when this node reaches I.
            else:
                state[node] = 1
                # SI never recovers; SIR/SIS schedule a recovery.
                if config.model == "SI":
                    recovery_time[node] = np.inf
                else:
                    recovery_time[node] = t + rng.exponential(config.infectious_period)
                events.append(Event(node=int(node), time=t, kind="infection", parent=parent))

    return Cascade(cascade_id=cascade_id, events=events)


def simulate_dataset(
    net: Network,
    config: SimConfig,
    n_cascades: int,
    *,
    seed: int = 0,
) -> list[Cascade]:
    rng = np.random.default_rng(seed)
    cascades = []
    for c in range(n_cascades):
        cascades.append(simulate_cascade(net, config, c, rng))
    return cascades


def cascades_to_frame(cascades: list[Cascade], *, infections_only: bool = True) -> pd.DataFrame:
    """Flatten cascades to the canonical CSV schema.

    Columns: cascade_id, node_id, infection_time, event_index, true_parent.
    ``event_index`` disambiguates repeated infections of the same node (needed
    for reinfection); ``true_parent`` is ground truth for diagnostics only.
    """

    rows = []
    for cas in cascades:
        counter: dict[int, int] = {}
        for e in cas.events:
            if infections_only and e.kind != "infection":
                continue
            if e.kind != "infection":
                continue
            k = counter.get(e.node, 0)
            counter[e.node] = k + 1
            rows.append(
                {
                    "cascade_id": cas.cascade_id,
                    "node_id": e.node,
                    "infection_time": e.time,
                    "event_index": k,
                    "true_parent": e.parent if e.parent is not None else -1,
                }
            )
    return pd.DataFrame(rows)
