"""Continuous-time epidemic cascade simulator over a known network.

This is the heart of the testbed: because we simulate spreading over a network
we control, the true edge set and true transmission rates are known exactly, so
any inference method can be scored against ground truth.

Three compartmental regimes are supported:

* ``"SI"``   susceptible -> infected (single activation; classic NetRate setting)
* ``"SIR"``  susceptible -> infected -> recovered (immune; no reappearance)
* ``"SIS"``  susceptible -> infected -> susceptible (reappearance / reinfection)

The simulation is an exact event-driven (Gillespie) process. While a node ``j``
is infectious it exerts a constant hazard ``beta[j, i]`` on every susceptible
out-neighbour ``i`` (the standard SIR mass-action assumption). Infectious
periods are exponential with mean ``infectious_period``. An optional exogenous
rate ``mu`` lets nodes activate without an in-network parent (external seeds).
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
    model: str = "SIS"               # "SI" | "SIR" | "SIS"
    infectious_period: float = 1.0   # mean infectious duration (exp)
    mu: float = 0.0                  # exogenous per-node activation rate
    horizon: float = 20.0            # max simulated time per cascade
    max_events: int = 10_000         # safety cap
    n_seeds: int = 1                 # initial infections per cascade

    def validate(self) -> None:
        if self.model not in {"SI", "SIR", "SIS"}:
            raise ValueError(f"model must be SI/SIR/SIS, got {self.model!r}")
        if self.infectious_period <= 0:
            raise ValueError("infectious_period must be positive")
        if self.horizon <= 0:
            raise ValueError("horizon must be positive")


def simulate_cascade(
    net: Network,
    config: SimConfig,
    cascade_id: int,
    rng: np.random.Generator,
) -> Cascade:
    """Simulate a single cascade with an exact event-driven method."""

    config.validate()
    n = net.n_nodes
    # Adjacency in source-major form for fast lookup of out-neighbours.
    out_adj: dict[int, list[tuple[int, float]]] = {j: [] for j in range(n)}
    for (j, i), b in net.edges.items():
        out_adj[j].append((i, b))

    state = np.zeros(n, dtype=np.int8)  # 0=S, 1=I, 2=R
    recovery_time = np.full(n, np.inf)
    t = 0.0
    events: list[Event] = []

    # Seed infections at t=0.
    seeds = rng.choice(n, size=min(config.n_seeds, n), replace=False)
    for s in np.atleast_1d(seeds):
        state[s] = 1
        recovery_time[s] = t + rng.exponential(config.infectious_period)
        events.append(Event(node=int(s), time=0.0, kind="infection", parent=None))

    while len(events) < config.max_events:
        infectious = np.nonzero(state == 1)[0]
        if infectious.size == 0 and config.mu <= 0:
            break

        # Build the list of competing events: recoveries + infections + exogenous.
        # Infection hazards: for each infectious j, each susceptible out-neighbour i.
        hazards: list[tuple[float, str, int, int | None]] = []  # (rate, kind, node, parent)
        for j in infectious:
            for i, b in out_adj[int(j)]:
                if state[i] == 0:  # susceptible
                    hazards.append((b, "infection", i, int(j)))
        # Exogenous activations on susceptibles.
        if config.mu > 0:
            for i in np.nonzero(state == 0)[0]:
                hazards.append((config.mu, "infection", int(i), None))

        total_infection_rate = sum(h[0] for h in hazards)

        # Next recovery (deterministic given scheduled recovery_time).
        next_recovery_node = None
        next_recovery_t = np.inf
        if infectious.size > 0:
            k = int(infectious[np.argmin(recovery_time[infectious])])
            next_recovery_t = recovery_time[k]
            next_recovery_node = k

        if total_infection_rate <= 0 and next_recovery_node is None:
            break

        # Time to next infection (exp) vs next scheduled recovery.
        t_inf = t + rng.exponential(1.0 / total_infection_rate) if total_infection_rate > 0 else np.inf
        t_rec = next_recovery_t

        t_next = min(t_inf, t_rec)
        if t_next > config.horizon or not np.isfinite(t_next):
            break
        t = t_next

        if t_rec <= t_inf:
            # Recovery event.
            j = next_recovery_node
            if config.model == "SIS":
                state[j] = 0  # back to susceptible (reappearance possible)
            else:
                state[j] = 2  # recovered/immune (SIR) or absorbing (SI never recovers)
            recovery_time[j] = np.inf
            events.append(Event(node=int(j), time=t, kind="recovery"))
            # In SI there is no recovery; guard by never scheduling finite recovery below.
        else:
            # Infection event: pick which hazard fired, proportional to rate.
            rates = np.array([h[0] for h in hazards])
            idx = int(rng.choice(len(hazards), p=rates / rates.sum()))
            _, _, node, parent = hazards[idx]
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
