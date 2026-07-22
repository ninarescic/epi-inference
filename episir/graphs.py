"""Synthetic network generators with known ground truth.

Every generator returns a :class:`Network` whose directed edges carry a true
transmission rate ``beta``. Because we build the network ourselves, its edge set
is exact ground truth against which any inference method can be scored.

Two families are provided, matching what the diffusion-network-inference
literature uses almost universally:

* Kronecker graphs (Leskovec et al., 2010) in the three standard seed regimes
  (random / hierarchical / core-periphery).
* The Forest Fire model (Leskovec, Kleinberg & Faloutsos, 2005).

An Erdos-Renyi generator is included as a trivial sanity-check fallback.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Network:
    """A directed network with per-edge true transmission rates."""

    n_nodes: int
    #: mapping (source, target) -> true transmission rate beta > 0
    edges: dict[tuple[int, int], float] = field(default_factory=dict)

    @property
    def edge_set(self) -> set[tuple[int, int]]:
        return set(self.edges.keys())

    def out_neighbors(self, j: int) -> list[tuple[int, float]]:
        return [(i, b) for (s, i), b in self.edges.items() if s == j]

    def summary(self) -> str:
        return (
            f"Network(n_nodes={self.n_nodes}, n_edges={len(self.edges)}, "
            f"density={len(self.edges) / max(1, self.n_nodes * (self.n_nodes - 1)):.4f})"
        )


def _assign_betas(
    edge_pairs: set[tuple[int, int]],
    rng: np.random.Generator,
    beta_low: float,
    beta_high: float,
) -> dict[tuple[int, int], float]:
    return {e: float(rng.uniform(beta_low, beta_high)) for e in edge_pairs}


KRONECKER_SEEDS = {
    "random": np.array([[0.5, 0.5], [0.5, 0.5]]),
    "hierarchical": np.array([[0.9, 0.1], [0.1, 0.9]]),
    "core-periphery": np.array([[0.9, 0.5], [0.5, 0.3]]),
}


def kronecker(
    k: int,
    variant: str = "core-periphery",
    *,
    seed: int = 0,
    beta_low: float = 0.5,
    beta_high: float = 1.5,
    remove_self_loops: bool = True,
    density_scale: float = 1.0,
) -> Network:
    """Generate a Kronecker graph with ``2**k`` nodes.

    Parameters
    ----------
    k:
        Number of Kronecker multiplications; the graph has ``2**k`` nodes.
    variant:
        One of ``"random"``, ``"hierarchical"``, ``"core-periphery"``.
    density_scale:
        Multiplies every entry of the chosen initiator matrix before the
        recursive expansion (entries are clipped to ``[0, 1]`` afterward),
        so the resulting edge count can be tuned away from the default
        ``1.0`` (which reproduces the named variant's usual density
        unchanged).
    """

    if variant not in KRONECKER_SEEDS:
        raise ValueError(f"Unknown Kronecker variant {variant!r}; choose from {list(KRONECKER_SEEDS)}")
    rng = np.random.default_rng(seed)
    prob = np.clip(KRONECKER_SEEDS[variant] * density_scale, 0.0, 1.0)
    # Full edge-probability matrix via repeated Kronecker product.
    mat = prob.copy()
    for _ in range(k - 1):
        mat = np.kron(mat, prob)
    n = mat.shape[0]
    draws = rng.random((n, n))
    adj = draws < mat
    if remove_self_loops:
        np.fill_diagonal(adj, False)
    pairs = {(int(j), int(i)) for j, i in zip(*np.nonzero(adj))}
    return Network(n_nodes=n, edges=_assign_betas(pairs, rng, beta_low, beta_high))


def forest_fire(
    n_nodes: int,
    *,
    p_forward: float = 0.37,
    p_backward: float = 0.32,
    seed: int = 0,
    beta_low: float = 0.5,
    beta_high: float = 1.5,
) -> Network:
    """Generate a directed Forest Fire network (Leskovec et al., 2005).

    Each arriving node picks an ambassador and then "burns" outward along the
    ambassador's out- and in-links, recursively, producing heavy-tailed degrees
    and small diameter.
    """

    rng = np.random.default_rng(seed)
    out_links: dict[int, set[int]] = {0: set()}
    in_links: dict[int, set[int]] = {0: set()}
    edges: set[tuple[int, int]] = set()

    for v in range(1, n_nodes):
        out_links[v] = set()
        in_links[v] = set()
        ambassador = int(rng.integers(0, v))
        burning = [ambassador]
        visited = {ambassador}
        while burning:
            w = burning.pop()
            edges.add((v, w))
            out_links[v].add(w)
            in_links[w].add(v)
            # Number of forward (out) and backward (in) links to follow.
            n_fwd = rng.geometric(1 - p_forward) - 1 if p_forward < 1 else 0
            n_bwd = rng.geometric(1 - p_backward) - 1 if p_backward < 1 else 0
            fwd_cand = [x for x in out_links.get(w, set()) if x not in visited]
            bwd_cand = [x for x in in_links.get(w, set()) if x not in visited]
            rng.shuffle(fwd_cand)
            rng.shuffle(bwd_cand)
            for x in fwd_cand[: max(0, n_fwd)] + bwd_cand[: max(0, n_bwd)]:
                if x not in visited:
                    visited.add(x)
                    burning.append(x)
    return Network(n_nodes=n_nodes, edges=_assign_betas(edges, rng, beta_low, beta_high))


def erdos_renyi(
    n_nodes: int,
    p: float = 0.1,
    *,
    seed: int = 0,
    beta_low: float = 0.5,
    beta_high: float = 1.5,
) -> Network:
    """Trivial directed Erdos-Renyi graph, for sanity checks only."""

    rng = np.random.default_rng(seed)
    draws = rng.random((n_nodes, n_nodes))
    adj = draws < p
    np.fill_diagonal(adj, False)
    pairs = {(int(j), int(i)) for j, i in zip(*np.nonzero(adj))}
    return Network(n_nodes=n_nodes, edges=_assign_betas(pairs, rng, beta_low, beta_high))


def make_network(kind: str, **kwargs) -> Network:
    """Dispatch helper used by the experiment scripts."""

    kind = kind.lower()
    if kind == "kronecker":
        return kronecker(**kwargs)
    if kind in {"forest_fire", "forestfire", "ff"}:
        return forest_fire(**kwargs)
    if kind in {"erdos_renyi", "er"}:
        return erdos_renyi(**kwargs)
    raise ValueError(f"Unknown network kind {kind!r}")
