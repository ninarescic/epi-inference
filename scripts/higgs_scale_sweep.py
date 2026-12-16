"""Higgs-scale (realistic synthetic) benchmark sweep.

Consolidates the ad-hoc exploration from the 2026-07-17 session into a
runnable, parameterized script. Forest Fire (Leskovec et al., 2005) is used
because it already produces a heavy-tailed degree distribution (a few hub
nodes, most nodes near-idle) qualitatively matching the real Higgs Twitter
dataset's structure -- and unlike the Kronecker/Erdos-Renyi generators in
this repo, it doesn't allocate an n x n dense matrix, so it's the only one
of the three that can actually scale to thousands+ of nodes.

Known finding (do not re-derive, just note): NetRate's per-target MLE
optimization scales very badly -- roughly 10x slower for 2x the nodes
(17.8s at 500 nodes -> 181.5s at 1000 nodes, single machine, single seed).
Real Higgs scale (400k+ nodes) is not reachable with the current
implementation without vectorizing/batching that optimization. Budget
accordingly with --skip-netrate for large sweeps, and only include NetRate
at the specific sizes you actually need a reference point for.

Usage:
    python higgs_scale_sweep.py --n-nodes 1000 --n-cascades 200 400 800
    python higgs_scale_sweep.py --n-nodes 1000 --n-cascades 200 --include-netrate
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from episir import graphs, evaluate, netrate, baselines
from episir.episir import EpiSIRConfig, infer_episir
from episir.simulate import SimConfig, cascades_to_frame, simulate_dataset


def describe_graph(net) -> None:
    out_deg = np.zeros(net.n_nodes)
    in_deg = np.zeros(net.n_nodes)
    for (s, t) in net.edges:
        out_deg[s] += 1
        in_deg[t] += 1
    print(net.summary(), flush=True)
    print(
        f"in-degree: median={np.median(in_deg):.0f} mean={in_deg.mean():.2f} "
        f"max={int(in_deg.max())} (heavy-tailed if max >> median, Higgs-like)",
        flush=True,
    )


def run_one(net, n_cascades: int, include_netrate: bool, horizon: float, infectious_period: float,
            cascade_seed: int = 0) -> None:
    sim = SimConfig(model="SIS", infectious_period=infectious_period, horizon=horizon, mu=0.0)

    t0 = time.time()
    cascades = simulate_dataset(net, sim, n_cascades=n_cascades, seed=cascade_seed)
    sim_t = time.time() - t0
    df = cascades_to_frame(cascades)
    print(
        f"\n--- n_cascades={n_cascades} | events={len(df)} | "
        f"nodes touched={df.node_id.nunique()}/{net.n_nodes} | simulate={sim_t:.1f}s ---",
        flush=True,
    )

    c_scores = baselines.frequency_counting(df)
    mc = evaluate.evaluate(net, c_scores, is_rate_estimator=False)
    print(f"counting     AUC={mc['roc_auc']:.3f} AP={mc['avg_precision']:.3f} "
          f"F1={mc['f1']:.3f} n_pred={int(mc['n_pred_edges'])}", flush=True)

    t0 = time.time()
    epi = infer_episir(df, EpiSIRConfig(infectious_period=infectious_period, horizon=horizon))
    ep_t = time.time() - t0
    me = evaluate.evaluate(net, epi.edges, is_rate_estimator=False)
    print(f"episir       AUC={me['roc_auc']:.3f} AP={me['avg_precision']:.3f} "
          f"F1={me['f1']:.3f} n_pred={int(me['n_pred_edges'])}  (took {ep_t:.1f}s)", flush=True)

    if include_netrate:
        t0 = time.time()
        nr_scores = netrate.infer_netrate_si(df, horizon=horizon)
        nr_t = time.time() - t0
        mn = evaluate.evaluate(net, nr_scores, is_rate_estimator=False)
        print(f"netrate_si   AUC={mn['roc_auc']:.3f} AP={mn['avg_precision']:.3f} "
              f"F1={mn['f1']:.3f} n_pred={int(mn['n_pred_edges'])}  (took {nr_t:.1f}s)", flush=True)
    else:
        print("netrate_si   skipped (--include-netrate to run it; expect it to be the slow one)", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n-nodes", type=int, default=1000)
    p.add_argument("--n-cascades", type=int, nargs="+", default=[200, 400, 800, 1600])
    p.add_argument("--seed", type=int, default=0,
                   help="Convenience seed: sets both --graph-seed and --cascade-seed "
                        "if they aren't given separately.")
    p.add_argument("--graph-seed", type=int, default=None,
                   help="Forest Fire graph generation seed. Defaults to --seed.")
    p.add_argument("--cascade-seed", type=int, default=None,
                   help="Cascade simulation seed. Defaults to --seed.")
    p.add_argument("--horizon", type=float, default=20.0)
    p.add_argument("--infectious-period", type=float, default=1.0)
    # Defaults use the SPARSE Forest Fire parameters (p_forward=0.12, p_backward=0.10;
    # mean degree ~1.26 at n=1024). These match the regime of every confirmed EPI-SIR
    # win (Forest-Fire, horizon=20; see docs/RESULTS.md). The earlier defaults
    # (0.37 / 0.32) give a much denser graph, where NetRate wins; pass them
    # explicitly to reproduce the dense-graph runs.
    p.add_argument("--p-forward", type=float, default=0.12,
                   help="Forest Fire forward-burn probability; lower -> sparser graph. "
                        "Default 0.12 = confirmed EPI-SIR-winning sparse regime "
                        "(dense alternative: 0.37).")
    p.add_argument("--p-backward", type=float, default=0.10,
                   help="Forest Fire backward-burn probability; lower -> sparser graph. "
                        "Default 0.10 = confirmed EPI-SIR-winning sparse regime "
                        "(dense alternative: 0.32).")
    p.add_argument("--graph-type", choices=["forest_fire", "kronecker"], default="forest_fire",
                   help="Which graph family to generate. --n-nodes/--p-forward/--p-backward "
                        "apply to forest_fire; --kronecker-* apply to kronecker.")
    p.add_argument("--kronecker-k", type=int, default=10,
                   help="Kronecker: graph has 2**k nodes (default 10 -> 1024 nodes).")
    p.add_argument("--kronecker-variant", choices=["random", "hierarchical", "core-periphery"],
                   default="core-periphery", help="Kronecker initiator-matrix variant.")
    p.add_argument("--kronecker-density-scale", type=float, default=1.0,
                   help="Scales the Kronecker initiator matrix before expansion (see "
                        "episir.graphs.kronecker). Default 1.0 reproduces the named variant's "
                        "usual density unchanged. NOT defaulted to the paper-replication "
                        "calibration -- pass 0.973 explicitly with --kronecker-variant "
                        "core-periphery --kronecker-k 10 to target ~2048 edges / 1024 nodes "
                        "(Gomez-Rodriguez, Balduzzi & Schoelkopf 2011 scale); see "
                        "docs/SESSION_FINDINGS_2026-07-21.md for the calibration.")
    p.add_argument("--include-netrate", action="store_true",
                   help="Run NetRate too. Expensive at scale -- see module docstring.")
    args = p.parse_args()
    graph_seed = args.seed if args.graph_seed is None else args.graph_seed
    cascade_seed = args.seed if args.cascade_seed is None else args.cascade_seed

    if args.graph_type == "kronecker":
        net = graphs.kronecker(
            k=args.kronecker_k, variant=args.kronecker_variant, seed=graph_seed,
            density_scale=args.kronecker_density_scale,
        )
    else:
        net = graphs.forest_fire(
            n_nodes=args.n_nodes, p_forward=args.p_forward, p_backward=args.p_backward, seed=graph_seed
        )
    describe_graph(net)

    for n_casc in args.n_cascades:
        run_one(net, n_casc, args.include_netrate, args.horizon, args.infectious_period,
                cascade_seed=cascade_seed)


if __name__ == "__main__":
    main()