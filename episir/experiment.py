"""Orchestration: build a network, simulate, run the method ladder, score.

Two entry points:

* :func:`run_ladder` — counting < first-edge < NetRate(SI) < EPI-SIR, over a
  sweep of the epidemic regime (SI -> SIR -> SIS), showing that the gap opens up
  precisely as reinfection is introduced.
* :func:`run_ablation` — turn each epidemiological ingredient of EPI-SIR off in
  turn, isolating what actually buys accuracy.
"""

from __future__ import annotations

import pandas as pd

from . import baselines, evaluate, graphs, netrate
from .episir import EpiSIRConfig, infer_episir
from .simulate import SimConfig, cascades_to_frame, simulate_dataset


def _make_network(net_kind: str, net_kwargs: dict) -> graphs.Network:
    return graphs.make_network(net_kind, **net_kwargs)


def run_ladder(
    *,
    net_kind: str = "kronecker",
    net_kwargs: dict | None = None,
    models: tuple[str, ...] = ("SI", "SIR", "SIS"),
    n_cascades: int = 400,
    infectious_period: float = 1.0,
    horizon: float = 20.0,
    mu: float = 0.0,
    seed: int = 0,
) -> pd.DataFrame:
    net_kwargs = net_kwargs or {"k": 5, "variant": "core-periphery", "seed": seed}
    net = _make_network(net_kind, net_kwargs)
    print(net.summary())

    rows = []
    for model in models:
        sim = SimConfig(
            model=model, infectious_period=infectious_period, horizon=horizon, mu=mu
        )
        cascades = simulate_dataset(net, sim, n_cascades, seed=seed)
        df = cascades_to_frame(cascades)
        n_events = len(df)
        n_repeat = int((df.groupby(["cascade_id", "node_id"]).size() > 1).sum())

        methods: dict[str, tuple[dict, bool]] = {}
        methods["counting"] = (baselines.frequency_counting(df), False)
        methods["first_edge"] = (baselines.first_edge(df), False)
        try:
            methods["netrate_si"] = (
                netrate.infer_netrate_si(df, horizon=horizon), True
            )
        except RuntimeError as exc:
            print(f"  [skip netrate_si: {exc}]")

        epi = infer_episir(
            df,
            EpiSIRConfig(infectious_period=infectious_period, horizon=horizon),
        )
        methods["episir"] = (epi.edges, True)

        for name, (scores, is_rate) in methods.items():
            metrics = evaluate.evaluate(net, scores, threshold=0.0, is_rate_estimator=is_rate)
            rows.append(
                {
                    "model": model,
                    "method": name,
                    "n_events": n_events,
                    "n_reinfected_pairs": n_repeat,
                    **{k: round(v, 4) for k, v in metrics.items()},
                }
            )
    return pd.DataFrame(rows)


def run_ablation(
    *,
    net_kind: str = "kronecker",
    net_kwargs: dict | None = None,
    n_cascades: int = 400,
    infectious_period: float = 1.0,
    horizon: float = 20.0,
    seed: int = 0,
) -> pd.DataFrame:
    net_kwargs = net_kwargs or {"k": 5, "variant": "core-periphery", "seed": seed}
    net = _make_network(net_kind, net_kwargs)
    print(net.summary())

    sim = SimConfig(model="SIS", infectious_period=infectious_period, horizon=horizon)
    cascades = simulate_dataset(net, sim, n_cascades, seed=seed)
    df = cascades_to_frame(cascades)

    variants = {
        "full": EpiSIRConfig(infectious_period=infectious_period, horizon=horizon),
        "no_reinfection": EpiSIRConfig(infectious_period=infectious_period, horizon=horizon, use_reinfection=False),
        "no_recovery": EpiSIRConfig(infectious_period=infectious_period, horizon=horizon, use_recovery=False),
        "no_survival": EpiSIRConfig(infectious_period=infectious_period, horizon=horizon, use_survival=False),
        "no_background": EpiSIRConfig(infectious_period=infectious_period, horizon=horizon, use_background=False),
    }
    rows = []
    for name, cfg in variants.items():
        res = infer_episir(df, cfg)
        metrics = evaluate.evaluate(net, res.edges, threshold=0.0, is_rate_estimator=True)
        rows.append({"variant": name, **{k: round(v, 4) for k, v in metrics.items()}})
    return pd.DataFrame(rows)
