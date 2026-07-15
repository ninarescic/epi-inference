"""Minimal correctness checks for the pipeline."""

from episir import graphs, simulate, evaluate
from episir.episir import EpiSIRConfig, infer_episir
from episir.intervals import overlap_length, susceptible_intervals


def test_overlap():
    assert overlap_length([(0, 2)], [(1, 3)]) == 1
    assert overlap_length([(0, 1)], [(2, 3)]) == 0


def test_sis_reinfection_windows():
    w = susceptible_intervals([1.0, 5.0], D=1.0, horizon=10.0, model="SIS")
    assert w[0] == (0.0, 1.0)
    assert (2.0, 5.0) in w


def test_episir_beats_random():
    net = graphs.erdos_renyi(25, p=0.1, seed=3)
    sim = simulate.SimConfig(model="SIS", infectious_period=1.0, horizon=15.0)
    df = simulate.cascades_to_frame(simulate.simulate_dataset(net, sim, 250, seed=3))
    res = infer_episir(df, EpiSIRConfig(infectious_period=1.0, horizon=15.0))
    m = evaluate.evaluate(net, res.edges, is_rate_estimator=True)
    assert m["roc_auc"] > 0.7, m


def test_simulator_produces_reinfection():
    net = graphs.erdos_renyi(25, p=0.15, seed=5)
    sim = simulate.SimConfig(model="SIS", infectious_period=0.5, horizon=30.0)
    df = simulate.cascades_to_frame(simulate.simulate_dataset(net, sim, 100, seed=5))
    repeats = (df.groupby(["cascade_id", "node_id"]).size() > 1).sum()
    assert repeats > 0
