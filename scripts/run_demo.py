"""Tiny end-to-end smoke test: generate -> simulate -> infer -> score."""

from episir import graphs, simulate, baselines, netrate, evaluate
from episir.episir import EpiSIRConfig, infer_episir

net = graphs.erdos_renyi(30, p=0.08, seed=1)
print(net.summary())
sim = simulate.SimConfig(model="SIS", infectious_period=1.0, horizon=15.0)
cascades = simulate.simulate_dataset(net, sim, n_cascades=300, seed=1)
df = simulate.cascades_to_frame(cascades)
print("events:", len(df), "| cascades:", df.cascade_id.nunique())

for name, scores, is_rate in [
    ("counting", baselines.frequency_counting(df), False),
    ("first_edge", baselines.first_edge(df), False),
    ("netrate_si", netrate.infer_netrate_si(df, horizon=15.0), True),
    ("episir", infer_episir(df, EpiSIRConfig(infectious_period=1.0, horizon=15.0)).edges, True),
]:
    m = evaluate.evaluate(net, scores, is_rate_estimator=is_rate)
    print(f"{name:12s} AUC={m['roc_auc']:.3f} AP={m['avg_precision']:.3f} F1={m['f1']:.3f}")
