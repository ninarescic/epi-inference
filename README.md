# epi-sir-inference

A clean testbed for **epidemiological network inference from cascade data**, built
to study one question: *does modelling recovery and reinfection (SIR / SIS) help
recover the underlying influence network, compared with single-activation (SI)
methods like NetRate?*

Unlike inference on real cascades — where the true network is never observed —
everything here runs on **synthetic networks we generate ourselves**, so the edge
set and transmission rates are known exactly and every method can be scored
against ground truth.

## What's in the box

```
episir/
  graphs.py      Kronecker (random/hierarchical/core-periphery) + Forest Fire generators, with true betas
  simulate.py    Exact event-driven (Gillespie) SI / SIR / SIS simulator; SIS produces reinfection
  intervals.py   Reconstruct infectious/susceptible windows from timestamps; interval overlap
  baselines.py   Sanity-floor baselines: frequency counting, first-edge
  netrate.py     NetRate-style SI survival MLE (scipy) — the "expected prior method" rung
  episir.py      The proposed EM method: recovery + survival + exogenous background + reinfection
  evaluate.py    Ranking metrics (ROC-AUC, average precision) + P/R/F1 + rate MAE
  experiment.py  The ladder and the ablation
scripts/         run_demo.py, run_ladder.py, run_ablation.py
tests/           pipeline correctness checks
```

## Install & run

```bash
python -m pip install -e .
PYTHONPATH=. python scripts/run_demo.py       # 10-second smoke test
PYTHONPATH=. python scripts/run_ladder.py     # counting < first-edge < NetRate < EPI-SIR, over SI/SIR/SIS
PYTHONPATH=. python scripts/run_ablation.py   # turn each epidemiological ingredient off
pytest -q
```

## The proposed method (EPI-SIR)

A latent-source SIR/SIS model fit by EM:

* while node *j* is infectious (mean period *D* after each infection) it exerts
  hazard `beta_ji` on susceptible neighbours;
* node *i* may also activate via an exogenous background rate `mu_i`;
* after recovery an SIS node is susceptible again, so it can be **reinfected** —
  the repeated events that SI methods discard.

EM: the E-step splits responsibility for each infection across the neighbours
infectious at that instant (optionally weighted by a delay kernel); the M-step
sets `beta_ji = attributed infections / time i was at risk while j was infectious`.
The survival/exposure denominator is what turns raw counts into calibrated rates.

Four ingredients can be ablated independently: `use_recovery`, `use_survival`,
`use_background`, `use_reinfection`.

## Honest status of the results

The result against NetRate is **regime-conditional**: EPI-SIR wins in one
well-defined regime and loses elsewhere. Confirmed results (1,000 seeds,
Wilcoxon-verified; full table in [`docs/RESULTS.md`](docs/RESULTS.md)):

| Setting | Winner |
|---|---|
| Forest-Fire, n=1,000–1,024, horizon=20, nc=1,600–3,200 | **EPI-SIR** (AP, 7 of 8 cascade counts) |
| Kronecker (forced horizon=1.0), n=1,024 | NetRate |
| SEIS timing, n=1,024 | NetRate |
| Higgs-calibrated synthetic, n=26,005 | NetRate |
| Crossover boundary, n=14,000 | NetRate (barely, but significant) |

* **EPI-SIR wins in the small / sparse / long-horizon regime** (Forest-Fire with
  `p_forward=0.12, p_backward=0.10`, mean degree ≈ 1.26, horizon=20, n ≈ 1,000):
  there, reinfection events carry identifying information that SI methods
  discard.
* **It loses at real social-media scale.** At n=14,000 NetRate is already ahead
  (by a small but significant margin), and at Higgs-calibrated scale
  (n=26,005) NetRate wins clearly. On real Higgs cascades every method is near
  chance, which none of our synthetic mimics reproduces.
* **It also loses outside the long-horizon Forest-Fire setting** — on Kronecker
  graphs with a forced horizon of 1.0 and on SEIS timing, where NetRate's use of
  precise inter-infection timing dominates.
* **The ablation works and is informative.** On SIS data, removing recovery
  collapses the method to chance (AUC ≈ 0.5, because infectious-forever makes
  every node a candidate parent); removing the survival term roughly doubles the
  number of spurious edges; reinfection handling drives the AUC/recall gains.
  Each epidemiological ingredient earns its place internally.

So the honest claim is not "EPI-SIR beats NetRate" but "EPI-SIR beats NetRate
when the graph is small and sparse and the observation window is long enough for
reinfection to occur; NetRate wins once scale or density grows."

## The open research problem (i.e. where to take this)

1. **Precision under reinfection.** The main weakness is over-prediction on SIS.
   Options: a stronger sparsity prior than the current L1 soft-threshold, a
   proper spike-and-slab / horseshoe prior on `beta`, or a likelihood-ratio edge
   test as post-processing.
2. **A regime where reinfection is genuinely identifying — confirmed for
   Forest-Fire.** In the small, sparse, long-horizon Forest-Fire regime
   (n ≈ 1,000, horizon=20) EPI-SIR beats NetRate on AP at 7 of 8 cascade counts
   (1,000 seeds). What remains open is *why* the advantage disappears at larger
   n (crossover near n ≈ 14,000) and on Kronecker / SEIS data, whether any
   regime at real social-media scale favours EPI-SIR, and why real Higgs
   cascades look even harder than every synthetic mimic.
3. **A fully consistent delay-density likelihood.** Right now attribution can use
   an exponential delay kernel while the exposure term uses overlap length; making
   both come from the same hazard density (as NetRate does) would tighten the
   estimator.
4. **Stronger baselines.** ConNIe (the classic method claiming SIS support) and a
   message-passing SIR reconstruction (Braunstein et al., 2019) are the fair
   comparisons for a reinfection paper; they are deliberately left as stubs rather
   than shipped half-correct — a baseline you can't trust is worse than none.

## Reproducibility

All randomness flows through explicit seeds (`seed=` on every generator,
simulator, and experiment). The canonical cascade schema is
`cascade_id, node_id, infection_time, event_index, true_parent`, where
`event_index` disambiguates repeated infections and `true_parent` is ground truth
kept only for diagnostics.

## References

NetRate: Gomez-Rodriguez, Balduzzi & Schölkopf, ICML 2011. First-Edge: Abrahao et
al., KDD 2013. Kronecker graphs: Leskovec et al., JMLR 2010. Forest Fire:
Leskovec, Kleinberg & Faloutsos, KDD 2005. SIR reconstruction: Braunstein,
Ingrosso & Muntoni, J. R. Soc. Interface 2019.
