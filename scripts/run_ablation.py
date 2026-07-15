"""Ablate each epidemiological ingredient of EPI-SIR on SIS data."""

from episir.experiment import run_ablation

if __name__ == "__main__":
    table = run_ablation(
        net_kind="kronecker",
        net_kwargs={"k": 5, "variant": "core-periphery", "seed": 0},
        n_cascades=400,
        infectious_period=1.0,
        horizon=20.0,
        seed=0,
    )
    print("\n" + table.to_string(index=False))
