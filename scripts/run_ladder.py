"""Run the full baseline ladder over SI/SIR/SIS and print a results table."""

from episir.experiment import run_ladder

if __name__ == "__main__":
    table = run_ladder(
        net_kind="kronecker",
        net_kwargs={"k": 5, "variant": "core-periphery", "seed": 0},
        n_cascades=400,
        infectious_period=1.0,
        horizon=20.0,
        seed=0,
    )
    print("\n" + table.to_string(index=False))
