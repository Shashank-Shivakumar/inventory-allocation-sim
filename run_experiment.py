"""Run all scenarios and write results/*.csv. Usage: python run_experiment.py [--seeds 12]"""
import argparse, itertools, sys
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent / "src"))
from invsim.config import Config
from invsim.simulate import run_simulation

SCARCITY_WEIGHT = 3.0   # $ scale of the inventory-balancing term in milp_scarce


def _job(args):
    scenario, cfg_kwargs, policy, scarcity, seed = args
    cfg = replace(Config(), **cfg_kwargs)
    summary, _ = run_simulation(cfg, policy, seed, scarcity_weight=scarcity)
    summary["scenario"] = scenario
    for k, v in cfg_kwargs.items():
        summary[k] = v
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=12)
    ap.add_argument("--procs", type=int, default=2)
    a = ap.parse_args()
    seeds = range(1, a.seeds + 1)
    base_policies = [("nearest", 0.0), ("single_ship", 0.0), ("milp", 0.0)]

    jobs = []
    # A: how much does tight inventory change which policy wins?
    for ratio, seed in itertools.product([1.0, 1.1, 1.25], seeds):
        for pol, sc in base_policies + [("milp", SCARCITY_WEIGHT)]:
            jobs.append(("supply", {"supply_ratio": ratio}, pol, sc, seed))
    # B: how much does the fixed per-package cost (the price of a split) matter?
    for base, seed in itertools.product([2.0, 4.0, 8.0], seeds):
        for pol, sc in base_policies:
            jobs.append(("split_cost", {"ship_base": base}, pol, sc, seed))

    with Pool(a.procs) as p:
        rows = p.map(_job, jobs, chunksize=2)
    out = Path(__file__).parent / "results"
    out.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "runs.csv", index=False)
    print(f"wrote {len(rows)} runs to {out/'runs.csv'}")


if __name__ == "__main__":
    main()
