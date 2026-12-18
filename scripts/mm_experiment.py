"""Compare market-making strategies on seeded simulated paths.

Usage: python scripts/mm_experiment.py [--paths 1000] [--seed 42]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from obmm.simulator import MarketParams, Summary, run_experiment  # noqa: E402
from obmm.strategies import (  # noqa: E402
    AvellanedaStoikov,
    InventoryLimitQuoter,
    SymmetricQuoter,
)


def print_table(rows: list[Summary]) -> None:
    print("| strategy | mean P&L | std P&L | P&L / std | mean abs(q_T) | max abs(q) | mean fills |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        print(
            f"| {r.name} | {r.mean_pnl:.2f} | {r.std_pnl:.2f} | {r.pnl_over_std:.2f} "
            f"| {r.mean_abs_inventory:.2f} | {r.max_abs_inventory} | {r.mean_fills:.1f} |"
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--paths", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-inventory", type=int, default=5)
    args = ap.parse_args()

    p = MarketParams()
    t0 = time.perf_counter()
    print(
        f"Params: s0={p.s0}, sigma={p.sigma}, T={p.horizon}, dt={p.dt}, A={p.A}, k={p.k}; "
        f"{args.paths} paths, seed {args.seed}"
    )

    print("\nMain comparison (gamma = 0.1). The naive quoters use the AS spread averaged over [0, T].\n")
    as_main = AvellanedaStoikov(gamma=0.1, sigma=p.sigma, k=p.k, horizon=p.horizon)
    spread = as_main.average_spread()
    print(f"naive spread = {spread:.4f}, inventory limit = {args.max_inventory}\n")
    print_table(
        run_experiment(
            [
                SymmetricQuoter(spread),
                InventoryLimitQuoter(spread, args.max_inventory),
                as_main,
            ],
            p,
            args.paths,
            args.seed,
        )
    )

    print("\nRisk-aversion sweep: AS with gamma g vs. symmetric quoter with the matching average spread.\n")
    rows = []
    for g in (0.01, 0.1, 0.5):
        strat = AvellanedaStoikov(gamma=g, sigma=p.sigma, k=p.k, horizon=p.horizon,
                                  name=f"AS gamma={g}")
        sym = SymmetricQuoter(strat.average_spread(),
                              name=f"symmetric spread={strat.average_spread():.3f}")
        rows += run_experiment([strat, sym], p, args.paths, args.seed)
    print_table(rows)
    print(f"\n(ran in {time.perf_counter() - t0:.1f} s)")


if __name__ == "__main__":
    main()
