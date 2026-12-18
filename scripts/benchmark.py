"""Throughput benchmark for the matching engine on a seeded random order flow.

The flow is generated up front so that only the order book is timed. Mix:
60% limit orders (prices drawn around a slowly drifting reference price, so
some cross and some rest), 25% cancels of a random live order, 15% market
orders. Single-threaded, pure Python; numbers depend heavily on the machine.

Usage: python scripts/benchmark.py [--n 500000] [--seed 0] [--repeats 3]
"""

from __future__ import annotations

import argparse
import platform
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from obmm.order_book import OrderBook, Side  # noqa: E402

LIMIT, CANCEL, MARKET = 0, 1, 2


def make_flow(n: int, seed: int) -> list[tuple]:
    rng = random.Random(seed)
    flow = []
    ref = 10_000
    for _ in range(n):
        ref += rng.choice((-1, 0, 1))
        r = rng.random()
        side = Side.BUY if rng.random() < 0.5 else Side.SELL
        if r < 0.60:
            offset = rng.randint(-5, 20)  # mostly passive, sometimes marketable
            price = ref - offset if side is Side.BUY else ref + offset
            flow.append((LIMIT, side, price, rng.randint(1, 100)))
        elif r < 0.85:
            flow.append((CANCEL, rng.random()))
        else:
            flow.append((MARKET, side, rng.randint(1, 150)))
    return flow


def run(flow: list[tuple]) -> tuple[float, int, int]:
    book = OrderBook()
    live: list[int] = []
    n_trades = 0
    t0 = time.perf_counter()
    for op in flow:
        kind = op[0]
        if kind == LIMIT:
            res = book.submit_limit(op[1], op[2], op[3])
            n_trades += len(res.trades)
            if res.resting_qty:
                live.append(res.order_id)
        elif kind == CANCEL:
            # pick a random remembered id; swap-remove keeps this O(1)
            if live:
                i = int(op[1] * len(live))
                live[i], live[-1] = live[-1], live[i]
                oid = live.pop()
                if oid in book:
                    book.cancel(oid)
        else:
            n_trades += len(book.submit_market(op[1], op[2]).trades)
    elapsed = time.perf_counter() - t0
    return elapsed, n_trades, len(book)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()

    flow = make_flow(args.n, args.seed)
    counts = {k: sum(1 for op in flow if op[0] == k) for k in (LIMIT, CANCEL, MARKET)}
    results = [run(flow) for _ in range(args.repeats)]
    best = min(r[0] for r in results)
    _, n_trades, resting = results[0]

    print(f"Python {platform.python_version()} on {platform.system()} {platform.machine()}")
    print(f"operations: {args.n:,}  (limit {counts[LIMIT]:,} / cancel {counts[CANCEL]:,} "
          f"/ market {counts[MARKET]:,}), seed {args.seed}")
    print(f"trades generated: {n_trades:,}   orders resting at end: {resting:,}")
    print()
    print("| run | seconds | operations/sec |")
    print("|-----|---------|----------------|")
    for i, (sec, _, _) in enumerate(results, 1):
        print(f"| {i}   | {sec:7.3f} | {args.n / sec:14,.0f} |")
    print(f"\nbest of {args.repeats}: {args.n / best:,.0f} operations/sec")


if __name__ == "__main__":
    main()
