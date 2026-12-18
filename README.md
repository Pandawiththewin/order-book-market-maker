# order-book-market-maker

A limit order book matching engine with price-time priority, plus a market-making simulation that compares a naive fixed-spread quoter with the inventory-aware quoter from Avellaneda and Stoikov (2008). The matching engine supports limit orders, market orders, cancels and partial fills across price levels, and reports every trade with the maker and taker ids. The simulation runs each strategy on the same 1,000 seeded price paths and reports mean P&L, P&L standard deviation and terminal inventory.

This is a learning project. It was built with AI assistance (Claude Code). Nothing here is investment advice.

## How it works

### Matching engine (`src/obmm/order_book.py`)

- Prices are integer ticks and quantities are integer lots, so matching has no floating-point rounding.
- Each side of the book is a dict of `price -> PriceLevel`. A level holds a FIFO `deque` of resting orders and the total live quantity at that price. Within a level, the earliest order fills first (time priority); across levels, the best price fills first (price priority).
- The best bid and best ask come from two binary heaps of prices (bids negated). When a level empties, its heap entry is left in place and discarded the next time it reaches the top (lazy deletion).
- Every resting order is also in a dict keyed by order id, so a cancel is O(1): the order is flagged, its quantity is removed from the level total, and the dead entry is popped from the deque when matching reaches it.
- A trade always prints at the resting (maker) order's price. An aggressive limit order sweeps levels up to its limit and rests the remainder. A market order sweeps until filled or the side is empty; anything left over is dropped (immediate-or-cancel).
- Bad input is rejected with `OrderBookError` (non-positive or non-integer quantity or price, duplicate order id). Cancelling an id that is not resting raises `UnknownOrderError`.

### Market-making simulation (`src/obmm/simulator.py`, `src/obmm/strategies.py`)

Discrete time, following the setting of Avellaneda and Stoikov (2008). On each step of length `dt`:

1. The strategy posts a bid and/or an ask given the time, the mid price and its inventory.
2. A quote at distance `delta` from the mid is hit by an incoming market order with probability `A * exp(-k * delta) * dt`. Each fill is one unit, and the two sides are drawn independently.
3. The mid moves by arithmetic Brownian motion: `s += sigma * sqrt(dt) * Z`.

At the horizon, P&L is cash plus inventory marked at the final mid. Parameters: `s0=100, sigma=2, T=1, dt=0.005, A=140, k=1.5`.

Strategies:

- **symmetric**: quote `mid +/- spread/2`, ignoring inventory.
- **symmetric+limit**: the same, but stop quoting the side that would push |inventory| past a limit (5).
- **avellaneda-stoikov**: quote around the reservation price `r = s - q * gamma * sigma^2 * (T - t)` with total spread `gamma * sigma^2 * (T - t) + (2/gamma) * ln(1 + gamma/k)`. When the quoter is long, both quotes move down, so it is more likely to sell than to buy.

To keep the comparison fair, the naive quoters use the AS spread averaged over `[0, T]`. Each path pre-draws its price shocks and arrival uniforms, and every strategy is run on the same draws (common random numbers), so differences between rows come from the strategies, not from different luck.

## Results

All numbers below are pasted from running the scripts on an Intel Core i5-14400F, Windows 11, Python 3.12.10.

### Matching engine throughput

`python scripts/benchmark.py` (500,000 operations: 60% limit, 25% cancel, 15% market; seed 0; single-threaded pure Python):

```
Python 3.12.10 on Windows AMD64
operations: 500,000  (limit 299,700 / cancel 125,467 / market 74,833), seed 0
trades generated: 351,905   orders resting at end: 4,101

| run | seconds | operations/sec |
|-----|---------|----------------|
| 1   |   1.007 |        496,552 |
| 2   |   1.012 |        494,028 |
| 3   |   1.045 |        478,457 |

best of 3: 496,552 operations/sec
```

This is about 0.5 million operations per second on this machine. The number depends on the CPU, the Python version and the order mix. It is far below what a compiled engine would do, and it measures the matching logic only (no networking, persistence or message parsing).

### Market making

`python scripts/mm_experiment.py` (1,000 paths, seed 42):

```
Params: s0=100.0, sigma=2.0, T=1.0, dt=0.005, A=140.0, k=1.5; 1000 paths, seed 42

Main comparison (gamma = 0.1). The naive quoters use the AS spread averaged over [0, T].

naive spread = 1.4908, inventory limit = 5
```

| strategy | mean P&L | std P&L | P&L / std | mean abs(q_T) | max abs(q) | mean fills |
|---|---:|---:|---:|---:|---:|---:|
| symmetric | 68.57 | 13.10 | 5.24 | 6.65 | 33 | 91.3 |
| symmetric+limit | 63.83 | 8.59 | 7.43 | 2.62 | 5 | 85.4 |
| avellaneda-stoikov | 64.87 | 6.37 | 10.18 | 2.43 | 11 | 96.8 |

Risk-aversion sweep: AS with risk aversion `gamma` against a symmetric quoter with the same average spread.

| strategy | mean P&L | std P&L | P&L / std | mean abs(q_T) | max abs(q) | mean fills |
|---|---:|---:|---:|---:|---:|---:|
| AS gamma=0.01 | 68.48 | 8.60 | 7.96 | 4.03 | 18 | 102.0 |
| symmetric spread=1.349 | 69.15 | 13.25 | 5.22 | 6.94 | 31 | 101.7 |
| AS gamma=0.1 | 64.87 | 6.37 | 10.18 | 2.43 | 11 | 96.8 |
| symmetric spread=1.491 | 68.57 | 13.10 | 5.24 | 6.65 | 33 | 91.3 |
| AS gamma=0.5 | 48.27 | 5.80 | 8.32 | 1.62 | 7 | 77.8 |
| symmetric spread=2.151 | 59.95 | 12.20 | 4.91 | 5.39 | 26 | 55.4 |

`mean abs(q_T)` is the average absolute inventory at the horizon; `max abs(q)` is the largest absolute inventory reached on any step of any path.

What the tables show:

- At `gamma = 0.1`, the AS quoter had a lower mean P&L than the symmetric quoter (64.87 vs 68.57) but about half the P&L standard deviation (6.37 vs 13.10), so its mean P&L per unit of standard deviation was higher (10.18 vs 5.24). Its terminal inventory was also much smaller on average (2.43 vs 6.65).
- A hard inventory limit on the symmetric quoter also cut the standard deviation (8.59) and inventory, but less than AS did, and it gave up more mean P&L because it stops quoting one side entirely instead of skewing its prices.
- Raising `gamma` trades mean P&L for lower variance and inventory. At `gamma = 0.5` the AS spread is wide enough that the quoter fills less and earns noticeably less.
- This is the same qualitative pattern reported in the Avellaneda and Stoikov paper: the inventory-aware strategy gives up a little expected profit for a much tighter P&L distribution. The exact numbers here come from my own simulation and seed.

## Limitations

- The order flow is simulated. The fill model (`A * exp(-k * delta)`) and the arithmetic Brownian mid are modelling assumptions, not calibrated to any real market.
- There is no adverse selection beyond what the model contains: fills are independent of the next price move, so informed flow that picks off stale quotes is not represented.
- The market-making simulation does not route the maker's quotes through the matching engine. The maker has no queue position, no latency, no tick size and no competing market makers; a quote at a given distance is filled with a fixed probability.
- Each fill is exactly one unit, and the final inventory is marked at the mid with no liquidation cost, fees or rebates.
- The matching engine is single-threaded pure Python and keeps every used order id in memory to reject duplicates. It has no order types beyond limit and market (no stop, iceberg, post-only or modify), no self-trade prevention and no persistence.
- The benchmark measures one synthetic order mix on one machine.

## Run it

```bash
py -3.12 -m venv .venv            # or: python3.12 -m venv .venv
.venv/Scripts/python -m pip install numpy pytest   # .venv/bin/python on macOS/Linux
.venv/Scripts/python -m pytest -q
.venv/Scripts/python scripts/benchmark.py
.venv/Scripts/python scripts/mm_experiment.py
```

Both scripts are seeded (`--seed`) and run offline. The market-making results are deterministic for a given seed; the benchmark timings vary from run to run.

Reference: M. Avellaneda and S. Stoikov, "High-frequency trading in a limit order book", Quantitative Finance 8(3), 2008.

## License

MIT. See `LICENSE`.
