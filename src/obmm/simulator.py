"""Discrete-time market-making simulation in the setting of Avellaneda & Stoikov (2008).

Model, per time step of length dt:
1. The strategy posts a bid and/or ask given (t, mid, inventory).
2. Each posted quote is hit by an incoming market order with probability
   A * exp(-k * delta) * dt (capped at 1), where delta is the quote's distance
   from the mid. A fill is one unit. Bid and ask fills are independent.
3. The mid moves by arithmetic Brownian motion: s += sigma * sqrt(dt) * Z.

P&L at the horizon is cash + inventory * mid (inventory marked to the final
mid, no liquidation cost). All randomness comes from a seeded numpy Generator,
and each path pre-draws its own random numbers, so every strategy sees the
same price path and the same arrival uniforms on a given seed (common random
numbers). That makes the comparison between strategies paired, not noisy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from obmm.strategies import Strategy


@dataclass(frozen=True)
class MarketParams:
    s0: float = 100.0
    sigma: float = 2.0
    horizon: float = 1.0
    dt: float = 0.005
    A: float = 140.0
    k: float = 1.5

    @property
    def n_steps(self) -> int:
        return int(round(self.horizon / self.dt))


@dataclass(frozen=True)
class PathResult:
    pnl: float
    inventory: int
    n_fills: int
    max_abs_inventory: int


@dataclass(frozen=True)
class PathRandomness:
    z: np.ndarray  # mid-price shocks, shape (n_steps,)
    u_bid: np.ndarray  # arrival uniforms for the bid, shape (n_steps,)
    u_ask: np.ndarray  # arrival uniforms for the ask, shape (n_steps,)


def draw_path(params: MarketParams, rng: np.random.Generator) -> PathRandomness:
    n = params.n_steps
    return PathRandomness(rng.standard_normal(n), rng.random(n), rng.random(n))


def fill_probability(delta: float, params: MarketParams) -> float:
    """P(quote at distance delta from mid is hit within one step)."""
    return min(1.0, params.A * math.exp(-params.k * delta) * params.dt)


def simulate_path(strategy: Strategy, params: MarketParams, rand: PathRandomness) -> PathResult:
    s = params.s0
    cash = 0.0
    q = 0
    n_fills = 0
    max_abs_q = 0
    vol_step = params.sigma * math.sqrt(params.dt)
    for i in range(params.n_steps):
        t = i * params.dt
        bid, ask = strategy.quote(t, s, q)
        if bid is not None and rand.u_bid[i] < fill_probability(s - bid, params):
            q += 1
            cash -= bid
            n_fills += 1
        if ask is not None and rand.u_ask[i] < fill_probability(ask - s, params):
            q -= 1
            cash += ask
            n_fills += 1
        max_abs_q = max(max_abs_q, abs(q))
        s += vol_step * rand.z[i]
    return PathResult(cash + q * s, q, n_fills, max_abs_q)


@dataclass(frozen=True)
class Summary:
    name: str
    mean_pnl: float
    std_pnl: float
    mean_abs_inventory: float
    mean_fills: float
    max_abs_inventory: int

    @property
    def pnl_over_std(self) -> float:
        return self.mean_pnl / self.std_pnl if self.std_pnl > 0 else float("nan")


def run_experiment(
    strategies: list[Strategy], params: MarketParams, n_paths: int, seed: int
) -> list[Summary]:
    """Simulate every strategy on the same ``n_paths`` seeded paths."""
    rng = np.random.default_rng(seed)
    paths = [draw_path(params, rng) for _ in range(n_paths)]
    summaries = []
    for strat in strategies:
        results = [simulate_path(strat, params, p) for p in paths]
        pnl = np.array([r.pnl for r in results])
        inv = np.array([abs(r.inventory) for r in results])
        summaries.append(
            Summary(
                name=strat.name,
                mean_pnl=float(pnl.mean()),
                std_pnl=float(pnl.std(ddof=1)),
                mean_abs_inventory=float(inv.mean()),
                mean_fills=float(np.mean([r.n_fills for r in results])),
                max_abs_inventory=max(r.max_abs_inventory for r in results),
            )
        )
    return summaries
