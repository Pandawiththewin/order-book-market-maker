import math

import numpy as np
import pytest

from obmm.simulator import (
    MarketParams,
    draw_path,
    fill_probability,
    run_experiment,
    simulate_path,
)
from obmm.strategies import AvellanedaStoikov, InventoryLimitQuoter, SymmetricQuoter

P = MarketParams()


def make_as(gamma=0.1):
    return AvellanedaStoikov(gamma=gamma, sigma=P.sigma, k=P.k, horizon=P.horizon)


def test_same_seed_gives_identical_results():
    strats = [SymmetricQuoter(1.5), make_as()]
    a = run_experiment(strats, P, n_paths=50, seed=123)
    b = run_experiment(strats, P, n_paths=50, seed=123)
    assert a == b


def test_different_seed_gives_different_results():
    a = run_experiment([SymmetricQuoter(1.5)], P, n_paths=50, seed=1)
    b = run_experiment([SymmetricQuoter(1.5)], P, n_paths=50, seed=2)
    assert a[0].mean_pnl != b[0].mean_pnl


def test_reservation_price_moves_against_inventory():
    strat = make_as()
    mid = 100.0
    long_r = strat.reservation_price(0.2, mid, inventory=3)
    flat_r = strat.reservation_price(0.2, mid, inventory=0)
    short_r = strat.reservation_price(0.2, mid, inventory=-3)
    assert long_r < flat_r == mid < short_r
    # long inventory -> both quotes shift down (more eager to sell, less to buy)
    bid_long, ask_long = strat.quote(0.2, mid, 3)
    bid_flat, ask_flat = strat.quote(0.2, mid, 0)
    assert bid_long < bid_flat and ask_long < ask_flat


def test_inventory_skew_vanishes_at_horizon():
    strat = make_as()
    assert strat.reservation_price(P.horizon, 100.0, inventory=10) == pytest.approx(100.0)


def test_optimal_spread_formula_and_average():
    strat = make_as(gamma=0.1)
    base = (2 / 0.1) * math.log(1 + 0.1 / 1.5)
    assert strat.optimal_spread(0.0) == pytest.approx(0.1 * 4 * 1.0 + base)
    assert strat.optimal_spread(1.0) == pytest.approx(base)
    ts = np.linspace(0, 1, 100_001)
    assert np.mean([strat.optimal_spread(t) for t in ts]) == pytest.approx(
        strat.average_spread(), rel=1e-4
    )


def test_inventory_limit_respected_on_every_path():
    limit = 3
    strat = InventoryLimitQuoter(spread=1.0, max_inventory=limit)
    rng = np.random.default_rng(0)
    for _ in range(200):
        res = simulate_path(strat, P, draw_path(P, rng))
        assert res.max_abs_inventory <= limit


def test_inventory_limit_quoter_pulls_the_right_side():
    strat = InventoryLimitQuoter(spread=1.0, max_inventory=2)
    assert strat.quote(0, 100.0, 2) == (None, 100.5)
    assert strat.quote(0, 100.0, -2) == (99.5, None)
    assert strat.quote(0, 100.0, 0) == (99.5, 100.5)


def test_fill_probability_decays_with_distance():
    probs = [fill_probability(d, P) for d in (0.5, 1.0, 2.0, 4.0)]
    assert all(a > b for a, b in zip(probs, probs[1:]))
    assert fill_probability(-10.0, P) == 1.0  # capped


def test_pnl_accounting_with_no_quotes():
    class Idle:
        name = "idle"

        def quote(self, t, mid, q):
            return None, None

    res = simulate_path(Idle(), P, draw_path(P, np.random.default_rng(5)))
    assert res.pnl == 0.0 and res.inventory == 0 and res.n_fills == 0


def test_as_reduces_pnl_dispersion_vs_symmetric():
    strat = make_as()
    sym = SymmetricQuoter(strat.average_spread())
    sym_s, as_s = run_experiment([sym, strat], P, n_paths=300, seed=11)
    assert as_s.std_pnl < sym_s.std_pnl
    assert as_s.mean_abs_inventory < sym_s.mean_abs_inventory
