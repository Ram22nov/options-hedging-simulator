import numpy as np
import pytest

from hedging.american import hedge_short_put, lsm_put, put_grid, tree_price
from hedging.black_scholes import bs_delta, bs_price
from hedging.monte_carlo import simulate_gbm_paths

K, R, SIGMA, T, STEPS = 100, 0.03, 0.2, 80 / 252, 800


@pytest.fixture(scope="module")
def grid():
    return put_grid(K, T, R, 0.0, SIGMA, n_time=STEPS)


@pytest.fixture(scope="module")
def paths():
    return simulate_gbm_paths(100, R, SIGMA, T, STEPS, 4000, seed=1)


def test_published_benchmark():
    """Longstaff and Schwartz (2001), Table 1: 4.472 with a standard error of 0.010."""
    price, se = lsm_put(36, 40, 1.0, 0.06, 0.2, n_dates=50)
    assert abs(price - 4.472) < 3 * np.hypot(se, 0.010)


def test_european_versions_match_black_scholes():
    S = np.linspace(80, 120, 9)
    exact = bs_price(S, K, T, R, 0.01, SIGMA, "put")
    flat = put_grid(K, T, R, 0.01, SIGMA, american=False)
    assert np.allclose(flat.price(S), exact, atol=2e-3)
    assert np.allclose(flat.delta(S), bs_delta(S, K, T, R, 0.01, SIGMA, "put"), atol=1e-3)
    assert tree_price(100, K, T, R, 0.01, SIGMA, american=False) == pytest.approx(
        exact[4], abs=1e-3
    )


@pytest.mark.parametrize("S", [85, 95, 100, 110])
@pytest.mark.parametrize("q", [0.0, 0.02])
def test_tree_and_grid_agree(S, q):
    american = put_grid(K, T, R, q, SIGMA)
    assert american.price(S) == pytest.approx(tree_price(S, K, T, R, q, SIGMA), abs=2e-3)


def test_american_put_is_worth_at_least_the_payoff_and_the_european_put(grid):
    assert np.all(grid.V >= np.maximum(K - grid.S, 0) - 1e-12)
    S = np.linspace(60, 140, 41)
    assert np.all(grid.price(S) >= bs_price(S, K, T, R, 0, SIGMA, "put") - 1e-3)


def test_without_interest_there_is_no_reason_to_exercise_early():
    no_rate = put_grid(K, T, 0.0, 0.0, SIGMA)
    assert no_rate.price(100) == pytest.approx(bs_price(100, K, T, 0, 0, SIGMA, "put"), abs=2e-3)


def test_american_call_without_dividends_is_a_european_call():
    american = tree_price(100, K, T, R, 0.0, SIGMA, cp="call")
    assert american == pytest.approx(bs_price(100, K, T, R, 0, SIGMA), abs=1e-3)


def test_boundary_rises_to_the_strike(grid):
    assert np.all(np.diff(grid.boundary) >= 0)
    assert grid.boundary[-1] == K and grid.boundary[0] < 0.9 * K


def test_right_deltas_break_even_and_beat_black_scholes_deltas(grid, paths):
    right, early = hedge_short_put(paths, K, T, R, SIGMA, grid)
    wrong, _ = hedge_short_put(paths, K, T, R, SIGMA, grid, deltas="european")
    assert abs(right.mean()) < 4 * right.std() / np.sqrt(len(right))
    assert wrong.std() > 1.2 * right.std()
    assert wrong[early].mean() < 0 < wrong[~early].mean()


def test_seller_keeps_the_premium_if_the_holder_never_exercises(grid, paths):
    pnl, early = hedge_short_put(paths, K, T, R, SIGMA, grid, exercise=False)
    premium = grid.price(100) - bs_price(100, K, T, R, 0, SIGMA, "put")
    assert not early.any()
    assert abs(pnl.mean() - premium) < 4 * pnl.std() / np.sqrt(len(pnl))
