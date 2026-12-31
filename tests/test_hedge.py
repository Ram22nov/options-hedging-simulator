import numpy as np
import pytest

from hedging.black_scholes import bs_delta, bs_price
from hedging.hedge import delta_hedge_pnl, gamma_pnl_approx, n_hedges
from hedging.monte_carlo import simulate_gbm_paths

S0, K, R, SIGMA, T, STEPS = 100, 100, 0.03, 0.2, 80 / 252, 800


@pytest.fixture(scope="module")
def paths():
    return simulate_gbm_paths(S0, R, SIGMA, T, STEPS, 4000, seed=11)


@pytest.mark.parametrize("cp", ["call", "put"])
def test_fair_price_and_right_volatility_break_even_on_average(paths, cp):
    pnl, _ = delta_hedge_pnl(paths, K, T, R, SIGMA, SIGMA, every=10, cp=cp)
    assert abs(pnl.mean()) < 4 * pnl.std() / np.sqrt(len(pnl))


def test_error_falls_with_the_square_root_of_the_number_of_hedges(paths):
    every = [200, 50, 10, 1]
    sds = [delta_hedge_pnl(paths, K, T, R, SIGMA, SIGMA, e)[0].std() for e in every]
    slope = np.polyfit(np.log([n_hedges(STEPS, e) for e in every]), np.log(sds), 1)[0]
    assert slope == pytest.approx(-0.5, abs=0.06)


def test_costs_are_accounted_for_to_the_cent(paths):
    free, no_fees = delta_hedge_pnl(paths, K, T, R, SIGMA, SIGMA, every=10)
    paid, fees = delta_hedge_pnl(paths, K, T, R, SIGMA, SIGMA, every=10, cost_bps=10)
    assert np.all(no_fees == 0)
    assert np.allclose(free - paid, fees, atol=1e-9)


def test_mean_pnl_is_the_price_difference_when_volatility_is_not_what_was_sold():
    wild = simulate_gbm_paths(S0, R, 0.3, T, STEPS, 10_000, seed=1)
    pnl, _ = delta_hedge_pnl(wild, K, T, R, SIGMA, SIGMA, every=10)
    expected = bs_price(S0, K, T, R, 0, SIGMA) - bs_price(S0, K, T, R, 0, 0.3)
    assert abs(pnl.mean() - expected) < 4 * pnl.std() / np.sqrt(len(pnl))


def test_matches_a_ledger_that_sees_one_price_at_a_time(paths):
    """A separate day-by-day account, which cannot look ahead, must end with the same P&L."""
    every, cost, dt = 10, 10 / 1e4, T / STEPS
    pnl, _ = delta_hedge_pnl(paths[:20], K, T, R, SIGMA, SIGMA, every, cost_bps=10)
    for path, expected in zip(paths[:20], pnl, strict=True):
        cash, shares = bs_price(S0, K, T, R, 0, SIGMA), 0.0
        for step, price in enumerate(path):
            if step > 0:
                cash *= np.exp(R * dt)
            if step == STEPS:
                cash += shares * price - cost * abs(shares) * price - max(price - K, 0)
            elif step % every == 0:
                target = bs_delta(price, K, T - step * dt, R, 0, SIGMA)
                cash -= (target - shares) * price + cost * abs(target - shares) * price
                shares = target
        assert cash * np.exp(-R * T) == pytest.approx(expected, abs=1e-9)


def test_gamma_explains_the_error(paths):
    pnl, _ = delta_hedge_pnl(paths, K, T, R, SIGMA, SIGMA, every=10)
    assert np.corrcoef(pnl, gamma_pnl_approx(paths, K, T, R, SIGMA, every=10))[0, 1] > 0.9
