import numpy as np
import pytest

from hedging.black_scholes import bs_price
from hedging.monte_carlo import mc_price, merton_price, simulate_gbm_paths, simulate_merton_paths

ARGS = (100, 100, 80 / 252, 0.03, 0.0, 0.2)
TRUE = bs_price(*ARGS)


@pytest.mark.parametrize("antithetic", [False, True])
@pytest.mark.parametrize("control", [False, True])
def test_estimate_is_within_its_error(antithetic, control):
    price, se = mc_price(*ARGS, 200_000, antithetic=antithetic, control=control)
    assert abs(price - TRUE) < 4 * se


def test_variance_reduction_pays_off():
    plain = mc_price(*ARGS, 200_000)[1]
    both = mc_price(*ARGS, 200_000, antithetic=True, control=True)[1]
    assert (plain / both) ** 2 > 15


def test_confidence_interval_covers_the_true_price():
    runs = [mc_price(*ARGS, 10_000, seed=seed) for seed in range(400)]
    covered = np.mean([abs(price - TRUE) <= 1.96 * se for price, se in runs])
    assert 0.92 < covered < 0.98


def test_gbm_paths_start_at_spot_and_grow_at_the_drift():
    paths = simulate_gbm_paths(100, 0.03, 0.2, 1.0, 50, 100_000, seed=0)
    assert np.all(paths[:, 0] == 100)
    assert paths[:, -1].mean() == pytest.approx(100 * np.exp(0.03), rel=3e-3)
    assert np.log(paths[:, -1] / 100).std() == pytest.approx(0.2, rel=1e-2)


def test_merton_formula_matches_simulation():
    jumps = dict(sd=np.sqrt(0.02), lam=1.0, mJ=-0.1, dJ=0.1)
    paths = simulate_merton_paths(100, 0.03, T=0.5, n_steps=50, n_paths=100_000, seed=0, **jumps)
    payoff = np.exp(-0.03 * 0.5) * np.maximum(paths[:, -1] - 100, 0)
    fair = merton_price(100, 100, 0.5, 0.03, **jumps)
    assert abs(payoff.mean() - fair) < 4 * payoff.std() / np.sqrt(len(payoff))


def test_merton_without_jumps_is_black_scholes():
    fair = merton_price(100, 100, 0.5, 0.03, sd=0.2, lam=0.0, mJ=-0.1, dJ=0.1)
    assert fair == pytest.approx(bs_price(100, 100, 0.5, 0.03, 0.0, 0.2))
