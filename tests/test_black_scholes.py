import numpy as np
import pytest

from hedging.black_scholes import (
    bs_delta,
    bs_gamma,
    bs_price,
    bs_theta,
    bs_vega,
    fd_greeks,
    implied_vol,
)

STRIKES = np.linspace(60, 140, 17)


def test_textbook_values():
    assert bs_price(100, 100, 1, 0.05, 0, 0.2, "call") == pytest.approx(10.4506, abs=1e-4)
    assert bs_price(100, 100, 1, 0.05, 0, 0.2, "put") == pytest.approx(5.5735, abs=1e-4)


def test_put_call_parity_with_a_dividend_yield():
    call = bs_price(100, STRIKES, 0.75, 0.03, 0.02, 0.25, "call")
    put = bs_price(100, STRIKES, 0.75, 0.03, 0.02, 0.25, "put")
    forward = 100 * np.exp(-0.02 * 0.75) - STRIKES * np.exp(-0.03 * 0.75)
    assert np.allclose(call - put, forward, atol=1e-10)


def test_no_arbitrage_shape():
    call = bs_price(100, STRIKES, 0.75, 0.03, 0.02, 0.25)
    spot, strikes = 100 * np.exp(-0.02 * 0.75), STRIKES * np.exp(-0.03 * 0.75)
    assert np.all(call >= np.maximum(spot - strikes, 0)) and np.all(call <= spot)
    assert np.all(np.diff(call) < 0) and np.all(
        np.diff(call, 2) > 0
    )  # falling and convex in strike
    assert np.all(np.diff(bs_price(100, 100, 0.5, 0.03, 0, np.linspace(0.05, 0.8, 50))) > 0)


def test_limits():
    assert bs_price(120, 100, 0, 0.03, 0, 0.2) == pytest.approx(20)
    assert bs_price(120, 100, 0, 0.03, 0, 0.2, "put") == 0
    assert bs_price(100, 100, 1, 0.03, 0, 1e-8) == pytest.approx(
        100 - 100 * np.exp(-0.03), abs=1e-6
    )


@pytest.mark.parametrize("cp", ["call", "put"])
def test_greeks_match_finite_differences(cp):
    args = (100, 105, 0.4, 0.03, 0.01, 0.25)
    bumped = fd_greeks(*args, cp)
    assert bs_delta(*args, cp) == pytest.approx(bumped["delta"], abs=1e-6)
    assert bs_gamma(*args) == pytest.approx(bumped["gamma"], abs=1e-5)
    assert bs_vega(*args) == pytest.approx(bumped["vega"], abs=1e-4)
    assert bs_theta(*args, cp) == pytest.approx(bumped["theta"], abs=1e-4)


@pytest.mark.parametrize("cp", ["call", "put"])
@pytest.mark.parametrize("sigma", [0.1, 0.35, 0.9])
def test_implied_vol_round_trip(cp, sigma):
    price = bs_price(100, 110, 0.2, 0.03, 0.01, sigma, cp)
    assert implied_vol(price, 100, 110, 0.2, 0.03, 0.01, cp) == pytest.approx(sigma, abs=1e-6)


def test_implied_vol_is_nan_below_intrinsic_value():
    assert np.isnan(implied_vol(5, 120, 100, 0.2, 0.0, 0.0, "call"))
