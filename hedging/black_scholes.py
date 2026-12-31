"""Black-Scholes prices, Greeks and implied volatility for European options.

S spot, K strike, T years to expiry, r interest rate, q dividend yield, sigma volatility.
Rates are continuously compounded. Inputs may be arrays; scalar inputs give a float back.
"""

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm


def _d1d2(S, K, T, r, q, sigma):
    sqrt_t = np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * sqrt_t)
    return d1, d1 - sigma * sqrt_t


def _out(x):
    x = np.asarray(x)
    return float(x) if x.ndim == 0 else x


def bs_price(S, K, T, r, q, sigma, cp="call"):
    """European option price. At T = 0 it returns the payoff."""
    S, K, T, sigma = (np.asarray(v, dtype=float) for v in (S, K, T, sigma))
    s = 1.0 if cp == "call" else -1.0
    with np.errstate(divide="ignore", invalid="ignore"):
        d1, d2 = _d1d2(S, K, T, r, q, sigma)
        value = s * (S * np.exp(-q * T) * norm.cdf(s * d1) - K * np.exp(-r * T) * norm.cdf(s * d2))
    payoff = np.maximum(s * (S - K), 0.0)
    return _out(np.where(T > 0, value, payoff))


def bs_delta(S, K, T, r, q, sigma, cp="call"):
    d1, _ = _d1d2(S, K, T, r, q, sigma)
    return _out(np.exp(-q * T) * (norm.cdf(d1) if cp == "call" else -norm.cdf(-d1)))


def bs_gamma(S, K, T, r, q, sigma):
    d1, _ = _d1d2(S, K, T, r, q, sigma)
    return _out(np.exp(-q * T) * norm.pdf(d1) / (S * sigma * np.sqrt(T)))


def bs_vega(S, K, T, r, q, sigma):
    """Per 1.00 of volatility; divide by 100 for one volatility point."""
    d1, _ = _d1d2(S, K, T, r, q, sigma)
    return _out(S * np.exp(-q * T) * norm.pdf(d1) * np.sqrt(T))


def bs_theta(S, K, T, r, q, sigma, cp="call"):
    """Per year."""
    d1, d2 = _d1d2(S, K, T, r, q, sigma)
    s = 1.0 if cp == "call" else -1.0
    decay = -S * np.exp(-q * T) * norm.pdf(d1) * sigma / (2 * np.sqrt(T))
    carry = q * S * np.exp(-q * T) * norm.cdf(s * d1) - r * K * np.exp(-r * T) * norm.cdf(s * d2)
    return _out(decay + s * carry)


def fd_greeks(S, K, T, r, q, sigma, cp="call", hS=None, hv=1e-4, hT=1e-5):
    """Greeks by central finite differences: bump an input and reprice."""
    hS = hS or S * 1e-4

    def f(s=S, t=T, v=sigma):
        return bs_price(s, K, t, r, q, v, cp)

    return {
        "delta": (f(S + hS) - f(S - hS)) / (2 * hS),
        "gamma": (f(S + hS) - 2 * f(S) + f(S - hS)) / hS**2,
        "vega": (f(v=sigma + hv) - f(v=sigma - hv)) / (2 * hv),
        "theta": -(f(t=T + hT) - f(t=T - hT)) / (2 * hT),
    }


def implied_vol(price, S, K, T, r, q, cp="call"):
    """The volatility at which Black-Scholes gives this price; NaN if there is none up to 500%."""

    def miss(sigma):
        return bs_price(S, K, T, r, q, sigma, cp) - price

    low, high = 1e-4, 5.0
    if miss(low) * miss(high) > 0:
        return np.nan
    return brentq(miss, low, high, xtol=1e-10)
