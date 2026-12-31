"""Monte Carlo prices and simulated stock paths."""

import numpy as np
from scipy.stats import poisson

from .black_scholes import bs_price


def mc_price(S0, K, T, r, q, sigma, n, cp="call", antithetic=False, control=False, seed=0):
    """European option price by simulation. Returns (estimate, standard error).

    n is the number of payoffs; an antithetic pair counts as two, and its standard error is
    computed on pair averages. The control variate is the discounted stock price.
    """
    rng = np.random.default_rng(seed)
    disc = np.exp(-r * T)
    drift, vol = (r - q - 0.5 * sigma**2) * T, sigma * np.sqrt(T)
    s = 1.0 if cp == "call" else -1.0

    def payoff(price):
        return np.maximum(s * (price - K), 0)

    if antithetic:
        z = rng.standard_normal(n // 2)
        up, down = S0 * np.exp(drift + vol * z), S0 * np.exp(drift - vol * z)
        Y, X = 0.5 * (payoff(up) + payoff(down)) * disc, 0.5 * (up + down) * disc
    else:
        end = S0 * np.exp(drift + vol * rng.standard_normal(n))
        Y, X = payoff(end) * disc, end * disc
    if control:
        b = np.cov(Y, X, ddof=1)[0, 1] / np.var(X, ddof=1)
        Y = Y - b * (X - S0 * np.exp(-q * T))  # E[X] is known exactly
    return Y.mean(), Y.std(ddof=1) / np.sqrt(len(Y))


def simulate_gbm_paths(S0, mu, sigma, T, n_steps, n_paths, seed):
    """Exact geometric Brownian motion on an even grid: array (n_paths, n_steps + 1)."""
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    Z = rng.standard_normal((n_paths, n_steps))
    return _paths(S0, (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z)


def simulate_merton_paths(S0, r, sd, lam, mJ, dJ, T, n_steps, n_paths, seed):
    """Diffusion with volatility sd plus lognormal jumps arriving lam times a year on average."""
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    k = np.exp(mJ + 0.5 * dJ**2) - 1  # mean relative jump, taken out of the drift
    Z = rng.standard_normal((n_paths, n_steps))
    jumps = rng.poisson(lam * dt, size=(n_paths, n_steps))
    J = mJ * jumps + dJ * np.sqrt(jumps) * rng.standard_normal((n_paths, n_steps))
    return _paths(S0, (r - 0.5 * sd**2 - lam * k) * dt + sd * np.sqrt(dt) * Z + J)


def _paths(S0, log_returns):
    start = np.zeros((len(log_returns), 1))
    return S0 * np.exp(np.concatenate([start, np.cumsum(log_returns, axis=1)], axis=1))


def merton_price(S, K, T, r, sd, lam, mJ, dJ, cp="call", nmax=60):
    """Merton (1976): a Poisson-weighted sum of Black-Scholes prices."""
    k = np.exp(mJ + 0.5 * dJ**2) - 1
    total = 0.0
    for n in range(nmax + 1):
        weight = poisson.pmf(n, lam * (1 + k) * T)
        sigma_n = np.sqrt(sd**2 + n * dJ**2 / T)
        r_n = r - lam * k + n * np.log(1 + k) / T
        total += weight * bs_price(S, K, T, r_n, 0.0, sigma_n, cp)
    return total
