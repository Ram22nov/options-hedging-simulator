"""American puts: a binomial tree, a Crank-Nicolson grid and Longstaff-Schwartz regression.

There is no formula for an American put, so three independent methods check each other. The grid
also gives the deltas and the exercise boundary that the hedging simulation needs.
"""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_banded

from .black_scholes import bs_delta


def tree_price(S, K, T, r, q, sigma, n=2000, cp="put", american=True):
    """Cox-Ross-Rubinstein tree, averaged over n and n + 1 steps to cancel its odd-even wobble."""
    return 0.5 * sum(_tree(S, K, T, r, q, sigma, m, cp, american) for m in (n, n + 1))


def _tree(S, K, T, r, q, sigma, n, cp, american):
    dt = T / n
    up = np.exp(sigma * np.sqrt(dt))
    p = (np.exp((r - q) * dt) - 1 / up) / (up - 1 / up)
    disc = np.exp(-r * dt)
    s = 1.0 if cp == "call" else -1.0
    prices = S * up ** np.arange(-n, n + 1, 2.0)
    value = np.maximum(s * (prices - K), 0)
    for _ in range(n):
        prices = prices[1:] / up  # the same nodes one step earlier
        value = disc * (p * value[1:] + (1 - p) * value[:-1])
        if american:
            value = np.maximum(value, s * (prices - K))
    return float(value[0])


@dataclass(frozen=True)
class PutGrid:
    """Values of a put on a grid of times (rows) and stock prices (columns)."""

    t: np.ndarray
    S: np.ndarray
    V: np.ndarray
    boundary: np.ndarray  # exercise at or below this price, one per time (0 for a European put)

    def price(self, S, i=0):
        return np.interp(S, self.S, self.V[i])

    def delta(self, S, i=0):
        slope = np.gradient(self.V[i], self.S)
        return np.interp(S, self.S, slope)


def put_grid(K, T, r, q, sigma, n_time=800, n_strike=400, american=True):
    """Solve the Black-Scholes equation for a put on S = 0 to 4K, n_strike steps per strike.

    Crank-Nicolson in time, with its first two steps replaced by four implicit half-steps
    (Rannacher) to smooth the kink in the payoff. Early exercise follows Brennan and Schwartz
    (1977): eliminate downwards from high prices, then substitute upwards from S = 0, taking the
    larger of the payoff and the value of waiting. For a put the payoff wins up to one price, the
    exercise boundary, and never above it.
    """
    j = np.arange(4 * n_strike + 1)
    S = j * K / n_strike
    payoff = np.maximum(K - S, 0.0)
    dt = T / n_time

    # One time step is A @ V_new = B @ V_old on the inner nodes, with A = I - h L, h = dt / 2
    h = dt / 2
    inner = j[1:-1].astype(float)
    low = h * 0.5 * (sigma**2 * inner**2 - (r - q) * inner)
    high = h * 0.5 * (sigma**2 * inner**2 + (r - q) * inner)
    mid = h * (sigma**2 * inner**2 + r)

    # Eliminate the upper diagonal once; the factors are the same at every step
    m = len(inner)
    diag, factor = np.empty(m), np.zeros(m)
    diag[-1] = 1 + mid[-1]
    for i in range(m - 2, -1, -1):
        factor[i] = -high[i] / diag[i + 1]
        diag[i] = 1 + mid[i] - factor[i] * -low[i + 1]
    down = np.vstack([np.r_[0.0, factor[:-1]], np.ones(m)])
    up = np.vstack([diag, np.r_[-low[1:], 0.0]])

    def step(V, rhs, at_zero):
        rhs = rhs.copy()
        rhs[0] += low[0] * at_zero  # value at S = 0; at S = 4K a put is worth 0
        g = solve_banded((0, 1), down, rhs)
        new = np.empty_like(V)
        new[0], new[-1] = at_zero, 0.0
        first = 0
        if american:
            waiting = (g + low * payoff[:-2]) / diag  # if the node below was exercised
            first = int(np.argmax(waiting > payoff[1:-1]))
            new[1 : first + 1] = payoff[1 : first + 1]
        g = g[first:].copy()
        g[0] += low[first] * new[first]
        g[0] -= low[0] * at_zero if first == 0 else 0.0  # already in the right-hand side
        band = up[:, first:]
        new[first + 1 : -1] = solve_banded((1, 0), band, g)
        return new, (S[first] if american else 0.0)

    V = np.empty((n_time + 1, len(S)))
    boundary = np.zeros(n_time + 1)
    V[-1] = payoff
    boundary[-1] = K if american else 0.0
    for i in range(n_time - 1, -1, -1):
        tau = T - i * dt
        old = V[i + 1]
        if n_time - i <= 2:
            for part in (0.5, 0.0):
                zero = K if american else K * np.exp(-r * (tau - part * dt))
                old, edge = step(old, old[1:-1], zero)
        else:
            rhs = low * old[:-2] + (1 - mid) * old[1:-1] + high * old[2:]
            zero = K if american else K * np.exp(-r * tau)
            old, edge = step(old, rhs, zero)
        V[i], boundary[i] = old, edge
    return PutGrid(np.linspace(0, T, n_time + 1), S, V, boundary)


def lsm_put(S0, K, T, r, sigma, n_dates, n_paths=200_000, seed=0):
    """Longstaff-Schwartz (2001) price of a put exercisable on n_dates even dates.

    At each date, regress the discounted future payoff on a cubic in S / K, using only paths that
    are in the money, and exercise where the payoff beats the fitted value of waiting. The rule is
    learned on one set of paths and priced on another, so the estimate cannot flatter itself.
    Returns (price, standard error). Both sets are antithetic.
    """
    rng = np.random.default_rng(seed)
    dt = T / n_dates
    disc = np.exp(-r * dt)

    def simulate():
        z = rng.standard_normal((n_paths // 2, n_dates))
        z = np.vstack([z, -z])
        return S0 * np.exp(np.cumsum((r - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z, axis=1))

    def powers(S):
        return np.vander(S / K, 4)

    learn = simulate()
    rules = [None] * n_dates
    value = np.maximum(K - learn[:, -1], 0)
    for d in range(n_dates - 2, -1, -1):
        value = value * disc
        itm = learn[:, d] < K
        S = learn[itm, d]
        rules[d] = np.linalg.lstsq(powers(S), value[itm], rcond=None)[0]
        exercise = K - S > powers(S) @ rules[d]
        value[np.flatnonzero(itm)[exercise]] = (K - S)[exercise]

    fresh = simulate()
    value = np.maximum(K - fresh[:, -1], 0)
    for d in range(n_dates - 2, -1, -1):
        value = value * disc
        S = fresh[:, d]
        exercise = (S < K) & (K - S > powers(S) @ rules[d])
        value[exercise] = K - S[exercise]
    pairs = disc * 0.5 * (value[: n_paths // 2] + value[n_paths // 2 :])
    return float(pairs.mean()), float(pairs.std(ddof=1) / np.sqrt(len(pairs)))


def hedge_short_put(paths, K, T, r, sigma, grid, every=1, deltas="american", exercise=True):
    """Sell one American put at the grid's price and delta hedge it, without costs.

    The holder exercises at the first step on or below the grid's boundary, or never early if
    `exercise` is False. deltas="american" hedges with the grid's deltas, "european" with
    Black-Scholes deltas. Returns (P&L in time-0 money, whether the path was exercised early).
    """
    n_paths, n_steps = len(paths), paths.shape[1] - 1
    if len(grid.t) != n_steps + 1:
        raise ValueError("the grid needs one row per path step")
    dt = T / n_steps
    stop = np.full(n_paths, n_steps)
    if exercise:
        hit = paths[:, 1:-1] <= grid.boundary[1:-1]
        early = hit.any(axis=1)
        stop[early] = 1 + hit[early].argmax(axis=1)

    cash = np.full(n_paths, float(grid.price(paths[0, 0])))
    shares = np.zeros(n_paths)
    since = np.zeros(n_paths)
    for i in range(0, n_steps, every):
        live = np.flatnonzero(stop > i)
        S = paths[live, i]
        if deltas == "american":
            target = grid.delta(S, i)
        else:
            target = bs_delta(S, K, T - i * dt, r, 0.0, sigma, "put")
        cash[live] = cash[live] * np.exp(r * (i * dt - since[live])) - (target - shares[live]) * S
        shares[live] = target
        since[live] = i * dt
    end = stop * dt
    S = paths[np.arange(n_paths), stop]
    cash = cash * np.exp(r * (end - since)) + shares * S - np.maximum(K - S, 0)
    return cash * np.exp(-r * end), stop < n_steps
