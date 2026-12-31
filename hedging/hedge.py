"""Delta hedging a short European option along simulated paths.

The seller receives the premium, holds delta shares, and rebalances at each hedge date using only
the price and the time left at that date. A cash account earns interest; costs are a share of the
value traded. The final cash, in time-0 money, is the profit or loss.
"""

import numpy as np

from .black_scholes import bs_delta, bs_gamma, bs_price


def n_hedges(n_steps, every):
    return len(range(0, n_steps, every))


def delta_hedge_pnl(
    paths, K, T, r, sigma_sold, sigma_hedge, every=1, cost_bps=0.0, cp="call", premium=None
):
    """Sell one option and hedge it every `every` steps. Returns (P&L, costs paid) per path.

    sigma_sold prices the premium received (unless `premium` is given); sigma_hedge sets the deltas.
    """
    n_steps = paths.shape[1] - 1
    dt = T / n_steps
    idx = np.arange(0, n_steps, every)  # hedge dates; expiry is not one
    t = idx * dt
    S_h = paths[:, idx]
    shares = bs_delta(S_h, K, (T - t)[None, :], r, 0.0, sigma_hedge, cp)
    c = cost_bps / 1e4
    S_start = paths[0, 0]
    if premium is None:
        premium = bs_price(S_start, K, T, r, 0.0, sigma_sold, cp)

    fee = c * np.abs(shares[:, 0]) * S_start
    cash = premium - shares[:, 0] * S_start - fee
    cost_pv = fee.copy()
    for j in range(1, len(idx)):
        cash = cash * np.exp(r * (t[j] - t[j - 1]))
        trade = shares[:, j] - shares[:, j - 1]
        fee = c * np.abs(trade) * S_h[:, j]
        cash = cash - trade * S_h[:, j] - fee
        cost_pv += fee * np.exp(-r * t[j])

    cash = cash * np.exp(r * (T - t[-1]))
    S_T = paths[:, -1]
    fee = c * np.abs(shares[:, -1]) * S_T  # sell the shares at expiry
    payoff = np.maximum(S_T - K, 0) if cp == "call" else np.maximum(K - S_T, 0)
    cash = cash + shares[:, -1] * S_T - fee - payoff
    cost_pv += fee * np.exp(-r * T)
    return cash * np.exp(-r * T), cost_pv


def gamma_pnl_approx(paths, K, T, r, sigma_hedge, every=1):
    """The part of the hedging P&L that gamma explains.

    Over each interval a short option earns about
    -0.5 * gamma * ((change in S)^2 - sigma_hedge^2 * S^2 * dt).
    """
    n_steps = paths.shape[1] - 1
    dt = T / n_steps
    idx = np.arange(0, n_steps, every)
    t = idx * dt
    S_j = paths[:, idx]
    S_next = paths[:, np.append(idx[1:], n_steps)]
    dts = np.diff(np.append(t, T))
    gamma = bs_gamma(S_j, K, (T - t)[None, :], r, 0.0, sigma_hedge)
    step = -0.5 * gamma * ((S_next - S_j) ** 2 - sigma_hedge**2 * S_j**2 * dts[None, :])
    return (step * np.exp(-r * t)[None, :]).sum(axis=1)


def summarize(pnl):
    """Mean, standard deviation, 5% quantile and the mean of the worst 5%."""
    q05 = np.quantile(pnl, 0.05)
    return {
        "mean": pnl.mean(),
        "std": pnl.std(ddof=1),
        "q05": q05,
        "cvar5": pnl[pnl <= q05].mean(),
    }
