# Options hedging simulator

![CI](https://github.com/Ram22nov/options-hedging-simulator/actions/workflows/ci.yml/badge.svg)

Sell an option, hedge it with the stock, and measure what goes wrong. In the textbook a
delta-hedged option carries no risk. Here the hedger trades only now and then, pays costs, guesses
the volatility wrong, faces price jumps, and sells options that can be exercised early.

The base case is an at-the-money option on a $100 stock: 80 trading days, 20% volatility, 3%
interest, 10,000 simulated paths. The call sells for $4.96.

## Results

| Question | Answer |
| --- | --- |
| How fast does hedging error fall? | Like 1/√(number of hedges). The standard deviation of P&L is $1.81 with 4 hedges, $0.44 with daily hedging and $0.14 with 800 hedges. Unhedged it is $7.46. |
| Is more hedging always better? | Not once trading costs money. Judged by the average of the worst 5% of outcomes, 800 hedges are best up to 5 basis points per trade, daily hedging at 10 to 25, and weekly at 50. |
| What if volatility differs from what you sold? | It sets the average P&L, exactly by the difference in option prices: sell at 20%, get 30%, and you lose $2.23 a share on average. |
| Where does the error come from? | Gamma. A gamma-only formula matches the daily-hedged P&L path by path with a correlation of 0.98. |
| What do price jumps do? | With the same total volatility, the error is 6 times larger and the 1% tail loss about 10 times. Hedging ten times as often does not help. |
| Does early exercise change the hedge? | Yes. Hedging an American put with Black–Scholes deltas leaves 33% more error than using American deltas, and the losses fall on the paths that are exercised early. |

![Mean, standard deviation and worst-5% average of P&L against the number of hedges, for five cost levels](results/08_e2_costs.png)

*More hedging cuts risk but costs money, so each cost level has its own best frequency (stars).*

![Exercise boundary, put deltas and hedging error for a short American put](results/13_american_put.png)

*An American put is best exercised once the stock falls to the boundary. Black–Scholes deltas miss
this, and the gap shows up as hedging error that trading more often cannot remove.*

The full story, with every figure, is in [`options_hedging.ipynb`](options_hedging.ipynb).

## How the numbers are checked

- **Prices:** textbook values, put-call parity, no-arbitrage bounds, and Greeks against finite
  differences.
- **Monte Carlo:** 95% confidence intervals cover the true price about 95% of the time. Antithetic
  plus control variates cut the variance 19 times.
- **American puts:** three independent methods agree. On the example in Longstaff and Schwartz
  (2001), the tree and the finite-difference grid both give 4.487 for exercise at any time. With
  the paper's 50 exercise dates, my regression gives 4.475 ± 0.002 against its 4.472 ± 0.010.
- **Hedging:** a separate day-by-day ledger that sees one price at a time ends with the same P&L.
  With costs, the P&L lost equals the fees paid on every path.

## Run it

```bash
git clone https://github.com/Ram22nov/options-hedging-simulator.git
cd options-hedging-simulator
pip install -r requirements.txt
pytest                                  # 45 tests, a few seconds
jupyter notebook options_hedging.ipynb  # under a minute from top to bottom
```

```python
from hedging.hedge import delta_hedge_pnl, summarize
from hedging.monte_carlo import simulate_gbm_paths

T = 80 / 252
paths = simulate_gbm_paths(100, 0.03, 0.20, T, n_steps=800, n_paths=10_000, seed=1)
pnl, costs = delta_hedge_pnl(
    paths, K=100, T=T, r=0.03, sigma_sold=0.20, sigma_hedge=0.20, every=10, cost_bps=10
)
print(summarize(pnl))  # daily hedging at 10 basis points per trade
```

## Layout

```
hedging/
  black_scholes.py    prices, Greeks, implied volatility
  monte_carlo.py      Monte Carlo prices, GBM and Merton jump paths
  hedge.py            delta hedging with costs, gamma attribution
  american.py         binomial tree, Crank–Nicolson grid, Longstaff–Schwartz, American hedging
options_hedging.ipynb all experiments
results/              figures and tables written by the notebook
tests/                pytest suite, run by GitHub Actions
```

Part 7 of the notebook looks at a real MSFT option chain from 21 November 2026. The raw quotes are
Yahoo's, so they are not in the repo. Without them, install `yfinance` and the notebook downloads
the current chain instead.

## Limits

- Markets are simulated with constant volatility, plus one jump model. There is no stochastic
  volatility.
- Costs are proportional to the value traded. There is no market impact or financing spread.
- One option at a time, one maturity, no dividends in the hedging runs.
- With 10,000 paths, standard deviations are good to about 1%. Tail numbers are noisier.

## References

- Black and Scholes (1973), *The Pricing of Options and Corporate Liabilities*
- Merton (1976), *Option Pricing When Underlying Stock Returns Are Discontinuous*
- Brennan and Schwartz (1977), *The Valuation of American Put Options*
- Longstaff and Schwartz (2001), *Valuing American Options by Simulation*

## License

[MIT](LICENSE)
