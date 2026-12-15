# Inventory Allocation Simulation

A small, reproducible simulation of one retail logistics question: **when orders arrive and stock is spread across several fulfillment centers (FCs), which FC should ship each item, and how much does the choice matter?**

> **All data is synthetic.** The network, demand, and costs are invented to exercise the method. This is a toy model for studying tradeoffs, not a model of any real company's operations, and the dollar figures are illustrative.

## The problem

Each day a batch of orders arrives. An order has 2 to 5 items and a destination zone. Four FCs hold limited stock of 40 SKUs. For every item the decision is: ship from which FC, or leave it unfulfilled. The tradeoffs:

- **Shipping cost and transit time** rise with distance.
- **Split shipments** cost extra, because every package carries a fixed cost.
- **Inventory is finite**, so using stock from one FC today can hurt tomorrow.

## What is in the model

| Piece | Implementation |
|---|---|
| Demand | Poisson orders with weekly seasonality and trend, Zipf-skewed SKU popularity, and regional taste differences (`demand.py`) |
| Forecast | Poisson regression (log link, fit by IRLS in NumPy) on trend and weekly terms, plus a smoothed SKU-by-catchment mix (`forecast.py`) |
| Replenishment | Weekly order-up-to targets = supply ratio x forecast demand, by FC and SKU |
| Policies | (1) nearest FC item by item, (2) single-ship rule: whole order from the cheapest FC that can fill it, (3) **MILP** that jointly assigns the day's batch, (4) MILP plus a small scarcity term (`policies.py`) |
| Optimization | `scipy.optimize.milp` (HiGHS). Minimizes package cost plus a lost-item penalty subject to FC inventory; a package indicator makes splits cost extra |
| Evaluation | 12 seeds, paired design (identical demand under every policy), paired t-tests and 95% CIs (`run_experiment.py`, `analyze.py`) |
| Tests | `pytest`: distance math, forecast recovers a known trend, no policy overdraws stock, the MILP is never worse than greedy on a batch, runs are reproducible |

## Results

12 seeds, 42 simulated days each, about 5,000 orders per run. Costs are total cost per order: shipping, transit-time cost, and a $60 penalty per unfulfilled item. Supply ratio is replenishment target divided by forecast demand.

| Supply ratio | Nearest | Single-ship rule | MILP | MILP vs single-ship |
|---|---|---|---|---|
| 1.00 (tight) | $19.87 | $19.03 | $18.02 | **-5.3%** |
| 1.10 | $12.81 | $12.02 | $11.57 | **-3.8%** |
| 1.25 (loose) | $9.53 | $9.00 | $8.90 | **-1.1%** |

All MILP-vs-single-ship differences are significant in a paired t-test across seeds (p < 0.001). Full tables are in `results/summary_supply.csv`, `results/summary_split_cost.csv`, and `results/paired_comparisons.csv`.

![Cost per order](results/figures/fig1_cost_per_order.png)
![Fill rate and single-package rate](results/figures/fig2_fill_and_single_package.png)
![Savings vs split cost](results/figures/fig3_savings_vs_split_cost.png)

### What I take from it

1. **Joint optimization beats the rule of thumb, but modestly.** The MILP saves about 4% of total cost against a sensible single-ship rule at the middle supply level, and about 10% against item-by-item nearest-FC allocation. It gets there mostly by cutting split shipments: orders arriving in one package rise from 94.2% to 95.0% against the single-ship rule, and from 85.2% against nearest.
2. **The gain depends on inventory tightness.** Savings are largest when stock is tight (-5.3%) and shrink to about 1% when supply is ample. When inventory is plentiful, a simple rule is close to optimal, so optimization effort should go where stock is scarce.
3. **Allocation did not change fill rate.** All four policies fill the same share of items in this model. Total availability is set by replenishment, because any FC can serve any zone. The lever for fill rate is the forecast and supply, not the allocation policy. A model with regional shipping restrictions or lead times could show a different result.
4. **The scarcity term barely matters here.** It improves cost by 0.1% to 0.25%, statistically detectable but not practically meaningful. I kept it in the repo because it is a natural next idea and the result is informative.
5. **The savings percentage is roughly flat in the price of a split.** Varying the per-package cost from $2 to $8 moved the saving between 3.9% and 3.6% of total cost, though the dollar saving per order rose. I expected the percentage to grow with split cost, and it did not.
6. **The demand forecast was adequate.** Mean absolute percentage error on weekly order volume was about 7.9%.

## Limitations

- The data and cost structure are synthetic, so the percentages above describe this model and not a real network.
- No replenishment lead time, no FC capacity limits, no returns, and no item-level margin differences.
- The optimizer solves each day's batch myopically, with no look-ahead beyond the optional scarcity term.
- The forecast is a deliberately simple Poisson regression (NumPy IRLS). `statsmodels` would be a natural drop-in for the GLM.
- 42 days and 12 seeds are enough to separate the policies here, but I did not tune any parameters or test for robustness to demand shocks.

## Run it

```bash
pip install -r requirements.txt
pytest -q                         # 11 tests
python run_experiment.py --seeds 12   # about 6-10 minutes on 2 cores, writes results/runs.csv
python analyze.py                 # tables and figures into results/
```

## Layout

```
src/invsim/    config, network, demand, forecast, policies, simulate
tests/         unit and property tests
run_experiment.py, analyze.py
results/       runs.csv, summary tables, figures
```
