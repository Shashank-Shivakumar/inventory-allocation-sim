"""Summarize results/runs.csv into tables and figures. Usage: python analyze.py"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

OUT = Path(__file__).parent / "results"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

COLORS = {"nearest": "#257de0", "single_ship": "#f47230", "milp": "#00b894", "milp_scarce": "#6a4ce2"}
LABELS = {"nearest": "Nearest FC, item by item", "single_ship": "Single-ship rule",
          "milp": "Optimized (MILP)", "milp_scarce": "Optimized + scarcity term"}
INK, GRID = "#191919", "#e6e6e6"

plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": GRID, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False})


def ci95(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return np.nan
    return stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))


def paired(df, key, metric, a, b):
    """Paired difference a - b across seeds within each value of `key`."""
    rows = []
    for k, g in df.groupby(key):
        w = g.pivot(index="seed", columns="policy", values=metric)
        if a not in w or b not in w:
            continue
        d = (w[a] - w[b]).dropna()
        t = stats.ttest_1samp(d, 0.0)
        rows.append(dict(**{key: k}, a=a, b=b, metric=metric, mean_diff=d.mean(), ci95=ci95(d),
                         pct_diff=100 * d.mean() / w[b].mean(), p_value=t.pvalue, n_seeds=len(d)))
    return rows


def bar_labels(ax, bars, fmt):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.04 * ax.get_ylim()[1] * 0.2,
                fmt(b.get_height()), ha="center", va="bottom", fontsize=8)


runs = pd.read_csv(OUT / "runs.csv")
sup = runs[runs.scenario == "supply"]
spl = runs[runs.scenario == "split_cost"]

# ---- tables ----
metrics = ["total_cost_per_order", "ship_cost_per_order", "fill_rate", "single_package_rate",
           "shipments_per_order", "avg_transit_days"]
tab = (sup.groupby(["supply_ratio", "policy"])[metrics].mean().round(4))
tab.to_csv(OUT / "summary_supply.csv")
tab2 = spl.groupby(["ship_base", "policy"])[metrics].mean().round(4)
tab2.to_csv(OUT / "summary_split_cost.csv")

pair_rows = []
for a, b in [("milp", "single_ship"), ("single_ship", "nearest"), ("milp", "nearest"),
             ("milp_scarce", "milp")]:
    pair_rows += paired(sup, "supply_ratio", "total_cost_per_order", a, b)
    pair_rows += paired(sup, "supply_ratio", "fill_rate", a, b)
for a, b in [("milp", "single_ship")]:
    pair_rows += paired(spl, "ship_base", "total_cost_per_order", a, b)
pd.DataFrame(pair_rows).round(4).to_csv(OUT / "paired_comparisons.csv", index=False)

# ---- Figure 1: cost per order ----
ratios = sorted(sup.supply_ratio.unique())
pols = ["nearest", "single_ship", "milp", "milp_scarce"]
fig, ax = plt.subplots(figsize=(9, 4.8))
w = 0.2
for i, p in enumerate(pols):
    g = sup[sup.policy == p].groupby("supply_ratio").total_cost_per_order
    m, e = g.mean().reindex(ratios), g.apply(ci95).reindex(ratios)
    bars = ax.bar(np.arange(len(ratios)) + (i - 1.5) * w, m, w * 0.9, yerr=e, capsize=2,
                  color=COLORS[p], label=LABELS[p], error_kw=dict(ecolor=INK, lw=0.8))
    for x, v, er in zip(np.arange(len(ratios)) + (i - 1.5) * w, m, e):
        ax.text(x, v + er + 0.2, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5)
ax.set_xticks(range(len(ratios)))
ax.set_xticklabels([f"{r:.2f}" for r in ratios])
ax.set_xlabel("Supply ratio (replenishment target / forecast demand)")
ax.set_ylabel("Total cost per order ($)")
ax.set_title("Cost per order by allocation policy (mean, 95% CI across seeds)", loc="left", fontsize=11)
ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=8, loc="upper right")
fig.tight_layout(); fig.savefig(FIG / "fig1_cost_per_order.png", dpi=160); plt.close(fig)

# ---- Figure 2: fill rate and single-package rate ----
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
fr = sup.groupby("supply_ratio").fill_rate.mean().reindex(ratios)
ax = axes[0]
ax.plot(ratios, fr, marker="o", color=INK, lw=2, ms=6)
for r, v in zip(ratios, fr):
    ax.annotate(f"{100*v:.1f}%", (r, v), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8)
ax.set_title("Item fill rate (identical for all four policies)", loc="left", fontsize=11)
ax.set_ylim(0.955, 1.004)
ax = axes[1]
offsets = {"nearest": 0, "single_ship": -8, "milp": 8, "milp_scarce": None}
for p in pols:
    m = sup[sup.policy == p].groupby("supply_ratio").single_package_rate.mean().reindex(ratios)
    ax.plot(ratios, m, marker="o", color=COLORS[p], lw=2, ms=6)
    if offsets[p] is not None:
        ax.annotate(f"{100*m.iloc[-1]:.1f}%", (ratios[-1], m.iloc[-1]), xytext=(8, offsets[p]),
                    textcoords="offset points", va="center", fontsize=8)
ax.set_title("Orders delivered in one package", loc="left", fontsize=11)
for ax in axes:
    ax.set_xticks(ratios); ax.set_xlabel("Supply ratio"); ax.set_xlim(0.97, 1.31)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
handles = [plt.Line2D([0], [0], color=COLORS[p], lw=2, marker="o", label=LABELS[p]) for p in pols]
fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=8)
fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(FIG / "fig2_fill_and_single_package.png", dpi=160); plt.close(fig)

# ---- Figure 3: savings vs price of a split ----
pc = pd.DataFrame(paired(spl, "ship_base", "total_cost_per_order", "milp", "single_ship"))
fig, ax = plt.subplots(figsize=(7, 4.2))
x = np.arange(len(pc))
bars = ax.bar(x, -pc.pct_diff, 0.5, color=COLORS["milp"],
              yerr=100 * pc.ci95 / (spl[spl.policy == "single_ship"].groupby("ship_base")
                                    .total_cost_per_order.mean().values),
              capsize=3, error_kw=dict(ecolor=INK, lw=0.8))
for xi, v in zip(x, -pc.pct_diff):
    ax.text(xi, 0.15, f"{v:.1f}%", ha="center", va="bottom", fontsize=10)
ax.set_xticks(x); ax.set_xticklabels([f"${b:.0f}" for b in pc.ship_base])
ax.set_xlabel("Fixed cost per package ($), the price of a split shipment")
ax.set_ylabel("Cost reduction vs single-ship rule (%)")
ax.set_title("Optimizer savings vs single-ship rule (mean, 95% CI)", loc="left", fontsize=11)
ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig(FIG / "fig3_savings_vs_split_cost.png", dpi=160); plt.close(fig)

print(tab.to_string()); print(); print(tab2.to_string()); print()
print(pd.DataFrame(pair_rows).round(4).to_string())
