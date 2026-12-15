"""Day-by-day simulation: forecast -> replenish -> allocate orders -> consume inventory."""
from dataclasses import replace
import numpy as np
import pandas as pd

from .config import Config, FC_NAMES
from .demand import make_demand_model, generate_demand
from .forecast import forecast_orders, catchment_item_rates, mape
from .network import build_costs
from .policies import POLICIES


def _history_arrays(demand, zone_fc, cfg):
    n_days = len(demand)
    n_fc = len(FC_NAMES)
    items = np.zeros((n_days, n_fc, cfg.n_skus))
    orders = np.zeros(n_days)
    for d, day in enumerate(demand):
        orders[d] = len(day)
        for zone, skus in day:
            items[d, zone_fc[zone], skus] += 1
    return items, orders


def run_simulation(cfg: Config, policy: str, seed: int, scarcity_weight: float = 0.0):
    """Run one simulation. Same seed => identical demand for every policy (paired design).

    Returns (summary dict, daily DataFrame).
    """
    rng = np.random.default_rng(seed)
    dm = make_demand_model(cfg, rng)
    demand = generate_demand(cfg, dm, rng)
    _, transit, ship_cost = build_costs(cfg)
    n_fc = len(FC_NAMES)
    zone_fc = ship_cost.argmin(axis=0)          # catchment: cheapest FC for each zone
    item_hist, order_hist = _history_arrays(demand, zone_fc, cfg)

    inv = np.zeros((n_fc, cfg.n_skus), dtype=int)
    policy_fn = POLICIES[policy]
    rows, fc_mape = [], []
    per_order = []

    for d in range(cfg.horizon_days):
        t = cfg.warmup_days + d                    # absolute day index
        if d % cfg.replen_every == 0:
            hist_days = np.arange(t)
            future = np.arange(t, t + cfg.replen_every)
            fc_orders = forecast_orders(order_hist[:t], hist_days, future)
            if t + cfg.replen_every <= len(demand):
                fc_mape.append(mape(order_hist[t:t + cfg.replen_every], fc_orders))
            items_per_order = item_hist[:t].sum() / max(order_hist[:t].sum(), 1.0)
            rates = catchment_item_rates(item_hist[:t], cfg.forecast_share_window)
            target = np.ceil(cfg.supply_ratio * fc_orders.sum() * items_per_order * rates).astype(int)
            inv = np.maximum(inv, target)

        orders = demand[t]
        assign, info = policy_fn(
            orders, inv, ship_cost, lost_penalty=cfg.lost_item_penalty,
            time_limit=cfg.milp_time_limit, rel_gap=cfg.milp_rel_gap,
            scarcity_weight=scarcity_weight)

        day_cost = day_lost = day_ship = 0
        n_items = 0
        for (zone, skus), a in zip(orders, assign):
            n_items += len(skus)
            ok = a >= 0
            for f, s in zip(a[ok], skus[ok]):
                inv[f, s] -= 1
            assert inv.min() >= 0, "policy over-allocated inventory"
            fcs = np.unique(a[ok])
            lost = int((~ok).sum())
            cost = float(ship_cost[fcs, zone].sum()) if len(fcs) else 0.0
            day_cost += cost; day_lost += lost; day_ship += len(fcs)
            per_order.append((len(fcs), float(transit[fcs, zone].max()) if len(fcs) else np.nan,
                              lost == 0 and len(fcs) == 1))
        rows.append(dict(day=d, orders=len(orders), items=n_items, lost_items=day_lost,
                         shipments=day_ship, ship_cost=day_cost,
                         solve_s=info.get("solve_s", 0.0)))

    daily = pd.DataFrame(rows)
    po = pd.DataFrame(per_order, columns=["shipments", "transit_days", "single_package"])
    n_orders, n_items = daily.orders.sum(), daily["items"].sum()
    total_cost = daily.ship_cost.sum() + cfg.lost_item_penalty * daily.lost_items.sum()
    summary = dict(
        policy=policy + ("_scarce" if scarcity_weight > 0 else ""),
        seed=seed, supply_ratio=cfg.supply_ratio,
        orders=int(n_orders),
        fill_rate=1 - daily.lost_items.sum() / n_items,
        ship_cost_per_order=daily.ship_cost.sum() / n_orders,
        total_cost_per_order=total_cost / n_orders,
        shipments_per_order=daily.shipments.sum() / n_orders,
        single_package_rate=float(po.single_package.mean()),
        avg_transit_days=float(po.transit_days.mean()),
        forecast_mape=float(np.mean(fc_mape)) if fc_mape else np.nan,
        solve_s_mean=float(daily.solve_s.mean()),
    )
    return summary, daily
