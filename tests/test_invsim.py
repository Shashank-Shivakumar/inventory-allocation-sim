import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from invsim.config import Config
from invsim.demand import make_demand_model, draw_day
from invsim.forecast import fit_poisson_glm, forecast_orders, catchment_item_rates, _design
from invsim.network import build_costs, haversine_miles
from invsim.policies import POLICIES
from invsim.simulate import run_simulation

SMALL = replace(Config(), horizon_days=7, warmup_days=14, milp_time_limit=5.0)


def test_haversine_known_distance():
    # New York to Los Angeles is roughly 2,450 miles
    d = haversine_miles(np.array([[40.71, -74.0]]), np.array([[34.05, -118.24]]))[0, 0]
    assert 2400 < d < 2500


def test_costs_increase_with_distance():
    miles, transit, cost = build_costs(Config())
    assert cost.shape == miles.shape
    i = np.unravel_index(miles.argmax(), miles.shape)
    j = np.unravel_index(miles.argmin(), miles.shape)
    assert cost[i] > cost[j]


def test_orders_have_no_duplicate_skus():
    cfg = Config()
    rng = np.random.default_rng(0)
    dm = make_demand_model(cfg, rng)
    for zone, skus in draw_day(cfg, dm, 3, rng):
        assert len(set(skus)) == len(skus)
        assert 2 <= len(skus) <= 5


def test_poisson_glm_recovers_known_trend():
    rng = np.random.default_rng(1)
    days = np.arange(200)
    true = np.exp(np.log(80) + 0.004 * days + 0.2 * np.sin(2 * np.pi * (days % 7) / 7))
    y = rng.poisson(true)
    beta = fit_poisson_glm(_design(days), y.astype(float))
    assert beta[1] == pytest.approx(0.004, abs=0.002)
    assert beta[2] == pytest.approx(0.2, abs=0.05)
    pred = forecast_orders(y, days, np.arange(200, 207))
    assert np.all(pred > 0)


def test_catchment_rates_sum_to_one():
    counts = np.random.default_rng(2).poisson(2.0, size=(30, 4, 10)).astype(float)
    assert catchment_item_rates(counts, 28).sum() == pytest.approx(1.0)


@pytest.mark.parametrize("name", ["nearest", "single_ship", "milp"])
def test_policies_never_overdraw_inventory(name):
    cfg = Config()
    rng = np.random.default_rng(3)
    dm = make_demand_model(cfg, rng)
    orders = draw_day(cfg, dm, 5, rng)
    _, _, ship_cost = build_costs(cfg)
    inv = rng.integers(0, 4, size=(4, cfg.n_skus))
    assign, _ = POLICIES[name](orders, inv, ship_cost, lost_penalty=60.0, time_limit=5.0)
    used = np.zeros_like(inv)
    for (zone, skus), a in zip(orders, assign):
        assert len(a) == len(skus)
        for f, s in zip(a, skus):
            if f >= 0:
                used[f, s] += 1
    assert np.all(used <= inv)


def test_milp_no_worse_than_greedy_on_same_batch():
    """On a single batch, the optimizer's objective cannot be worse than a feasible greedy plan."""
    cfg = Config()
    rng = np.random.default_rng(4)
    dm = make_demand_model(cfg, rng)
    orders = draw_day(cfg, dm, 2, rng)
    _, _, ship_cost = build_costs(cfg)
    inv = rng.integers(0, 6, size=(4, cfg.n_skus))

    def objective(assign):
        total = 0.0
        for (zone, skus), a in zip(orders, assign):
            total += ship_cost[np.unique(a[a >= 0]), zone].sum() + 60.0 * (a < 0).sum()
        return total

    g, _ = POLICIES["single_ship"](orders, inv, ship_cost, lost_penalty=60.0)
    m, _ = POLICIES["milp"](orders, inv, ship_cost, lost_penalty=60.0, time_limit=20.0, rel_gap=0.0)
    assert objective(m) <= objective(g) + 1e-6


def test_simulation_is_reproducible_and_paired():
    a, _ = run_simulation(SMALL, "single_ship", seed=7)
    b, _ = run_simulation(SMALL, "single_ship", seed=7)
    assert a == b
    c, _ = run_simulation(SMALL, "nearest", seed=7)
    assert c["orders"] == a["orders"]          # same demand under every policy


def test_simulation_metrics_in_valid_ranges():
    s, daily = run_simulation(SMALL, "milp", seed=5)
    assert 0 <= s["fill_rate"] <= 1
    assert 0 <= s["single_package_rate"] <= 1
    assert s["shipments_per_order"] >= 0
    assert (daily.lost_items >= 0).all()
