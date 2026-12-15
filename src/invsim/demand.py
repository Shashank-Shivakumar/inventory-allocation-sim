"""Synthetic demand generator: orders with zone, size, and SKU lines."""
from dataclasses import dataclass
import numpy as np
from .config import Config, ZONE_SHARE


@dataclass
class DemandModel:
    sku_pop: np.ndarray        # (n_skus,) base popularity, sums to 1
    zone_taste: np.ndarray     # (n_zone, n_skus) zone-specific SKU probabilities, rows sum to 1


def make_demand_model(cfg: Config, rng: np.random.Generator) -> DemandModel:
    ranks = np.arange(1, cfg.n_skus + 1)
    pop = 1.0 / ranks ** cfg.sku_zipf
    pop = rng.permutation(pop / pop.sum())
    taste = pop[None, :] * rng.lognormal(0.0, cfg.zone_taste_sd, size=(len(ZONE_SHARE), cfg.n_skus))
    taste = taste / taste.sum(axis=1, keepdims=True)
    return DemandModel(sku_pop=pop, zone_taste=taste)


def expected_orders(cfg: Config, day_index: int) -> float:
    """Expected orders for a day index (0 = first warm-up day)."""
    dow = np.sin(2 * np.pi * (day_index % 7) / 7.0)
    return cfg.base_orders_per_day * np.exp(cfg.trend_per_day * day_index) * (1 + cfg.weekly_amp * dow)


def draw_day(cfg: Config, dm: DemandModel, day_index: int, rng: np.random.Generator):
    """Return list of orders; each order is (zone, np.array of sku ids)."""
    n = rng.poisson(expected_orders(cfg, day_index))
    zones = rng.choice(len(ZONE_SHARE), size=n, p=ZONE_SHARE)
    sizes = rng.choice([2, 3, 4, 5], size=n, p=cfg.order_size_probs)
    orders = []
    for z, k in zip(zones, sizes):
        skus = rng.choice(cfg.n_skus, size=k, replace=False, p=dm.zone_taste[z])
        orders.append((int(z), skus))
    return orders


def generate_demand(cfg: Config, dm: DemandModel, rng: np.random.Generator):
    """Generate warm-up + horizon days of orders. Returns list indexed by day."""
    total = cfg.warmup_days + cfg.horizon_days
    return [draw_day(cfg, dm, d, rng) for d in range(total)]
