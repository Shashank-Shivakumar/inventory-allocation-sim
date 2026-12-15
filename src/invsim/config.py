"""Network, cost, and demand assumptions. Everything here is synthetic and editable."""
from dataclasses import dataclass, field
import numpy as np

# Four generic fulfillment centers (lat, lon). Not tied to any real company's network.
FC_NAMES = ["FC-West", "FC-Central", "FC-East", "FC-South"]
FC_COORDS = np.array([
    [39.5, -119.8],   # West
    [39.0, -94.6],    # Central
    [40.0, -76.3],    # East
    [33.4, -84.3],    # South
])

# Eight demand zones (lat, lon, share of national demand)
ZONE_NAMES = ["Pacific", "Mountain", "N-Central", "S-Central",
              "Great Lakes", "Southeast", "Mid-Atlantic", "Northeast"]
ZONE_COORDS = np.array([
    [37.0, -121.0], [39.5, -105.0], [44.5, -94.0], [31.5, -97.0],
    [42.0, -85.0], [32.5, -82.0], [39.5, -77.0], [42.5, -72.0],
])
ZONE_SHARE = np.array([0.17, 0.05, 0.08, 0.11, 0.14, 0.15, 0.16, 0.14])


@dataclass(frozen=True)
class Config:
    # --- horizon ---
    warmup_days: int = 28           # history used only to fit the forecast
    horizon_days: int = 42          # simulated days
    replen_every: int = 7           # days between replenishment events

    # --- demand ---
    n_skus: int = 40
    base_orders_per_day: float = 110.0
    weekly_amp: float = 0.18        # day-of-week seasonality strength
    trend_per_day: float = 0.002    # log-linear growth
    order_size_probs: tuple = (0.10, 0.25, 0.30, 0.35)   # sizes 2,3,4,5 items
    sku_zipf: float = 0.8           # SKU popularity skew
    zone_taste_sd: float = 0.35     # regional taste differences (log-normal sd)

    # --- supply ---
    supply_ratio: float = 1.10      # replenishment target / forecast demand
    forecast_share_window: int = 28  # trailing days for SKU-by-region demand shares

    # --- costs (illustrative) ---
    ship_base: float = 4.0           # $ per shipment
    ship_per_mile: float = 0.004     # $ per mile per shipment
    delay_cost_per_day: float = 1.5  # $ proxy for client-experience cost of slower transit
    lost_item_penalty: float = 60.0  # $ per item not fulfilled (lost margin + experience)
    miles_per_transit_day: float = 600.0

    # --- optimizer ---
    milp_time_limit: float = 10.0
    milp_rel_gap: float = 0.005
