"""Geography: distances, shipment cost, and transit time between FCs and zones."""
import numpy as np
from .config import FC_COORDS, ZONE_COORDS, Config


def haversine_miles(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise great-circle distance in miles. a: (n,2), b: (m,2) as lat/lon degrees."""
    lat1, lon1 = np.radians(a[:, 0])[:, None], np.radians(a[:, 1])[:, None]
    lat2, lon2 = np.radians(b[:, 0])[None, :], np.radians(b[:, 1])[None, :]
    h = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 2 * 3958.8 * np.arcsin(np.sqrt(h))


def build_costs(cfg: Config):
    """Return (miles, transit_days, ship_cost), each shaped (n_fc, n_zone).

    ship_cost = base + per-mile * miles + delay_cost * transit_days (per shipment).
    """
    miles = haversine_miles(FC_COORDS, ZONE_COORDS)
    transit = 1.0 + np.ceil(miles / cfg.miles_per_transit_day)
    ship_cost = cfg.ship_base + cfg.ship_per_mile * miles + cfg.delay_cost_per_day * transit
    return miles, transit, ship_cost
