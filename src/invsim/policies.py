"""Order allocation policies.

Each policy takes the day's orders and current inventory and returns, for each order,
an integer array (one entry per item line) giving the FC index that ships the item, or
-1 when the item cannot be fulfilled. Policies never mutate the caller's inventory.
"""
import time
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import coo_matrix

Orders = list  # list[(zone:int, skus:np.ndarray)]


def nearest_policy(orders: Orders, inv: np.ndarray, ship_cost: np.ndarray, **_):
    """Item-by-item: ship each item from the cheapest FC that has it. Ignores splits."""
    work = inv.copy()
    out = []
    for zone, skus in orders:
        pref = np.argsort(ship_cost[:, zone])
        assign = np.full(len(skus), -1, dtype=int)
        for j, s in enumerate(skus):
            for f in pref:
                if work[f, s] > 0:
                    work[f, s] -= 1
                    assign[j] = f
                    break
        out.append(assign)
    return out, {}


def single_ship_policy(orders: Orders, inv: np.ndarray, ship_cost: np.ndarray, **_):
    """Rule of thumb many teams start with: ship the whole order from the cheapest FC
    that can fill it completely; otherwise fall back to item-by-item."""
    work = inv.copy()
    out = []
    for zone, skus in orders:
        pref = np.argsort(ship_cost[:, zone])
        chosen = next((f for f in pref if np.all(work[f, skus] > 0)), None)
        if chosen is not None:
            work[chosen, skus] -= 1
            out.append(np.full(len(skus), chosen, dtype=int))
            continue
        assign = np.full(len(skus), -1, dtype=int)
        for j, s in enumerate(skus):
            for f in pref:
                if work[f, s] > 0:
                    work[f, s] -= 1
                    assign[j] = f
                    break
        out.append(assign)
    return out, {}


def milp_policy(orders: Orders, inv: np.ndarray, ship_cost: np.ndarray, *,
                lost_penalty: float, time_limit: float = 10.0, rel_gap: float = 0.005,
                scarcity_weight: float = 0.0, **_):
    """Jointly assign every item line in the day's batch, minimizing
    shipment cost (per package) + lost-item penalty, subject to FC inventory.

    Variables: x[k,f] item line k ships from FC f; lost[k]; y[o,f] order o uses FC f.
    scarcity_weight > 0 adds a small cost to drawing down thin stock, which stops the
    daily optimizer from spending inventory a nearby FC will need tomorrow.
    """
    n_fc = inv.shape[0]
    lines = [(o, zone, int(s)) for o, (zone, skus) in enumerate(orders) for s in skus]
    K, O = len(lines), len(orders)
    if K == 0:
        return [np.array([], dtype=int) for _ in orders], {"solve_s": 0.0, "status": 0}

    nx, nl = K * n_fc, K
    def xi(k, f): return k * n_fc + f
    def li(k): return nx + k
    def yi(o, f): return nx + nl + o * n_fc + f
    nvar = nx + nl + O * n_fc

    c = np.zeros(nvar)
    line_sku = np.array([l[2] for l in lines])
    for k, (o, zone, s) in enumerate(lines):
        c[li(k)] = lost_penalty
        if scarcity_weight > 0:
            for f in range(n_fc):
                c[xi(k, f)] = scarcity_weight / (1.0 + inv[f, s])
    for o, (zone, _) in enumerate(orders):
        for f in range(n_fc):
            c[yi(o, f)] = ship_cost[f, zone]

    rows, cols, vals = [], [], []
    lb, ub = [], []
    r = 0
    # each line shipped exactly once or lost
    for k in range(K):
        for f in range(n_fc):
            rows.append(r); cols.append(xi(k, f)); vals.append(1.0)
        rows.append(r); cols.append(li(k)); vals.append(1.0)
        lb.append(1.0); ub.append(1.0); r += 1
    # inventory by (f, sku)
    by_sku = {}
    for k, s in enumerate(line_sku):
        by_sku.setdefault(int(s), []).append(k)
    for s, ks in by_sku.items():
        for f in range(n_fc):
            for k in ks:
                rows.append(r); cols.append(xi(k, f)); vals.append(1.0)
            lb.append(-np.inf); ub.append(float(inv[f, s])); r += 1
    # x[k,f] <= y[o,f]
    for k, (o, zone, s) in enumerate(lines):
        for f in range(n_fc):
            rows.append(r); cols.append(xi(k, f)); vals.append(1.0)
            rows.append(r); cols.append(yi(o, f)); vals.append(-1.0)
            lb.append(-np.inf); ub.append(0.0); r += 1

    A = coo_matrix((vals, (rows, cols)), shape=(r, nvar)).tocsr()
    t0 = time.perf_counter()
    res = milp(c, constraints=LinearConstraint(A, lb, ub),
               integrality=np.ones(nvar), bounds=Bounds(0, 1),
               options={"time_limit": time_limit, "mip_rel_gap": rel_gap})
    elapsed = time.perf_counter() - t0

    if res.x is None:   # solver failed: fall back so the simulation never stalls
        out, _ = single_ship_policy(orders, inv, ship_cost)
        return out, {"solve_s": elapsed, "status": res.status, "fallback": True}

    xs = res.x[:nx].reshape(K, n_fc)
    chosen = np.where(xs.max(axis=1) > 0.5, xs.argmax(axis=1), -1)
    out, idx = [], 0
    for o, (zone, skus) in enumerate(orders):
        out.append(chosen[idx: idx + len(skus)].astype(int))
        idx += len(skus)
    return out, {"solve_s": elapsed, "status": res.status, "fallback": False}


POLICIES = {
    "nearest": nearest_policy,
    "single_ship": single_ship_policy,
    "milp": milp_policy,
}
