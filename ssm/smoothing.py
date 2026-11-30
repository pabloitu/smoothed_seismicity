import numpy as np
import pandas as pd

from .distances import R_EARTH_KM, gc_dist


def weights(events, *, mc_min=None, b_completeness=1.0, t_years=None):
    """
    Per-event weights for the SSM kernel sum.

    Two modes, picked automatically from the catalog columns:

    * If `events` has 'mc_window' and 'tc_years' (Mc-tagged catalog),
      the weight is the time-varying-completeness correction

          w_i = (1 / tc_i) * 10 ** (b_completeness * (mc_window_i - mc_min))

      `mc_min` defaults to the minimum non-NaN mc_window if not given.
      Pass `b_completeness=None` to disable the magnitude factor and
      keep only 1/tc. Events outside every window, or in a window with
      no Mc estimate, get NaN (skipped by `compute_ssm`). A short early
      window gives its few events large weights: check the printed
      largest single share.

    * Otherwise, all events get `1 / t_years`. `t_years` is inferred
      from the time range of the catalog if not given.

    Returns
    -------
    np.ndarray of shape (n_events,)
    """
    if {"mc_window", "tc_years"}.issubset(events.columns):
        tc = events["tc_years"].to_numpy(float)
        mc = events["mc_window"].to_numpy(float)
        if np.any(tc <= 0):
            raise ValueError("non-positive tc_years")
        w = 1.0 / tc
        if b_completeness is not None:
            if mc_min is None:
                if not np.any(np.isfinite(mc)):
                    raise ValueError("'mc_window' is all NaN; pass mc_min explicitly")
                mc_min = float(np.nanmin(mc))
            w = w * 10.0 ** (b_completeness * (mc - mc_min))
        bad = ~np.isfinite(w)
        if bad.any():
            print(f"weights: {bad.sum()} events outside every window or in a window "
                  f"without Mc get NaN weight (skipped by compute_ssm)")
        top = np.nanmax(w) / np.nansum(w) if np.any(~bad) else np.nan
        print(f"weights: mc-corrected, mc_min={mc_min}, median={np.nanmedian(w):.3e}, "
              f"largest single share={top:.3f}")
        return w

    if t_years is None:
        t = pd.to_datetime(events["time"], utc=True, errors="coerce")
        t_years = (t.max() - t.min()).total_seconds() / (365.25 * 86400)
    if t_years <= 0:
        raise ValueError("non-positive t_years")
    w = np.full(len(events), 1.0 / t_years)
    print(f"weights: uniform, T={t_years:.2f} yr")
    return w


def xyz(lon, lat):
    lo, la = np.radians(lon), np.radians(lat)
    return np.c_[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]


def adaptive_radii(events, *, n=25, min_km=5.0):
    """Per-event kernel radius = great-circle distance to the n-th nearest other event, floored at `min_km`."""
    from scipy.spatial import cKDTree

    n_ev = len(events)
    if n_ev < 2:
        raise ValueError("need >= 2 events")
    p = xyz(events["lon"].to_numpy(float), events["lat"].to_numpy(float))
    k = min(int(n), n_ev - 1)
    c = cKDTree(p).query(p, k=k + 1)[0][:, -1]
    r = np.maximum(2.0 * R_EARTH_KM * np.arcsin(np.clip(c / 2.0, 0.0, 1.0)), min_km)
    print(f"adaptive radii (n={n}): median={np.median(r):.1f} km, "
          f"range [{r.min():.1f}, {r.max():.1f}]")
    return r


def fixed_radii(n_events, *, sigma_km=25.0, min_km=5.0):
    """Constant kernel radius `sigma_km` per event, floored at `min_km`."""
    r = np.full(int(n_events), max(float(sigma_km), float(min_km)))
    print(f"fixed radii: {len(r)} events, sigma={sigma_km} km")
    return r


def compute_ssm(events, grid, *, weights, radii,
                max_dist_km=500.0, power=1.5, shape="power", chunk=100):
    """
    Smoothed seismicity sum on a regular grid.

    For each event i with weight w_i and kernel radius d_i, the
    contribution to grid cell j is

        K_ij = 1 / (r_ij**2 + d_i**2) ** power      (shape="power")
        K_ij = exp(-r_ij**2 / (2 d_i**2))            (shape="gauss")

    normalized over reachable cells (sum_j K_ij == 1 within the
    `max_dist_km` window) and scaled by w_i. The function returns the
    per-cell sum over all events. Events whose kernel reaches past the
    grid keep their whole weight inside it; use `edge_share` to see how
    much that matters.

    Parameters
    ----------
    events : DataFrame
        Must have 'lon' and 'lat'.
    grid : DataFrame
        Must have 'lon' and 'lat'.
    weights : array-like, length n_events
        Annual rate represented by each event (e.g. 1/T or Mc-corrected).
        Events with non-finite or zero weight are skipped.
    radii : array-like, length n_events
        Kernel radius (km) per event. Use `adaptive_radii` or `fixed_radii`.
    max_dist_km : float
        Distance cutoff used per-event for normalization.
    power : float
        Exponent of the power-law kernel.
    shape : {"power", "gauss"}
    chunk : int
        Events per vectorized block.

    Returns
    -------
    np.ndarray of shape (n_cells,)
        Sum of all event contributions per cell.
    """
    if not {"lon", "lat"}.issubset(grid.columns):
        raise ValueError("grid must have 'lon','lat'")
    if not (len(events) == len(weights) == len(radii)):
        raise ValueError(
            f"length mismatch: events={len(events)}, "
            f"weights={len(weights)}, radii={len(radii)}"
        )
    if shape not in ("power", "gauss"):
        raise ValueError(f"unknown shape: {shape}")

    lon_g = grid["lon"].to_numpy(float)
    lat_g = grid["lat"].to_numpy(float)
    w = np.asarray(weights, float)
    h = np.asarray(radii, float)
    ok = np.isfinite(w) & np.isfinite(h) & (w != 0.0)
    lon_e = events["lon"].to_numpy(float)[ok]
    lat_e = events["lat"].to_numpy(float)[ok]
    w, h = w[ok], h[ok]

    rates = np.zeros(len(grid), dtype=float)
    for a in range(0, w.size, chunk):
        s = slice(a, a + chunk)
        r = gc_dist(lon_e[s, None], lat_e[s, None], lon_g[None, :], lat_g[None, :])
        m = r <= max_dist_km
        hh = np.broadcast_to(h[s, None], r.shape)[m]
        k = np.zeros_like(r)
        if shape == "power":
            k[m] = 1.0 / np.maximum(r[m] ** 2 + hh ** 2, 1e-12) ** power
        else:
            k[m] = np.exp(-r[m] ** 2 / (2.0 * hh ** 2))
        t = k.sum(1, keepdims=True)
        rates += np.divide(k * w[s, None], t, out=np.zeros_like(k), where=t > 0).sum(0)

    print(f"ssm: {w.size}/{len(ok)} events, total rate {rates.sum():.3f}/yr, "
          f"non-zero cells {(rates > 0).sum()}/{len(rates)}")
    return rates


def grid_cells(grid, lon, lat):
    """Index of the grid cell holding each point, -1 outside the grid (cell size from the grid spacing)."""
    from scipy.spatial import cKDTree

    gl, ga = grid["lon"].to_numpy(float), grid["lat"].to_numpy(float)
    dx = np.median(np.diff(np.unique(np.round(gl, 8)))) if np.unique(gl).size > 1 else np.inf
    dy = np.median(np.diff(np.unique(np.round(ga, 8)))) if np.unique(ga).size > 1 else np.inf
    lon, lat = np.asarray(lon, float), np.asarray(lat, float)
    i = cKDTree(np.c_[gl, ga]).query(np.c_[lon, lat])[1]
    ok = (np.abs(gl[i] - lon) <= dx / 2 + 1e-9) & (np.abs(ga[i] - lat) <= dy / 2 + 1e-9)
    return np.where(ok, i, -1)


def spatial_loglik(rates, idx, w=None):
    """
    CSEP S-test log-likelihood of observed events, the forecast scaled to the
    observed count, without the count-factorial term: -N + sum n_j log(N p_j).

    idx are the cells of the events (-1 outside the grid, left out), w their
    weights (1 each by default).
    """
    idx = np.asarray(idx)
    w = np.ones(idx.size) if w is None else np.asarray(w, float)
    ok = idx >= 0
    n = np.bincount(idx[ok], w[ok], minlength=len(rates))
    N = n.sum()
    lam = N * np.asarray(rates, float) / np.sum(rates)
    u = n > 0
    if np.any(lam[u] <= 0):
        return -np.inf
    return float((n[u] * np.log(lam[u])).sum() - N)


def first_max(c, ll):
    """The candidate at the first local maximum of the log-likelihood, from the smallest candidate."""
    i = np.argsort(c)
    c, ll = np.asarray(c)[i], np.asarray(ll, float)[i]
    up = np.r_[True, ll[1:] >= ll[:-1]]
    down = np.r_[ll[:-1] >= ll[1:], True]
    return c[np.argmax(up & down)]


def edge_share(events, grid, *, weights, radii, pad_deg=1.0, **kw):
    """
    Share of the smoothed rate that falls outside the grid when the same
    field is computed on the grid's bounding box widened by `pad_deg`.
    A large share means the normalization over the grid piles that rate
    into the edge cells.
    """
    gl, ga = grid["lon"].to_numpy(float), grid["lat"].to_numpy(float)
    dx = np.median(np.diff(np.unique(np.round(gl, 8))))
    dy = np.median(np.diff(np.unique(np.round(ga, 8))))
    X, Y = np.meshgrid(np.arange(gl.min() - pad_deg, gl.max() + pad_deg + dx / 2, dx),
                       np.arange(ga.min() - pad_deg, ga.max() + pad_deg + dy / 2, dy))
    big = pd.DataFrame({"lon": X.ravel(), "lat": Y.ravel()})
    f = compute_ssm(events, big, weights=weights, radii=radii, **kw)
    inside = grid_cells(grid, big["lon"], big["lat"]) >= 0
    s = float(f[~inside].sum() / f.sum())
    print(f"edge share: {s:.3f} of the rate falls outside the grid")
    return s


def optimize_kernel(events, grid, *, split_date, kernel="adaptive",
                    candidates=None, min_km=5.0,
                    max_dist_km=500.0, power=1.5, shape="power",
                    event_weights=None, select="first", n_min=None):
    """
    Pick the spatial kernel by the CSEP S-test log-likelihood on a
    chronological train/test split.

    Splits `events` at `split_date`, smooths the training subset for each
    candidate, scales the forecast to the observed test count and scores
    the test events that fall inside the grid (events outside are left
    out, not moved to the nearest edge cell).

    Parameters
    ----------
    events : DataFrame with 'lon', 'lat', 'time'.
    grid : DataFrame with 'lon', 'lat' on a regular spacing.
    split_date : str or pd.Timestamp
        Training is `time < split_date`; testing is `time >= split_date`.
    kernel : {"adaptive", "fixed"}
        Adaptive uses `candidates` as `n_neighbors` (int);
        fixed uses `candidates` as `sigma_km` (float).
    candidates : sequence, optional
        Defaults: [5, 10, 15, 25, 50, 100] for adaptive,
        [10, 25, 50, 100] km for fixed.
    min_km, max_dist_km, power, shape : passed to the radii and `compute_ssm`.
    event_weights : array-like, optional
        One weight per event, used for the training kernel sum and for the
        test counts. Default: `weights(train)` and 1 per test event.
    select : {"first", "max"}
        "first" takes the first local maximum from the smallest candidate
        (the global one can sit on a flat tail), "max" the global maximum.
    n_min : float, optional
        Candidates below this are scored but not selected.

    Returns
    -------
    dict
        {"best", "scores": [(c, logL), ...], "uniform", "kernel", "n_train",
        "n_test", "n_test_outside"}; "uniform" is the logL of a uniform map.
    """
    if kernel not in ("adaptive", "fixed"):
        raise ValueError(f"unknown kernel: {kernel}")
    if select not in ("first", "max"):
        raise ValueError(f"unknown select: {select}")
    if candidates is None:
        candidates = [5, 10, 15, 25, 50, 100] if kernel == "adaptive" \
            else [10.0, 25.0, 50.0, 100.0]

    t = pd.to_datetime(events["time"], utc=True, errors="coerce")
    m = (t < pd.Timestamp(split_date, tz="UTC")).to_numpy()
    train = events[m].reset_index(drop=True)
    test = events[~m].reset_index(drop=True)
    if len(train) < 10 or len(test) < 10:
        raise ValueError(f"too few events: train={len(train)}, test={len(test)}")

    if event_weights is None:
        w, wt = weights(train), np.ones(len(test))
    else:
        ew = np.asarray(event_weights, float)
        if ew.size != len(events):
            raise ValueError("event_weights length must match events")
        w, wt = ew[m], ew[~m]

    idx = grid_cells(grid, test["lon"], test["lat"])
    n_out = int((idx < 0).sum())
    uni = spatial_loglik(np.ones(len(grid)), idx, wt)

    scores = []
    for c in candidates:
        if kernel == "adaptive":
            r = adaptive_radii(train, n=int(c), min_km=min_km)
        else:
            r = fixed_radii(len(train), sigma_km=float(c), min_km=min_km)
        rates = compute_ssm(train, grid, weights=w, radii=r,
                            max_dist_km=max_dist_km, power=power, shape=shape)
        ll = spatial_loglik(rates, idx, wt) if rates.sum() > 0 else -np.inf
        scores.append((c, ll))

    pool = [x for x in scores if n_min is None or x[0] >= n_min] or scores
    cs, ls = zip(*pool)
    best = first_max(cs, ls) if select == "first" else cs[int(np.argmax(ls))]
    best = type(candidates[0])(best)

    print(f"kernel scan ({kernel}, {shape}): split={split_date}, train={len(train)}, "
          f"test={len(test)} ({n_out} outside the grid), uniform logL = {uni:.2f}")
    for c, ll in scores:
        flag = " *" if c == best else ""
        if kernel == "adaptive":
            print(f"  n={c:>3}      logL = {ll:.2f}{flag}")
        else:
            print(f"  sigma={c:>5} km  logL = {ll:.2f}{flag}")

    return {"best": best, "scores": scores, "uniform": uni, "kernel": kernel,
            "n_train": len(train), "n_test": len(test), "n_test_outside": n_out}
