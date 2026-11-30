import numpy as np
import pandas as pd

cols = ["start_iso", "end_iso", "N", "Mc", "b", "Years"]


def to_naive(x):
    return pd.to_datetime(x, utc=True, errors="coerce").dt.tz_convert(None)


def write_mc_table(table, path):
    """Write a completeness table as comma separated text with columns start_iso, end_iso, N, Mc, b, Years."""
    t = pd.DataFrame({"start_iso": table["start_iso"], "end_iso": table["end_iso"],
                      "N": table["n_events"], "Mc": table["mc"],
                      "b": table["b"], "Years": table["years"]})
    t.to_csv(path, index=False, na_rep="nan", float_format="%.4f")


def read_mc_table(path):
    """Read a completeness table written by `write_mc_table`."""
    t = pd.read_csv(path, sep=None, engine="python", comment="#")
    t.columns = [c.strip() for c in t.columns]
    return t[cols]


def assign_mc_to_events(events, table):
    """
    Tag each event with the completeness of the window that contains it.

    Parameters
    ----------
    events : DataFrame with 'time'.
    table : DataFrame from `mc_by_period` or `read_mc_table`.

    Returns
    -------
    DataFrame
        Copy of `events` with `mc_window`, `mc_window_index` (-1 outside
        every window) and `tc_years`, the window length.
    """
    t = table.rename(columns={"Mc": "mc", "Years": "years"}).reset_index(drop=True)
    t0 = to_naive(t["start_iso"]).to_numpy()
    t1 = to_naive(t["end_iso"]).to_numpy()
    time = to_naive(pd.Series(events["time"].to_numpy())).to_numpy()
    out = events.copy()
    idx = np.full(len(out), -1)
    for k in range(len(t)):
        idx[(time >= t0[k]) & (time < t1[k])] = k
    ok = idx >= 0
    out["mc_window_index"] = idx
    out["mc_window"] = np.where(ok, t["mc"].to_numpy(float)[np.where(ok, idx, 0)], np.nan)
    out["tc_years"] = np.where(ok, t["years"].to_numpy(float)[np.where(ok, idx, 0)], np.nan)
    return out


def bvalue(mags, mc, dm=0.1):
    return np.log10(np.e) / (mags.mean() - (mc - dm / 2))


def gft(mags, mc, dm=0.1):
    """Goodness of fit, in percent, of a GR law above `mc` (Wiemer & Wyss 2000)."""
    m = mags[mags >= mc - 1e-9]
    if len(m) < 20:
        return np.nan, np.nan
    b = bvalue(m, mc, dm)
    bins = np.round(np.arange(mc, m.max() + dm / 2, dm), 4)
    obs = np.array([((m >= x - 1e-9)).sum() for x in bins], float)
    a = np.log10(len(m)) + b * mc
    syn = 10 ** (a - b * bins)
    return 100.0 - 100.0 * np.abs(obs - syn).sum() / obs.sum(), b


def mc_by_period(events, windows, *, dm=0.1, step=0.1, mmin=0.5, nmin=50, level=95, fallback=90):
    """
    Estimate completeness magnitude per time window.

    Mc is the lowest tested magnitude whose goodness-of-fit reaches `level`
    percent, else `fallback`, else the maximum curvature value plus 0.2.

    Parameters
    ----------
    events : DataFrame with 'time' and 'mag'.
    windows : list of (start, end) timestamps.

    Returns
    -------
    DataFrame with window_index, start_iso, end_iso, n_events, mc, b, years,
    mcs_tested and p_values (goodness-of-fit fractions).
    """
    time = to_naive(events["time"].reset_index(drop=True))
    mag = events["mag"].reset_index(drop=True).to_numpy(float)
    rows = []
    for k, (s, e) in enumerate(windows):
        s, e = pd.Timestamp(s), pd.Timestamp(e)
        m = mag[((time >= s) & (time < e)).to_numpy() & np.isfinite(mag)]
        yrs = (e - s).total_seconds() / (365.25 * 86400)
        row = dict(window_index=k, start_iso=s.isoformat(), end_iso=e.isoformat(),
                   n_events=len(m), mc=np.nan, b=np.nan, years=yrs, mcs_tested=[], p_values=[])
        if len(m) >= nmin:
            grid = np.round(np.arange(max(mmin, m.min()), m.max() - 1.0, step), 4)
            r = np.array([gft(m, x, dm)[0] for x in grid])
            ok = np.isfinite(r)
            row["mcs_tested"] = grid[ok].tolist()
            row["p_values"] = (r[ok] / 100).tolist()
            for lim in (level, fallback):
                hit = np.nonzero(ok & (r >= lim))[0]
                if hit.size:
                    row["mc"] = float(grid[hit[0]])
                    break
            else:
                h, ed = np.histogram(m, bins=np.arange(m.min() - dm / 2, m.max() + dm, dm))
                row["mc"] = float(round(ed[h.argmax()] + dm / 2 + 0.2, 4))
            mm = m[m >= row["mc"] - 1e-9]
            if len(mm) >= 2:
                row["b"] = float(bvalue(mm, row["mc"], dm))
        rows.append(row)
    return pd.DataFrame(rows)
