"""Compares a simulation with the real dates of the farming sites."""
import numpy as np

def compare(arrival, sites):
    """Best start date, error of every site and typical error, all in years.
    Error above 0: farming really arrived earlier than in the simulation."""
    sim = arrival[sites.row, sites.col]
    real = sites.years_ago.values
    ok = sim >= 0
    start = (real[ok] + sim[ok]).mean()      # start date that fits best
    error = np.where(ok, real - (start - sim), np.nan)
    return start, error, float(np.sqrt(np.nanmean(error**2)))

def straight_line(origin, sites):
    """The simplest alternative: arrival depends only on distance from the start."""
    la, lo = np.radians(sites.lat.values), np.radians(sites.lon.values)
    a, b = np.radians(origin)
    cos = np.sin(a)*np.sin(la) + np.cos(a)*np.cos(la)*np.cos(lo - b)
    km = 6371 * np.arccos(np.clip(cos, -1, 1))
    slope, base = np.polyfit(km, sites.years_ago.values, 1)
    error = sites.years_ago.values - (base + slope * km)
    return -1 / slope, float(np.sqrt((error**2).mean()))
