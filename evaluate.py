"""Finds the best simulation and tests it on regions it has not seen."""
import glob, json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from europe import load_sites, make_europe, make_move
from scan import ORIGINS
from spread import HERE, simulate

grow, _ = make_europe()
sites = load_sites(grow)
real = sites.years_ago.values
files = [np.load(f) for f in sorted(glob.glob("results/sea_*.npz"))]
names = np.concatenate([f["names"] for f in files])
values = np.concatenate([f["values"] for f in files])
arrivals = np.concatenate([f["arrivals"] for f in files])
reached = (arrivals >= 0).all(axis=1)            # worlds that reach every site
names, values, arrivals = names[reached], values[reached], arrivals[reached]

def km_from(origin):
    la, lo = np.radians(sites.lat.values), np.radians(sites.lon.values)
    a, b = np.radians(origin)
    cos = np.sin(a)*np.sin(la) + np.cos(a)*np.cos(la)*np.cos(lo - b)
    return 6371 * np.arccos(np.clip(cos, -1, 1))
distances = [km_from(o) for o in ORIGINS.values()]

def fit_simulation(use):
    start = (real[use] + arrivals[:, use]).mean(axis=1)
    error = np.sqrt(((real[use] + arrivals[:, use] - start[:, None])**2).mean(axis=1))
    best = int(error.argmin())
    return best, start[best], error

def fit_line(use):
    fits = [np.polyfit(d[use], real[use], 1) for d in distances]
    error = [np.sqrt(((np.polyval(f, d[use]) - real[use])**2).mean()) for f, d in zip(fits, distances)]
    best = int(np.argmin(error))
    return distances[best], fits[best], error[best]

def hidden_regions(repeats=20, seed=0):
    """Hides whole 5 x 5 degree regions, fits without them, predicts them."""
    block = np.floor(sites.lat / 5).astype(int) * 1000 + np.floor(sites.lon / 5).astype(int)
    regions, region = np.unique(block, return_inverse=True)
    rng = np.random.default_rng(seed)
    sim, line = np.zeros(len(real)), np.zeros(len(real))
    for _ in range(repeats):
        fold = (rng.permutation(len(regions)) % 10)[region]
        for k in range(10):
            test, train = fold == k, fold != k
            best, start, _ = fit_simulation(train)
            sim[test] += (start - arrivals[best][test] - real[test])**2 / repeats
            km, f, _ = fit_line(train)
            line[test] += (np.polyval(f, km[test]) - real[test])**2 / repeats
    gain = []
    for _ in range(5000):
        pick = np.concatenate([np.where(region == b)[0]
                               for b in rng.integers(0, len(regions), len(regions))])
        gain.append(np.sqrt(line[pick].mean()) - np.sqrt(sim[pick].mean()))
    return np.sqrt(sim.mean()), np.sqrt(line.mean()), np.percentile(gain, [2.5, 97.5])

def neighbour_scatter(max_km=50):
    """How much sites close to each other disagree: no smooth model can do better."""
    la, lo = np.radians(sites.lat.values), np.radians(sites.lon.values)
    p = 6371 * np.c_[np.cos(la)*np.cos(lo), np.cos(la)*np.sin(lo), np.sin(la)]
    d = np.sqrt(((p[:, None] - p[None])**2).sum(-1))
    i, j = np.where(np.triu(d <= max_km, 1))
    return np.sqrt(((real[i] - real[j])**2).mean() / 2)

if __name__ == "__main__":
    everything = np.ones(len(real), bool)
    best, start, error = fit_simulation(everything)
    sim, line, ci = hidden_regions()
    result = {
        "simulations": int(len(reached)), "sites": int(len(real)),
        "best": {"origin": str(names[best]), "sea": float(values[best][0]), "D": float(values[best][1]),
                 "start_years_ago": round(float(start)), "error": round(float(error[best]))},
        "best_per_origin": {n: round(float(error[names == n].min())) for n in ORIGINS if (names == n).any()},
        "straight_line_error": round(float(fit_line(everything)[2])),
        "hidden_regions": {"simulation": round(float(sim)), "straight_line": round(float(line)),
                           "gain_95_percent": [round(float(c)) for c in ci]},
        "neighbour_scatter": round(float(neighbour_scatter())),
    }
    print(json.dumps(result, indent=2))
    os.makedirs("docs", exist_ok=True)
    json.dump(result, open("docs/results.json", "w"), indent=2)

    sea, D, north = values[best]
    gpu = os.path.exists(os.path.join(HERE, "libspread_cuda.so"))
    a = simulate(ORIGINS[str(names[best])], grow, make_move(grow, sea, north), D=D, years=10000, gpu=gpu)
    show = np.where((grow > 0) & (a >= 0), start - a, np.nan)
    lim = dict(cmap="viridis", vmin=5000, vmax=start)
    plt.figure(figsize=(10, 9))
    plt.imshow(np.where(grow > 0, 1.0, np.nan), cmap="Greys", vmin=0, vmax=4)
    im = plt.imshow(show, **lim)
    plt.scatter(sites.col, sites.row, c=real, s=22, edgecolors="white", linewidths=0.5, **lim)
    plt.colorbar(im, label="years ago", shrink=0.7)
    plt.title("Arrival of farming: best simulation (map) and archaeological sites (dots)")
    plt.axis("off")
    plt.savefig("docs/farming.png", dpi=130, bbox_inches="tight")
