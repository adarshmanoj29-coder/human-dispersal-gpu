"""Simulates 15,000 years on a real map and draws when people arrive."""
import os, time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from backends import HERE, run_c, run_cuda
from sim_numpy import DX
from world import make_world, to_map

YEARS, CHUNK = 15000, 100

if __name__ == "__main__":
    os.makedirs("docs", exist_ok=True)
    run = run_cuda if os.path.exists(os.path.join(HERE, "libsim_cuda.so")) else run_c
    land = make_world()
    col, row = to_map(36.0, 5.0, len(land), DX)       # start: southern Ethiopia
    r, c = int(row), int(col)
    u = np.zeros_like(land)
    u[r-2:r+3, c-2:c+3] = land[r-2:r+3, c-2:c+3]

    arrival = np.full(land.shape, np.nan, dtype=np.float32)
    t0 = time.time()
    for year in range(CHUNK, YEARS + 1, CHUNK):
        u = run(u, land, CHUNK)
        arrival[(u > 0.5) & np.isnan(arrival)] = year
    print(run.__name__, round(time.time() - t0, 1), "seconds for", YEARS, "years")

    plt.figure(figsize=(9, 9))
    plt.imshow(np.where(land > 0, 1.0, np.nan), cmap="Greys", vmin=0, vmax=4)
    im = plt.imshow(arrival, cmap="viridis_r")
    plt.contour(np.nan_to_num(arrival, nan=99999), levels=range(2000, YEARS, 2000),
                colors="white", linewidths=0.6)
    plt.plot(c, r, "r*", markersize=14)
    plt.colorbar(im, shrink=0.7, label="years after the start")
    plt.title("Simulated arrival time of people (start: East Africa)")
    plt.axis("off")
    plt.savefig("docs/arrival.png", dpi=150, bbox_inches="tight")
