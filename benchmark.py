"""Speed test: median of 3 runs for every map size, copy time to the GPU included."""
import csv, os, time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from backends import HERE, run_c, run_cuda, run_numpy
from sim_numpy import make_start, make_test_map

SIZES = [128, 256, 512, 1024, 2048, 4096]
VERSIONS = [("NumPy", run_numpy, 20), ("C", run_c, 200)]
if os.path.exists(os.path.join(HERE, "libsim_cuda.so")):
    VERSIONS.append(("GPU", run_cuda, 200))

def speed(func, n, steps, repeats=3):
    land = make_test_map(n)
    start = make_start(land)
    func(start, land, 1)                              # warm-up
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        func(start, land, steps)
        times.append(time.perf_counter() - t0)
    return n * n * steps / np.median(times) / 1e6     # million squares per second

if __name__ == "__main__":
    os.makedirs("docs", exist_ok=True)
    names = [v[0] for v in VERSIONS]
    rows = []
    print("map", *names)
    for n in SIZES:
        rows.append([n] + [speed(f, n, steps) for _, f, steps in VERSIONS])
        print(n, *[round(x) for x in rows[-1][1:]])
    with open("docs/benchmark.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["n"] + [name + "_Msquares_per_s" for name in names])
        w.writerows(rows)
    r = np.array(rows)
    plt.figure(figsize=(7, 5))
    for i, name in enumerate(names):
        plt.loglog(r[:, 0], r[:, i + 1], "o-", label=name)
    plt.xticks(SIZES, SIZES)
    plt.xlabel("map size (squares per side)")
    plt.ylabel("million squares per second")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.savefig("docs/benchmark.png", dpi=150, bbox_inches="tight")
