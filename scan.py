"""Runs many simulations and saves the arrival time at every site.
Every sea value makes its own file, so a cluster can run them side by side."""
import argparse, os, time
import numpy as np
from europe import load_sites, make_europe, make_move
from spread import HERE, simulate

ORIGINS = {"Abu Hureyra": (35.87, 38.40), "Jericho": (31.88, 35.45), "Cayonu": (38.23, 39.65),
           "Catal Hoyuk": (37.65, 32.82), "Ali Kosh": (32.42, 47.25)}

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sea", type=float, nargs="+", default=[10, 20, 40, 80])
    p.add_argument("--D", type=float, nargs="+", default=[2, 3, 4, 6])
    p.add_argument("--north", type=float, default=0.4)
    p.add_argument("--years", type=int, default=10000)
    args = p.parse_args()

    gpu = os.path.exists(os.path.join(HERE, "libspread_cuda.so"))
    os.makedirs("results", exist_ok=True)
    grow, _ = make_europe()
    sites = load_sites(grow)
    for sea in args.sea:
        t0 = time.time()
        move = make_move(grow, sea, args.north)
        names, values, arrivals = [], [], []
        for D in args.D:
            for name, origin in ORIGINS.items():
                a = simulate(origin, grow, move, D=D, years=args.years, gpu=gpu)
                names.append(name)
                values.append((sea, D, args.north))
                arrivals.append(a[sites.row, sites.col])
        np.savez(f"results/sea_{sea:g}.npz", names=names, values=values, arrivals=arrivals)
        print(f"sea {sea:g}: {len(names)} simulations in {time.time() - t0:.0f} s", flush=True)
