"""Time for one simulation of 9,000 years on the map of Europe (median of 3)."""
import time
import numpy as np
from europe import make_europe, make_move
from spread import simulate

if __name__ == "__main__":
    grow, _ = make_europe()
    move = make_move(grow, sea=1, north=0)
    seconds = {}
    for name, gpu in [("GPU", True), ("C", False)]:
        simulate((35.87, 38.40), grow, move, years=10, gpu=gpu)      # warm-up
        times = []
        for _ in range(3):
            t0 = time.perf_counter()
            simulate((35.87, 38.40), grow, move, gpu=gpu)
            times.append(time.perf_counter() - t0)
        seconds[name] = np.median(times)
        print(name, round(seconds[name], 2), "s")
    print("GPU is", round(seconds["C"] / seconds["GPU"], 1), "times faster")
