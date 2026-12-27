"""Runs one simulation and returns the arrival year of every square (-1 = never)."""
import ctypes, os
import numpy as np
from europe import DX, to_land_cell

HERE = os.path.dirname(os.path.abspath(__file__))
F = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")

def _load(file_name, function_name):
    f = getattr(ctypes.CDLL(os.path.join(HERE, file_name)), function_name)
    f.argtypes = [F, F, F, F, ctypes.c_int, ctypes.c_int] + [ctypes.c_float] * 3
    f.restype = ctypes.c_int
    return f

def simulate(origin, grow, move, D=15.0, R=0.02, years=9000, gpu=True):
    """origin: (lat, lon). D: km^2 per year. R: growth per year."""
    dt = 1.0
    while D * float(move.max())**2 * dt / DX**2 > 0.24:             # larger steps would be unstable
        dt /= 2
    r, c = (int(v[0]) for v in to_land_cell([origin[0]], [origin[1]], grow))
    start = np.zeros_like(grow)
    start[r-2:r+3, c-2:c+3] = grow[r-2:r+3, c-2:c+3]
    arrival = np.where(start > 0, 0, -1).astype(np.float32)
    f = _load("libspread_cuda.so", "spread_cuda") if gpu else _load("libspread_c.so", "spread_c")
    if f(start, move, grow, arrival, len(grow), int(years / dt), D * dt / DX**2, R * dt, dt):
        raise RuntimeError("simulation failed")
    return arrival
