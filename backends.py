"""One function per version. All three take and return the same arrays."""
import ctypes, os
import numpy as np
from sim_numpy import D, DT, DX, R, run as run_numpy

HERE = os.path.dirname(os.path.abspath(__file__))
FLOATS = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
TYPES = [FLOATS, FLOATS, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float]

def _load(file_name, function_name):
    f = getattr(ctypes.CDLL(os.path.join(HERE, file_name)), function_name)
    f.argtypes = TYPES
    return f

def run_c(u, land, steps):
    f = _load("libsim_c.so", "run_c")
    f.restype = None
    u = u.copy()
    f(u, land, len(u), steps, D * DT / DX**2, R * DT)
    return u

def run_cuda(u, land, steps):
    f = _load("libsim_cuda.so", "run_cuda")
    f.restype = ctypes.c_int
    u = u.copy()
    if f(u, land, len(u), steps, D * DT / DX**2, R * DT) != 0:
        raise RuntimeError("GPU run failed")
    return u
