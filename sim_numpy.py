import numpy as np

R  = 0.02    # population growth per year
D  = 15.0    # how fast people spread, km^2 per year
DX = 10.0    # size of one square, km
DT = 1.0     # one step = 1 year

def make_test_map(n=512):
    land = np.ones((n, n), dtype=np.float32)
    land[0, :] = land[-1, :] = land[:, 0] = land[:, -1] = 0   # sea around the edge
    land[n//4 : n//4 + n//16, n//4 : 3*n//4] = 0              # a sea in the way
    return land

def make_start(land):
    n = land.shape[0]
    u = np.zeros_like(land)
    u[n//2 - 2 : n//2 + 3, n//2 - 2 : n//2 + 3] = 1.0         # first people
    return u * land

def step(u, land):
    a = np.float32(D * DT / DX**2)
    g = np.float32(R * DT)
    c, m = u[1:-1, 1:-1], land[1:-1, 1:-1]
    spread = (land[:-2, 1:-1] * (u[:-2, 1:-1] - c)
            + land[2:, 1:-1]  * (u[2:, 1:-1]  - c)
            + land[1:-1, :-2] * (u[1:-1, :-2] - c)
            + land[1:-1, 2:]  * (u[1:-1, 2:]  - c))
    new = u.copy()
    new[1:-1, 1:-1] = c + m * (a * spread + g * c * (1 - c))
    return new

def run(u, land, steps):
    for _ in range(steps):
        u = step(u, land)
    return u
