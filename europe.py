"""Map of Europe and the Near East, and the farming sites on it."""
import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt
import world

world.LAT0, world.LON0 = 45.0, 18.0      # centre of the map
N, DX = 640, 10.0                        # 640 x 640 squares of 10 km

def make_europe(boat_km=50):
    """grow: 1 on land. move: 1 on land and on sea close to a coast."""
    grow = world.make_world(N, DX)
    km_to_land = distance_transform_edt(grow == 0) * DX
    move = (km_to_land <= boat_km).astype(np.float32)
    move[0] = move[-1] = move[:, 0] = move[:, -1] = 0
    return grow, move

def to_land_cell(lat, lon, grow):
    """Row and column of the nearest land square."""
    col, row = world.to_map(np.asarray(lon, float), np.asarray(lat, float), N, DX)
    row, col = np.floor(row).astype(int), np.floor(col).astype(int)
    nearest = distance_transform_edt(grow == 0, return_distances=False, return_indices=True)
    return nearest[0][row, col], nearest[1][row, col]

def load_sites(grow, file="sites.csv"):
    s = pd.read_csv(file)
    col, row = world.to_map(s.lon.values, s.lat.values, N, DX)
    s = s[(col > 3) & (col < N - 3) & (row > 3) & (row < N - 3)].reset_index(drop=True)
    s["row"], s["col"] = to_land_cell(s.lat, s.lon, grow)
    return s

def latitudes():
    """Latitude of every square (the projection, backwards)."""
    row, col = np.mgrid[0:N, 0:N]
    x, y = (col + 0.5 - N / 2) * DX, (N / 2 - row - 0.5) * DX
    rho = np.hypot(x, y) + 1e-9
    c = 2 * np.arcsin(np.clip(rho / (2 * world.EARTH), 0, 1))
    la0 = np.radians(world.LAT0)
    return np.degrees(np.arcsin(np.cos(c) * np.sin(la0) + y * np.sin(c) * np.cos(la0) / rho))

def make_move(grow, sea=1.0, north=0.0, boat_km=50):
    """How easily people move, compared with normal land.
    sea:   how many times faster D is on the sea near a coast
    north: how much D drops between 45 and 55 degrees north (0.4 = by 40 %)"""
    speed = np.where(grow > 0, 1.0, sea)
    speed[distance_transform_edt(grow == 0) * DX > boat_km] = 0
    speed *= 1 - north * np.clip((latitudes() - 45) / 10, 0, 1)
    speed[0] = speed[-1] = speed[:, 0] = speed[:, -1] = 0
    return np.sqrt(speed).astype(np.float32)     # the kernel multiplies two neighbours
