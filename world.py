import json, os, urllib.request
import numpy as np
from PIL import Image, ImageDraw

URL = ("https://raw.githubusercontent.com/nvkelso/natural-earth-vector/"
       "master/geojson/ne_50m_land.geojson")
EARTH = 6371.0             # radius of the Earth, km
LAT0, LON0 = 25.0, 60.0    # centre of our map

def to_map(lon, lat, n, dx):
    """Turn longitude/latitude into column/row.
    Equal-area projection (Lambert), so every square covers the same area."""
    lon, lat = np.radians(lon), np.radians(lat)
    la0, lo0 = np.radians(LAT0), np.radians(LON0)
    cos_c = np.sin(la0)*np.sin(lat) + np.cos(la0)*np.cos(lat)*np.cos(lon - lo0)
    k = np.sqrt(2 / np.maximum(1 + cos_c, 1e-9))
    x = EARTH * k * np.cos(lat) * np.sin(lon - lo0)
    y = EARTH * k * (np.cos(la0)*np.sin(lat) - np.sin(la0)*np.cos(lat)*np.cos(lon - lo0))
    return n / 2 + x / dx, n / 2 - y / dx

def make_world(n=2048, dx=10.0):
    if not os.path.exists("land.geojson"):
        urllib.request.urlretrieve(URL, "land.geojson")
    img = Image.new("L", (n, n), 0)
    draw = ImageDraw.Draw(img)
    for f in json.load(open("land.geojson"))["features"]:
        g = f["geometry"]
        polys = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
        for poly in polys:
            for k, ring in enumerate(poly):          # first ring = land, others = lakes
                p = np.array(ring)[:, :2]
                col, row = to_map(p[:, 0], p[:, 1], n, dx)
                draw.polygon(list(zip(col.tolist(), row.tolist())), fill=1 if k == 0 else 0)
    land = np.array(img, dtype=np.float32)
    land[0, :] = land[-1, :] = land[:, 0] = land[:, -1] = 0
    return land
