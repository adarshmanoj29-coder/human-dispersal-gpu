"""Makes sites.csv from Table S1 of Pinhasi, Fort and Ammerman (2005), CC BY."""
import os, urllib.request
import pandas as pd

URL = ("https://journals.plos.org/plosbiology/article/file"
       "?type=supplementary&id=10.1371/journal.pbio.0030410.st001")

if __name__ == "__main__":
    if not os.path.exists("sites.xls"):
        urllib.request.urlretrieve(URL, "sites.xls")
    raw = pd.read_excel("sites.xls", header=None)
    raw = raw[raw[0] == "SITE"]
    sites = pd.DataFrame({
        "site": raw[3], "country": raw[5],
        "lat": pd.to_numeric(raw[1], errors="coerce"),
        "lon": pd.to_numeric(raw[2], errors="coerce"),
        "years_ago": pd.to_numeric(raw[11], errors="coerce"),     # calibrated date
    }).dropna(subset=["lat", "lon", "years_ago"])
    arabia = (sites.lat < 28) | ((sites.lat < 30.9) & (sites.lon > 45))
    sites[~arabia].to_csv("sites.csv", index=False)
