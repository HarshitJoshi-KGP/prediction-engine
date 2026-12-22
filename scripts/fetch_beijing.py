#!/usr/bin/env python
"""Download real hourly air-quality data and build one CSV per monitoring station.

Source: Chen, S. (2017). Beijing Multi-Site Air Quality. UCI Machine Learning
Repository. https://doi.org/10.24432/C5RK5G (hourly, March 2013 to February 2017).

Usage:
    python scripts/fetch_beijing.py                       # Aotizhongxin
    python scripts/fetch_beijing.py --station Dingling
    python scripts/fetch_beijing.py --station all
"""

import argparse
import io
import os
import sys
import urllib.request
import zipfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pandas as pd

from mixreg.data import prepare_beijing

URL = "https://archive.ics.uci.edu/static/public/501/beijing+multi+site+air+quality+data.zip"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--station", default="Aotizhongxin", help="station name, or 'all'")
    ap.add_argument("--out", default="data")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    print("downloading", URL)
    with urllib.request.urlopen(URL, timeout=120) as r:
        outer = zipfile.ZipFile(io.BytesIO(r.read()))
    inner_name = next(n for n in outer.namelist() if n.endswith(".zip"))
    inner = zipfile.ZipFile(io.BytesIO(outer.read(inner_name)))
    files = {n.split("/")[-1].split("_")[2]: n for n in inner.namelist() if n.endswith(".csv")}

    wanted = sorted(files) if a.station == "all" else [a.station]
    unknown = [s for s in wanted if s not in files]
    if unknown:
        raise SystemExit(f"unknown station {unknown[0]!r}. Choose from: {', '.join(sorted(files))}")
    for s in wanted:
        df = prepare_beijing(pd.read_csv(inner.open(files[s])))
        path = os.path.join(a.out, f"beijing_{s}.csv")
        df.to_csv(path, index=False)
        print(f"wrote {path}: {len(df)} hours, {df.shape[1] - 1} features")


if __name__ == "__main__":
    main()
