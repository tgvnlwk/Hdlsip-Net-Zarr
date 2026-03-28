# scripts/compute_stats_zarr.py
import json, argparse, xarray as xr, numpy as np
from pathlib import Path

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--zarr_path", required=True,
                   help="Path to the WeatherBench‑2 Zarr directory")
    p.add_argument("--out", default="mean_std_2000.json")
    args = p.parse_args()

    # Open the Zarr (only the training period 2000‑2017)
    ds = xr.open_zarr(args.zarr_path,
                      chunks={"time": 1},
                      consolidated=True)
    ds = ds.sel(time=slice("2000-01-01", "2017-12-31"))

    # Compute mean / std per channel
    arr = ds.to_array(dim="var")                 # (time, var, lat, lon)
    nvar = arr.sizes["var"]
    mean = arr.mean(dim=("time", "latitude", "longitude")).values  # (var,)
    std  = arr.std (dim=("time", "latitude", "longitude")).values  # (var,)

    stats = {}
    for i, v in enumerate(ds.data_vars):
        stats[v] = {"mean": float(mean[i]), "std": float(std[i])}
    Path(args.out).write_text(json.dumps(stats, indent=2))
    print(f"Saved {args.out}")

if __name__ == "__main__":
    main()
