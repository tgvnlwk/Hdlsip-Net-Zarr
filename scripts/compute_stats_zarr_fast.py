#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
快速统计 WeatherBench‑2 Zarr（5.625°, 6 h）在 2000‑2017
训练期间的 per‑variable mean / std 并保存为 JSON。

核心思路
---------
* 使用 Dask 并行读取（将 time 维度块大小设为与 Zarr 本身的块相同，默认 96 = 1 天）。
* 只在训练期间（2000‑01‑01 ~ 2017‑12‑31）做统计，符合论文的均值/方差计算方式。
* 结果保存为
      {var_name: {"mean": <float>, "std": <float>}}
  供 `datasets/dataloader_zarr.py` 在训练时读取。

运行方式（与之前保持完全一致）：

    python scripts/compute_stats_zarr_fast.py \
        --zarr_path data/era5/1959-2023_01_10-6h-64x32_equiangular_conservative.zarr \
        --out data/era5/mean_std_2000.json \
        --chunk_time 96          # 1‑天块；根据硬盘/SSD 可调大/调小

"""

import argparse
import json
import os

import xarray as xr
import dask.array as da
from dask.diagnostics import ProgressBar


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--zarr_path",
        required=True,
        help="Path to the WeatherBench‑2 Zarr directory (e.g. data/era5/… .zarr)",
    )
    p.add_argument(
        "--out",
        default="mean_std_2000.json",
        help="Output JSON file containing mean/std per variable",
    )
    p.add_argument(
        "--chunk_time",
        type=int,
        default=96,
        help=(
            "Chunk size along the time dimension for reading. "
            "Choose a value that matches (or is a divisor of) the native Zarr time chunk "
            "(default 96 → 1‑day). Larger chunks reduce the number of I/O requests."
        ),
    )
    return p.parse_args()


def main():
    args = parse_args()

    # ------------------------------------------------------------------
    # 1) 打开 Zarr（使用 Dask chunks）
    # ------------------------------------------------------------------
    ds = xr.open_zarr(
        args.zarr_path,
        chunks={"time": args.chunk_time},   # 与 Zarr 本身的 time 块对齐
        consolidated=False,                # 已经有 .zmetadata，直接
