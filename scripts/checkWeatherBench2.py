
#!/usr/bin/env python
# --------------------------------------------------------------
#  checkWeatherBench2.py
#  检查 WeatherBench‑2 Zarr 数据集是否符合论文需求
# --------------------------------------------------------------
import os, json, sys
import xarray as xr
import zarr
import numpy as np

# ------------------- 参数 -------------------
zarr_path = "data/era5/1959-2023_01_10-6h-64x32_equiangular_conservative.zarr"
# --------------------------------------------------------------

def is_group(store):
    """根路径是否是一个 Zarr group（contains sub‑groups）?"""
    # Zarr 标记 group 的文件是 `.zgroup`
    return b".zgroup" in store.keys() or b".zmetadata" in store.keys()

def open_as_group(path):
    """普通方式打开（consolidated metadata 可能不存在）"""
    return xr.open_zarr(path, chunks={'time': 1}, consolidated=False)

def open_as_multi_var(path):
    """根是 array → 把子目录逐个打开并合并成 Dataset"""
    subdirs = [d for d in os.listdir(path)
               if os.path.isdir(os.path.join(path, d)) and not d.startswith('.')]
    # 每个子目录内部都是单变量 Zarr（例如 temperature.zarr）
    dslist = []
    for var in subdirs:
        var_path = os.path.join(path, var)
        # 单变量 Zarr => 直接用 open_zarr → DataArray
        da = xr.open_zarr(var_path, consolidated=False, chunks={'time': 1})
        # 确保维度名字一致 (time, lat, lon)
        da = da.rename({da.dims[0]: "time", da.dims[1]: "lat", da.dims[2]: "lon"})
        da = da.expand_dims(dim={"variable": [var]})  # 把变量名变成 coordinate
        dslist.append(da)
    # 合并所有 DataArray → Dataset (variable 为坐标)
    combined = xr.concat(dslist, dim="variable")
    combined = combined.to_dataset(name="value")
    # 把 variable 坐标换成真正的变量名
    combined = combined.rename({"variable": "var"})
    return combined

# ------------------- 主流程 -------------------
store = zarr.DirectoryStore(zarr_path)

if is_group(store):
    # 正常的多变量 group
    try:
        ds = xr.open_zarr(zarr_path, chunks={'time': 1}, consolidated=True)
        print("[INFO] 打开成功（使用 consolidated metadata）")
    except Exception as e:
        # .zmetadata 可能缺失 → 回退
        print("[WARN] consolidated metadata 读取失败，回退到普通方式")
        ds = open_as_group(zarr_path)
else:
    # 根本就是 array → 可能是“单变量”结构，需要手动合并
    print("[WARN] 根路径是 Zarr array，尝试把子目录合并")
    ds = open_as_multi_var(zarr_path)

print("\n=== 数据概览 ===")
print(ds)

print("\n=== 关键维度信息 ===")
print(f"time   : {ds.sizes.get('time')}")
print(f"lat    : {ds.sizes.get('lat')}")
print(f"lon    : {ds.sizes.get('lon')}")
print(f"变量数: {len(ds.data_vars)}")

# 检查变量数是否为 104（论文要求）
if len(ds.data_vars) == 104:
    print("\n✅ 变量数目符合论文（104）")
else:
    print("\n⚠️ 变量数不等于 104，可能缺少部分变量或结构不对。")
    print("当前变量列表（前 20 条）:", list(ds.data_vars)[:20])

# --------------------------------------------------------------
# 若要继续后面的训练，只需把 `ds` 保存为一个统一的 xarray Dataset
# 并把路径传给 `WeatherBenchZarrDataset`（见下文示例）。
# --------------------------------------------------------------

