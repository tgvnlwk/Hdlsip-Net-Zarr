import xarray as xr
ds = xr.open_zarr('data/era5/1959-2023_01_10-6h-64x32_equiangular_conservative.zarr')
print('变量名列表（共', len(ds.data_vars), '个）:', list(ds.data_vars)[:20])
print('坐标:', ds.coords)
