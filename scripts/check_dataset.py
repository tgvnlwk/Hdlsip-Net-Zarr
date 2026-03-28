import xarray as xr
ds = xr.open_zarr('data/era5/1959-2023_01_10-6h-64x32_equiangular_conservative.zarr')
print(ds)
print(ds.dims)
print(ds.coords)
